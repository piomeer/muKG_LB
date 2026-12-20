"""Baseline verification, statistical analysis, reporting, and independent audit for M10-CPU supplement."""
import math
from pathlib import Path
import shutil
import statistics

from ..formal_v1 import confirmation as c, confirmation_report as cr, diagnostics as d
from . import runner as r

METRICS = ('mrr', 'hits@1', 'hits@3', 'hits@10')
SIDES = ('overall', 'head', 'tail')
BASELINE_GROUPS = ('A', 'M10-GPU')
EQUIVALENCE_BAND = (0.98, 1.02)


def _verify_inventory_entries(root, inventory):
    verified_files = []
    for rel, meta in sorted(inventory.items()):
        path = root / rel
        if not path.exists():
            continue
        if path.is_symlink():
            raise ValueError(f'Unsafe symlink in baseline artifact: {path}')
        expected_sha = meta['sha256'] if isinstance(meta, dict) else meta
        expected_bytes = meta['bytes'] if isinstance(meta, dict) else None
        if expected_bytes is not None and path.stat().st_size != expected_bytes:
            raise ValueError(f'Baseline artifact size mismatch: {path}')
        if d.sha(path) != expected_sha:
            raise ValueError(f'Baseline artifact digest mismatch: {path}')
        verified_files.append(rel)
    return verified_files


def load_baseline(baseline_root=r.BASELINE_ROOT):
    """Verify sealed confirmation_v1 archives (read-only) and return A/M10-GPU records for seeds 501-512."""
    baseline_root = Path(baseline_root).resolve()
    run01 = baseline_root / 'run-01'
    analysis01 = baseline_root / 'analysis-01'
    exec02 = baseline_root / 'execution-02'

    verification = d.read(exec02 / 'verification.json')
    expected_analysis_sha = verification['analysis_sha256']
    expected_archive_sha = verification['archive_sha256']

    actual_analysis_sha = d.sha(analysis01 / 'artifacts.json')
    actual_archive_copy_sha = d.sha(analysis01 / 'archive/artifacts.json')
    actual_run01_sha = d.sha(run01 / 'artifacts.json')
    if actual_analysis_sha != expected_analysis_sha:
        raise ValueError(f'analysis-01/artifacts.json hash mismatch: {actual_analysis_sha} != {expected_analysis_sha}')
    if actual_archive_copy_sha != expected_archive_sha:
        raise ValueError(
            f'analysis-01/archive/artifacts.json hash mismatch: '
            f'{actual_archive_copy_sha} != {expected_archive_sha}'
        )
    if actual_run01_sha != expected_archive_sha:
        raise ValueError(f'run-01/artifacts.json hash mismatch: {actual_run01_sha} != {expected_archive_sha}')

    analysis_inventory = d.read(analysis01 / 'artifacts.json')
    analysis_verified = _verify_inventory_entries(analysis01, analysis_inventory)
    for required_file in ('recomputed_tasks.json', 'summary.json', 'REPORT.md', 'archive/artifacts.json'):
        if required_file not in analysis_verified:
            raise ValueError(f'Missing required analysis-01 file: {required_file}')

    run01_inventory = d.read(run01 / 'artifacts.json')
    run01_verified = _verify_inventory_entries(run01, run01_inventory)
    for required_file in ('freeze.json', 'freeze_seal.json', 'outcomes.json', 'PROTOCOL.md', 'TASKS.md', 'status.json'):
        if required_file not in run01_verified:
            raise ValueError(f'Missing required run-01 file: {required_file}')

    run01_freeze_sha = d.sha(run01 / 'freeze.json')
    if d.read(run01 / 'freeze_seal.json')['sha256'] != run01_freeze_sha:
        raise ValueError('run-01 freeze_seal.json mismatch')

    run01_freeze = d.read(run01 / 'freeze.json')
    run01_summary = d.read(analysis01 / 'summary.json')
    if run01_summary['archive_sha256'] != expected_archive_sha:
        raise ValueError('analysis-01 summary.json archive_sha256 mismatch')

    recomputed = d.read(analysis01 / 'recomputed_tasks.json')
    if len(recomputed) != 204:
        raise ValueError(f'Expected 204 baseline tasks in recomputed_tasks.json, got {len(recomputed)}')
    by_id = {row['task']['id']: row for row in recomputed}

    records = {'Q': {g: {} for g in BASELINE_GROUPS}, 'E': {g: {} for g in BASELINE_GROUPS}}
    for group in BASELINE_GROUPS:
        for seed in r.SEEDS:
            q_id = f'Q-{group}-{seed}'
            e_id = f'E-{group}-{seed}'
            if q_id not in by_id or e_id not in by_id:
                raise ValueError(f'Missing baseline task {q_id} or {e_id}')
            q_row = by_id[q_id]
            e_row = by_id[e_id]
            if len(q_row['order']) != 1000 or len(q_row['history']) != 100:
                raise ValueError(f'Incomplete baseline Q record: {q_id}')
            records['Q'][group][seed] = q_row
            records['E'][group][seed] = e_row

    # Verify Q-A and Q-M10-GPU pairing across all 12 seeds.
    for seed in r.SEEDS:
        qa = records['Q']['A'][seed]
        qg = records['Q']['M10-GPU'][seed]
        if qa['initial_weights'] != qg['initial_weights']:
            raise ValueError(f'Baseline initial_weights mismatch for seed {seed}')
        if qa['order'] != qg['order']:
            raise ValueError(f'Baseline batch order mismatch for seed {seed}')

    # Cross-check M10-GPU/A overall test MRR against analysis-01/summary.json.
    ref_comp = paired_ratio(
        {s: records['E']['M10-GPU'][s]['metrics']['overall']['mrr'] for s in r.SEEDS},
        {s: records['E']['A'][s]['metrics']['overall']['mrr'] for s in r.SEEDS},
        r.SEEDS,
    )
    saved_ref = run01_summary['quality']['M10-GPU/A']
    cr.close(ref_comp['geometric_mean'], saved_ref['geometric_mean'])
    cr.close(ref_comp['ci95'][0], saved_ref['ci95'][0])
    cr.close(ref_comp['ci95'][1], saved_ref['ci95'][1])

    return {
        'baseline_root': str(baseline_root),
        'hashes': {
            'analysis01_sha256': actual_analysis_sha,
            'run01_archive_sha256': expected_archive_sha,
            'run01_freeze_sha256': run01_freeze_sha,
            'analysis01_verified_files': len(analysis_verified),
            'run01_verified_files': len(run01_verified),
        },
        'run01_freeze': run01_freeze,
        'records': records,
    }


def verify_task(root, record, task, outcome):
    """Independently verify one completed Q or E task attempt."""
    root = Path(root)
    relative = Path(outcome['path'])
    if relative.parent != Path('jobs') / task['id'] or not relative.name.startswith('attempt-'):
        raise ValueError(f'Outcome points outside its task directory: {relative}')
    path = root / relative
    if (
        d.sha(path / 'artifacts.json') != outcome['artifacts_sha256']
        or c.outcome(root, path, d.read(path / 'status.json')) != outcome
    ):
        raise ValueError(f'Outcome anchor changed for {task["id"]}')
    d.verify_seal(path)
    manifest = d.read(path / 'manifest.json')
    bound = r.binding(root, record)
    phase = task['kind']
    input_hashes = record['validation']
    selection = None
    if phase == 'E':
        gate_path = root / 'official_test/selection.json'
        gate = d.read(gate_path)
        bound['gate_sha256'] = d.sha(gate_path)
        selection = gate['selection']['Q' + task['id'][1:]]
        input_hashes = {**input_hashes, c.TEST_FILE: record['test_sha256']}
    cfg = record['config']
    expected_manifest = {
        'task': task,
        'config': cfg,
        'binding': bound,
        'input_hashes': input_hashes,
        'selection': selection,
    }
    if manifest != expected_manifest:
        raise ValueError(f'Task manifest differs from freeze or test selection: {task["id"]}')
    if outcome['status'] != 'complete' or outcome['task'] != task['id'] or outcome['wall_seconds'] <= 0:
        raise ValueError(f'Invalid completed attempt status for {task["id"]}')

    result = {'task': task, 'wall_seconds': outcome['wall_seconds']}
    if phase == 'E':
        if outcome['test_seconds'] <= 0:
            raise ValueError(f'Invalid official test duration for {task["id"]}')
        result.update(metrics=cr.rank_file(path / 'test_metrics.json', 20466), test_seconds=outcome['test_seconds'])
        return result

    result.update(cr.verify_epochs(path, task, outcome, cfg))
    history = cr.rows(path / 'validation.csv')
    expected_epochs = list(range(cfg['validation_every'], cfg['max_epochs'] + 1, cfg['validation_every']))
    if [int(row['epoch']) for row in history] != expected_epochs:
        raise ValueError(f'Incomplete full validation sequence for {task["id"]}')
    values = {}
    for epoch, row in zip(expected_epochs, history):
        val_metrics = cr.rank_file(path / 'validation' / f'epoch-{epoch:04d}.json', 17535)
        value = val_metrics['overall']['mrr']
        cr.close(value, row['mrr'])
        if float(row['evaluation_seconds']) <= 0:
            raise ValueError(f'Invalid validation duration at epoch {epoch} for {task["id"]}')
        cr.close(row['training_seconds'], sum(int(item['epoch_time_ns']) for item in result['epochs'][:epoch]) / 1e9)
        values[epoch] = value
    best = max(values, key=lambda epoch: (values[epoch], -epoch))
    if best != outcome['best_epoch']:
        raise ValueError(f'Selected epoch mismatch for {task["id"]}: {best} != {outcome["best_epoch"]}')
    mrr = float(history[expected_epochs.index(best)]['mrr'])
    cr.close(outcome['best_validation_mrr'], mrr)
    best_hash = cr.checkpoint(path / 'best.pt', cfg, best, mrr)
    cr.checkpoint(path / 'last.pt', cfg, expected_epochs[-1], values[expected_epochs[-1]])
    seconds = math.fsum(float(row['evaluation_seconds']) for row in history)
    cr.close(outcome['validation_seconds'], seconds)
    result.update(
        selection={
            'checkpoint': (path / 'best.pt').relative_to(root).as_posix(),
            'checkpoint_sha256': best_hash,
            'epoch': best,
            'mrr': mrr,
        },
        history=history,
        validation_seconds=seconds,
    )
    return result


def verify_baseline_pairing(q_results, baseline):
    """Verify every completed Q-M10-CPU seed matches run-01 Q-A and Q-M10-GPU initial weights and 1000-epoch order."""
    paired_seeds = []
    for row in q_results:
        task = row['task']
        if task['kind'] != 'Q':
            continue
        seed = task['seed']
        for group in BASELINE_GROUPS:
            ref = baseline['records']['Q'][group][seed]
            if row['initial_weights'] != ref['initial_weights']:
                raise ValueError(f'initial_weights mismatch between {task["id"]} and Q-{group}-{seed}')
            if row['order'] != ref['order']:
                raise ValueError(f'batch order mismatch between {task["id"]} and Q-{group}-{seed}')
        paired_seeds.append(seed)
    return sorted(paired_seeds)


def paired_ratio(numerator, denominator, seeds=r.SEEDS):
    """Compute paired geometric mean ratio X/Y and two-sided 95% log-t CI."""
    from scipy.stats import t
    from ..formal_v1.protocol import paired_summary

    seeds = list(seeds)
    paired = [seed for seed in seeds if seed in numerator and seed in denominator]
    missing = sorted(set(seeds) - set(paired))
    if not paired:
        return {
            'n_pairs': 0,
            'seeds': [],
            'missing_seeds': missing,
            'paired_ratios': [],
            'per_seed': {},
            'geometric_mean': None,
            'ci95': None,
            'log_mean': None,
            'log_sd': None,
            'df': None,
            'arithmetic_mean_numerator': None,
            'arithmetic_mean_denominator': None,
        }

    ratios = [numerator[s] / denominator[s] for s in paired]
    checked = paired_summary(ratios)
    logs = [math.log(numerator[s]) - math.log(denominator[s]) for s in paired]
    mean = math.fsum(logs) / len(logs)
    gm = math.exp(mean)
    cr.close(checked['geometric_mean'], gm)

    ci95 = None
    log_sd = None
    df = None
    if len(logs) > 1:
        df = len(logs) - 1
        var = math.fsum((x - mean) ** 2 for x in logs) / df
        log_sd = math.sqrt(var)
        delta = float(t.isf(0.025, df)) * math.sqrt(var / len(logs))
        ci95 = [math.exp(mean - delta), math.exp(mean + delta)]
        cr.close(checked['ci95'][0], ci95[0])
        cr.close(checked['ci95'][1], ci95[1])

    per_seed = {
        str(s): {
            'numerator': float(numerator[s]),
            'denominator': float(denominator[s]),
            'ratio': float(numerator[s] / denominator[s]),
        }
        for s in paired
    }
    return {
        'n_pairs': len(paired),
        'seeds': paired,
        'missing_seeds': missing,
        'paired_ratios': [float(v) for v in ratios],
        'per_seed': per_seed,
        'geometric_mean': float(gm),
        'ci95': [float(ci95[0]), float(ci95[1])] if ci95 is not None else None,
        'log_mean': float(mean),
        'log_sd': float(log_sd) if log_sd is not None else None,
        'df': df,
        'arithmetic_mean_numerator': float(statistics.mean(numerator[s] for s in paired)),
        'arithmetic_mean_denominator': float(statistics.mean(denominator[s] for s in paired)),
    }


def decide_primary(primary_comp):
    """Apply the pre-declared equivalence band [0.98, 1.02] decision rule."""
    lo_band, hi_band = EQUIVALENCE_BAND
    if primary_comp['n_pairs'] < len(r.SEEDS) or primary_comp['missing_seeds']:
        n = primary_comp['n_pairs']
        gm = primary_comp['geometric_mean']
        gm_text = f'{gm:.4f}' if gm is not None else '—'
        return {
            'verdict': 'interim_no_decision',
            'label': '中期报告（仅描述统计与点估计，不做判读结论）',
            'equivalence_band': [lo_band, hi_band],
            'headline_sentence': (
                f'中期报告（{n}/12 个种子）：主比较 M10-GPU/M10-CPU 测试 MRR 几何均值比点估计为 {gm_text}，'
                '按预注册规则仅作描述统计，不下判读结论。'
            ),
        }

    lo, hi = primary_comp['ci95']
    gm = primary_comp['geometric_mean']
    if lo >= lo_band and hi <= hi_band:
        verdict = 'supported_no_material_effect'
        label = '执行环境对精度无实质影响（支持）'
        headline = (
            f'M10-GPU/M10-CPU 的 12 种子测试 MRR 配对几何均值比为 {gm:.4f}'
            f'（95% CI [{lo:.4f}, {hi:.4f}]），完全落入 [{lo_band:.2f}, {hi_band:.2f}]，'
            '判为执行环境对精度无实质影响（支持）。'
        )
    elif lo <= 1.0 <= hi:
        verdict = 'insufficient_evidence'
        label = '证据不足'
        headline = (
            f'M10-GPU/M10-CPU 的 12 种子测试 MRR 配对几何均值比为 {gm:.4f}'
            f'（95% CI [{lo:.4f}, {hi:.4f}]），包含 1.0 但超出 [{lo_band:.2f}, {hi_band:.2f}]，'
            '判为证据不足。'
        )
    else:
        verdict = 'environment_effect_detected'
        label = '存在执行环境效应'
        direction = 'M10-GPU 高于 M10-CPU' if gm > 1.0 else 'M10-GPU 低于 M10-CPU'
        headline = (
            f'M10-GPU/M10-CPU 的 12 种子测试 MRR 配对几何均值比为 {gm:.4f}'
            f'（95% CI [{lo:.4f}, {hi:.4f}]），不包含 1.0，'
            f'判为存在执行环境效应（{direction}，幅值 {abs(gm - 1.0) * 100:.2f}%）。'
        )
    return {
        'verdict': verdict,
        'label': label,
        'equivalence_band': [lo_band, hi_band],
        'headline_sentence': headline,
    }


def _group_stats(values):
    if not values:
        return None
    return {
        'n': len(values),
        'mean': float(statistics.mean(values)),
        'std': float(statistics.stdev(values)) if len(values) > 1 else None,
        'min': float(min(values)),
        'max': float(max(values)),
    }


def _scan_attempts(root):
    root = Path(root)
    jobs_dir = root / 'jobs'
    ledger = []
    if not jobs_dir.exists():
        return ledger
    for task_dir in sorted(jobs_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        attempts = sorted(
            p for p in task_dir.iterdir()
            if p.is_dir() and p.name.startswith('attempt-')
        )
        for attempt in attempts:
            status_path = attempt / 'status.json'
            state = d.read(status_path) if status_path.exists() else {}
            ledger.append({
                'task': task_dir.name,
                'attempt': attempt.name,
                'status': state.get('status'),
                'error_type': state.get('error_type'),
                'error': state.get('error'),
                'wall_seconds': state.get('wall_seconds'),
            })
    return ledger


def summarize(root, record, results, missing, baseline):
    root = Path(root)
    by_phase_group = {'Q': {}, 'E': {}}
    for row in results:
        task = row['task']
        by_phase_group[task['kind']].setdefault(task['group'], {})[task['seed']] = row

    q_suppl = by_phase_group['Q'].get(r.GROUP, {})
    e_suppl = by_phase_group['E'].get(r.GROUP, {})
    q_gpu = baseline['records']['Q']['M10-GPU']
    q_a = baseline['records']['Q']['A']
    e_gpu = baseline['records']['E']['M10-GPU']
    e_a = baseline['records']['E']['A']

    paired_seeds = verify_baseline_pairing([q_suppl[s] for s in sorted(q_suppl)], baseline)

    def test_metric_map(source_map, side, metric):
        return {s: source_map[s]['metrics'][side][metric] for s in sorted(source_map)}

    comparisons = {
        'M10-GPU/M10-CPU': {
            side: {
                metric: paired_ratio(
                    test_metric_map(e_gpu, side, metric),
                    test_metric_map(e_suppl, side, metric),
                    r.SEEDS,
                )
                for metric in METRICS
            }
            for side in SIDES
        },
        'M10-CPU/A': {
            side: {
                metric: paired_ratio(
                    test_metric_map(e_suppl, side, metric),
                    test_metric_map(e_a, side, metric),
                    r.SEEDS,
                )
                for metric in METRICS
            }
            for side in SIDES
        },
        'M10-GPU/A': {
            side: {
                'mrr': paired_ratio(
                    test_metric_map(e_gpu, side, 'mrr'),
                    test_metric_map(e_a, side, 'mrr'),
                    r.SEEDS,
                )
            }
            for side in SIDES
        },
    }
    validation_comparisons = {
        'M10-GPU/M10-CPU': paired_ratio(
            {s: q_gpu[s]['selection']['mrr'] for s in r.SEEDS},
            {s: q_suppl[s]['selection']['mrr'] for s in sorted(q_suppl)},
            r.SEEDS,
        ),
        'M10-CPU/A': paired_ratio(
            {s: q_suppl[s]['selection']['mrr'] for s in sorted(q_suppl)},
            {s: q_a[s]['selection']['mrr'] for s in r.SEEDS},
            r.SEEDS,
        ),
    }

    primary = decide_primary(comparisons['M10-GPU/M10-CPU']['overall']['mrr'])

    group_test_metrics = {}
    for group_name, source_map in (('A', e_a), ('M10-GPU', e_gpu), (r.GROUP, e_suppl)):
        group_test_metrics[group_name] = {
            side: {
                metric: _group_stats([source_map[s]['metrics'][side][metric] for s in sorted(source_map)])
                for metric in METRICS
            }
            for side in SIDES
        }

    per_seed = {}
    for seed in r.SEEDS:
        entry = {'pairing_verified': seed in paired_seeds}
        for group_name, q_map, e_map in (
            (r.GROUP, q_suppl, e_suppl),
            ('M10-GPU', q_gpu, e_gpu),
            ('A', q_a, e_a),
        ):
            q_row = q_map.get(seed)
            e_row = e_map.get(seed)
            g_entry = {'q_complete': q_row is not None, 'e_complete': e_row is not None}
            if q_row is not None:
                g_entry.update(
                    best_epoch=q_row['selection']['epoch'],
                    best_validation_mrr=float(q_row['selection']['mrr']),
                    training_seconds=float(q_row['training_seconds']),
                    validation_seconds=float(q_row['validation_seconds']),
                    q_wall_seconds=float(q_row['wall_seconds']),
                    validation_curve=[
                        {
                            'epoch': int(pt['epoch']),
                            'mrr': float(pt['mrr']),
                            'training_seconds': float(pt['training_seconds']),
                            'evaluation_seconds': float(pt['evaluation_seconds']),
                            'wall_seconds': float(pt['wall_seconds']),
                        }
                        for pt in q_row['history']
                    ],
                )
            if e_row is not None:
                g_entry.update(
                    test_metrics=e_row['metrics'],
                    test_seconds=float(e_row['test_seconds']),
                )
            entry[group_name] = g_entry
        if seed in e_suppl:
            entry['ratios'] = {
                'M10-GPU/M10-CPU_overall_mrr': float(
                    e_gpu[seed]['metrics']['overall']['mrr'] / e_suppl[seed]['metrics']['overall']['mrr']
                ),
                'M10-CPU/A_overall_mrr': float(
                    e_suppl[seed]['metrics']['overall']['mrr'] / e_a[seed]['metrics']['overall']['mrr']
                ),
            }
        per_seed[str(seed)] = entry

    attempts = _scan_attempts(root)
    retries = [item for item in attempts if item['attempt'] != 'attempt-01' or item['status'] != 'complete']

    timing = {
        'Q': {
            key: _group_stats([q_suppl[s][key] for s in sorted(q_suppl)])
            for key in ('epoch_mean_seconds', 'training_seconds', 'validation_seconds', 'wall_seconds')
        },
        'E': {
            key: _group_stats([e_suppl[s][key] for s in sorted(e_suppl)])
            for key in ('test_seconds', 'wall_seconds')
        },
    }

    run01_cfg = baseline['run01_freeze']['config']
    config_check = {
        key: {
            'run01': run01_cfg[key],
            'suppl': record['config'][key],
            'match': key == 'protocol' or run01_cfg[key] == record['config'][key],
        }
        for key in sorted(set(run01_cfg) | set(record['config']))
    }

    return {
        'protocol': r.PROTOCOL,
        'group': r.GROUP,
        'verified_tasks': len(results),
        'total_tasks': len(record['tasks']),
        'complete': not missing,
        'missing': missing,
        'baseline_hashes': baseline['hashes'],
        'freeze': {
            'freeze_sha256': d.sha(root / 'freeze.json'),
            'git_head': record['git_head'],
            'git_branch': record.get('git_branch'),
            'git_tracked_dirty': record.get('git_tracked_dirty'),
            'execution_policy': record['execution_policy'],
            'torch_threads': record['environment']['torch_threads'],
            'interop_threads': record['environment']['interop_threads'],
            'gpu': record['environment']['gpu'],
            'torch': record['environment']['torch'],
            'python': record['environment']['python'],
        },
        'config_check': config_check,
        'pairing': {
            'verified_seeds': paired_seeds,
            'count': len(paired_seeds),
            'expected': len(r.SEEDS),
            'all_verified': len(paired_seeds) == len(q_suppl),
        },
        'official_test_gate_open': (root / 'official_test').exists(),
        'primary_decision': primary,
        'comparisons': comparisons,
        'validation_comparisons': validation_comparisons,
        'group_test_metrics': group_test_metrics,
        'per_seed': per_seed,
        'timing': timing,
        'attempts': attempts,
        'deviations_or_retries': retries,
    }


def _fmt(value, digits=4):
    return f'{value:.{digits}f}' if value is not None else '—'


def _fmt_ci(ci, digits=4):
    return f'[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]' if ci else '—'


def render_report(output, report_data):
    """Write a concise ~1-page Chinese summary to ``output/report.md``."""
    output = Path(output)
    primary = report_data['primary_decision']
    freeze = report_data['freeze']
    baseline_h = report_data['baseline_hashes']
    pairing = report_data['pairing']
    comps = report_data['comparisons']
    val_comps = report_data['validation_comparisons']

    lines = [
        '# 提案手法②（M10-CPU）链接预测精度补充实验报告',
        '',
        '## 主结论',
        '',
        primary['headline_sentence'],
        '',
        f'> 状态：已核验 **{report_data["verified_tasks"]}/{report_data["total_tasks"]}** 张任务卡'
        f'（配对核验：{pairing["count"]}/{pairing["expected"]} 种子与 run-01 的 `A`、`M10-GPU` 初始权重及 1000 轮正例批次顺序逐轮一致）。',
        '',
        '## 1. 协议与封存核对',
        '',
        '| 项目 | run-01 基准 | 补充实验（`M10-CPU`） | 核对 |',
        '|---|---|---|---|',
        f'| 协议名 | `confirmation-v1` | `{report_data["protocol"]}` | 独立冻结 |',
        f'| 模型与超参 | TransE, dim=250, L1, margin=7.0, adv=2.0, Adam lr=5e-4, batch=5000, K=150, retry=64, max_epochs=1000, val_every=10 | 完全一致 | {"一致" if all(v["match"] for v in report_data["config_check"].values()) else "存在差异"} |',
        '| 采样与计算设备 | `M10-GPU`: GPU 采样；模型/评价 CUDA | `M10-CPU`: CPU 采样；模型/评价 CUDA | 唯一变量 |',
        f'| 线程与并行策略 | `torch_threads=10`, `interop=1` | `torch_threads={freeze["torch_threads"]}`, `interop={freeze["interop_threads"]}`, **{freeze["execution_policy"]["mode"]}（单卡串行）** | {freeze["gpu"]} |',
        f'| 种子与数据 | 501–512，官方 FB15k-237 | 501–512，官方 FB15k-237（SHA-256 绑定） | {pairing["count"]}/12 配对 |',
        f'| 冻结代码 commit | `212b238` | `{freeze["git_head"][:7]}`（dirty={freeze["git_tracked_dirty"]}） | 已封存 |',
        f'| run-01 归档核验 | `archive={baseline_h["run01_archive_sha256"][:12]}...`, `analysis={baseline_h["analysis01_sha256"][:12]}...` | 只读校验通过（{baseline_h["analysis01_verified_files"]}/{baseline_h["run01_verified_files"]} 项） | 通过 |',
        '',
        '## 2. 主比较与副比较（配对几何均值比与 95% 对数 t 区间）',
        '',
        '| 比较 | 指标 | 配对数 | 几何均值比 | 95% CI | 判读 |',
        '|---|---|---:|---:|---|---|',
    ]

    for metric in METRICS:
        for side in SIDES:
            if metric != 'mrr' and side != 'overall':
                continue
            item = comps['M10-GPU/M10-CPU'][side][metric]
            label = primary['label'] if (side == 'overall' and metric == 'mrr') else '描述/分侧'
            lines.append(
                f'| `M10-GPU / M10-CPU` | {side} {metric.upper() if metric == "mrr" else metric} '
                f'| {item["n_pairs"]} | {_fmt(item["geometric_mean"])} | {_fmt_ci(item["ci95"])} | {label} |'
            )
    for side in SIDES:
        item = comps['M10-CPU/A'][side]['mrr']
        lines.append(
            f'| `M10-CPU / A` | {side} MRR | {item["n_pairs"]} | {_fmt(item["geometric_mean"])} '
            f'| {_fmt_ci(item["ci95"])} | 副比较 |'
        )
    ref_gpu_a = comps['M10-GPU/A']['overall']['mrr']
    lines.append(
        f'| `M10-GPU / A` (run-01) | overall MRR | {ref_gpu_a["n_pairs"]} '
        f'| {_fmt(ref_gpu_a["geometric_mean"])} | {_fmt_ci(ref_gpu_a["ci95"])} | 基准对照 |'
    )
    lines.extend([
        '',
        '验证集最佳 MRR 配对对照：'
        f'`M10-GPU / M10-CPU` = {_fmt(val_comps["M10-GPU/M10-CPU"]["geometric_mean"])}'
        f'（n={val_comps["M10-GPU/M10-CPU"]["n_pairs"]}，95% CI {_fmt_ci(val_comps["M10-GPU/M10-CPU"]["ci95"])}）；'
        f'`M10-CPU / A` = {_fmt(val_comps["M10-CPU/A"]["geometric_mean"])}'
        f'（n={val_comps["M10-CPU/A"]["n_pairs"]}，95% CI {_fmt_ci(val_comps["M10-CPU/A"]["ci95"])}）。',
        '',
        '## 3. 官方测试集指标均值对照（A / M10-GPU / M10-CPU）',
        '',
        '| 组别 | 查询侧 | MRR | Hits@1 | Hits@3 | Hits@10 | n |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for group_name in ('A', 'M10-GPU', r.GROUP):
        for side in SIDES:
            stats = report_data['group_test_metrics'][group_name][side]
            n = stats['mrr']['n'] if stats['mrr'] else 0
            if n == 0:
                continue
            vals = ' | '.join(_fmt(stats[m]['mean']) for m in METRICS)
            lines.append(f'| {group_name} | {side} | {vals} | {n} |')

    lines.extend([
        '',
        '## 4. 每种子明细与验证选模对照（种子 501–512）',
        '',
        '| 种子 | M10-CPU 最佳轮 | M10-CPU val MRR | M10-CPU test MRR | M10-GPU 最佳轮 | M10-GPU test MRR | A test MRR | GPU/CPU | CPU/A | 配对 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for seed in r.SEEDS:
        row = report_data['per_seed'][str(seed)]
        cpu = row[r.GROUP]
        gpu = row['M10-GPU']
        a_row = row['A']
        ratios = row.get('ratios', {})
        cpu_ep = str(cpu['best_epoch']) if cpu['q_complete'] else '—'
        cpu_val = _fmt(cpu['best_validation_mrr']) if cpu['q_complete'] else '—'
        cpu_test = _fmt(cpu['test_metrics']['overall']['mrr']) if cpu['e_complete'] else '—'
        gpu_ep = str(gpu['best_epoch'])
        gpu_test = _fmt(gpu['test_metrics']['overall']['mrr'])
        a_test = _fmt(a_row['test_metrics']['overall']['mrr'])
        r_gc = _fmt(ratios.get('M10-GPU/M10-CPU_overall_mrr'))
        r_ca = _fmt(ratios.get('M10-CPU/A_overall_mrr'))
        paired = '通过' if row['pairing_verified'] else '待跑'
        lines.append(
            f'| {seed} | {cpu_ep} | {cpu_val} | {cpu_test} | {gpu_ep} | {gpu_test} | {a_test} | {r_gc} | {r_ca} | {paired} |'
        )

    q_wall = report_data['timing']['Q']['wall_seconds']
    q_epoch = report_data['timing']['Q']['epoch_mean_seconds']
    q_val = report_data['timing']['Q']['validation_seconds']
    e_test = report_data['timing']['E']['test_seconds']
    retries = report_data['deviations_or_retries']
    lines.extend([
        '',
        '## 5. 验证曲线、执行耗时与协议偏离说明',
        '',
        '- 验证曲线：全部已完成种子的每 10 轮验证 MRR 点（100 点/种子）保存在同目录 `summary.json`（`per_seed.<seed>.<group>.validation_curve`），并绘于 `validation-curves.png`。',
        f'- Q 阶段平均耗时：单轮 `{_fmt(q_epoch["mean"] if q_epoch else None, 3)} s`，验证总计 `{_fmt(q_val["mean"] if q_val else None, 1)} s`，单卡墙钟 `{_fmt(q_wall["mean"] if q_wall else None, 1)} s`；E 阶段测试耗时 `{_fmt(e_test["mean"] if e_test else None, 3)} s`。',
        f'- 并行与硬件说明：本机仅 1 张 RTX 3070 与 10 个物理核，未满足“多卡且物理核 ≥ 20”并行条件，全程严格单卡串行执行（`torch_threads=10`）。',
        f'- 测试集闸门：`official_test` {"已打开（全部 12 张 Q 卡完成且核验后一次性开启）" if report_data["official_test_gate_open"] else "尚未打开（未触碰测试集）"}。',
        f'- 协议偏离与重试记录：{("无偏离，全部已完成尝试均为 `attempt-01` 一次通过。" if not retries else json_inline_retries(retries))}',
    ])
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def json_inline_retries(retries):
    items = [f'{x["task"]}/{x["attempt"]}={x["status"]}({x.get("error_type") or "none"})' for x in retries]
    return '共记录异常/重试尝试 ' + str(len(retries)) + ' 条：' + '、'.join(items) + '。'


def render_plots(output, report_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    output = Path(output)
    # 1. Validation MRR curves (every 10 epochs) comparing M10-CPU vs M10-GPU.
    completed_seeds = [
        seed for seed in r.SEEDS
        if report_data['per_seed'][str(seed)][r.GROUP]['q_complete']
    ]
    if completed_seeds:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for idx, seed in enumerate(completed_seeds):
            cpu_curve = report_data['per_seed'][str(seed)][r.GROUP]['validation_curve']
            gpu_curve = report_data['per_seed'][str(seed)]['M10-GPU']['validation_curve']
            ax.plot(
                [pt['epoch'] for pt in cpu_curve],
                [pt['mrr'] for pt in cpu_curve],
                color='C0', alpha=0.35, linewidth=1.1,
                label='M10-CPU (per seed)' if idx == 0 else None,
            )
            ax.plot(
                [pt['epoch'] for pt in gpu_curve],
                [pt['mrr'] for pt in gpu_curve],
                color='C1', alpha=0.35, linewidth=1.1, linestyle='--',
                label='M10-GPU (run-01, per seed)' if idx == 0 else None,
            )
        epochs = [pt['epoch'] for pt in report_data['per_seed'][str(completed_seeds[0])][r.GROUP]['validation_curve']]
        cpu_mean = [
            statistics.mean(report_data['per_seed'][str(s)][r.GROUP]['validation_curve'][i]['mrr'] for s in completed_seeds)
            for i in range(len(epochs))
        ]
        gpu_mean = [
            statistics.mean(report_data['per_seed'][str(s)]['M10-GPU']['validation_curve'][i]['mrr'] for s in completed_seeds)
            for i in range(len(epochs))
        ]
        ax.plot(epochs, cpu_mean, color='C0', linewidth=2.2, label=f'M10-CPU mean (n={len(completed_seeds)})')
        ax.plot(epochs, gpu_mean, color='C1', linewidth=2.2, linestyle='--', label=f'M10-GPU mean (n={len(completed_seeds)})')
        ax.set(xlabel='Epoch', ylabel='Validation MRR', title='Validation MRR Curves: M10-CPU vs M10-GPU')
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize='small')
        fig.tight_layout()
        fig.savefig(output / 'validation-curves.png', dpi=160)
        plt.close(fig)

    # 2. Head/tail test metrics bar chart (when E results exist).
    e_present = any(report_data['per_seed'][str(s)][r.GROUP]['e_complete'] for s in r.SEEDS)
    if e_present:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
        groups = ('A', 'M10-GPU', r.GROUP)
        width = 0.24
        x = np.arange(len(METRICS))
        for ax, side in zip(axes, ('head', 'tail')):
            for i, group_name in enumerate(groups):
                stats = report_data['group_test_metrics'][group_name][side]
                vals = [stats[m]['mean'] if stats[m] else 0.0 for m in METRICS]
                ax.bar(x + (i - 1) * width, vals, width=width, label=group_name)
            ax.set(title=f'{side} test metrics', xticks=x, xticklabels=METRICS, ylim=(0, 0.72))
            ax.grid(True, axis='y', alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output / 'head-tail-metrics.png', dpi=160)
        plt.close(fig)


def analyze(root, output, baseline_root=r.BASELINE_ROOT):
    root = Path(root).resolve()
    output = Path(output).resolve()
    baseline_root = Path(baseline_root).resolve()
    r.guard_output(output, root, baseline_root)
    with d.lock(root):
        if (root / 'active.json').exists():
            active = d.read(root / 'active.json')
            if any(
                item and d.process_identity(item['pid']) == item
                for item in (active.get('controller_identity'), active.get('worker_identity'))
            ):
                raise RuntimeError('An experiment process is still active')
        record = r.read_freeze(root)
        baseline = load_baseline(baseline_root)
        outcomes = d.read(root / 'outcomes.json') if (root / 'outcomes.json').exists() else {}
        results, missing = [], {}
        for task in record['tasks']:
            state = outcomes.get(task['id'], {})
            if state.get('status') == 'complete':
                results.append(verify_task(root, record, task, state))
            else:
                missing[task['id']] = state.get('status', 'pending')
        verify_baseline_pairing([row for row in results if row['task']['kind'] == 'Q'], baseline)
        if (root / 'official_test').exists():
            d.verify_seal(root / 'official_test')
            gate = d.read(root / 'official_test/selection.json')
            if gate != r.gate_payload(root, record, outcomes, results):
                raise ValueError('Recomputed Q outcomes or selections differ from the opened test gate')
        report_data = summarize(root, record, results, missing, baseline)
        output.mkdir(parents=True, exist_ok=False)
        render_report(output, report_data)
        render_plots(output, report_data)
        d.write(output / 'summary.json', report_data)
        d.write(output / 'recomputed_tasks.json', results)
        if not missing:
            for manifest in sorted((root / 'jobs').glob('*/*/artifacts.json')):
                d.verify_seal(manifest.parent)
            if (root / 'artifacts.json').exists():
                d.verify_seal(root)
            else:
                d.seal(root)
            archive = output / 'archive'
            shutil.copytree(root, archive)
            d.verify_seal(archive)
            report_data['archive_sha256'] = d.sha(archive / 'artifacts.json')
            d.write(output / 'summary.json', report_data)
        d.seal(output)
        d.verify_seal(output)
    return {
        'status': 'complete' if not missing else 'interim',
        'verified_tasks': len(results),
        'total_tasks': len(record['tasks']),
        'verdict': report_data['primary_decision']['verdict'],
        'headline_sentence': report_data['primary_decision']['headline_sentence'],
        'analysis_sha256': d.sha(output / 'artifacts.json'),
        'archive_sha256': report_data.get('archive_sha256'),
    }


def verify_analysis(analysis_dir, baseline_root=r.BASELINE_ROOT):
    """Independent read-only audit of a complete sealed supplement analysis directory."""
    analysis_dir = Path(analysis_dir).resolve()
    archive = analysis_dir / 'archive'
    d.verify_seal(analysis_dir)
    d.verify_seal(archive)
    summary = d.read(analysis_dir / 'summary.json')
    if summary.get('archive_sha256') != d.sha(archive / 'artifacts.json'):
        raise ValueError('Archive root hash mismatch')

    baseline = load_baseline(baseline_root)
    if summary['baseline_hashes'] != baseline['hashes']:
        raise ValueError('Baseline hashes recorded in summary.json do not match verified confirmation_v1')

    freeze = r.read_freeze(archive)
    outcomes = d.read(archive / 'outcomes.json')
    if len(freeze['tasks']) != 24 or len(outcomes) != 24:
        raise ValueError('Expected 24 completed supplement tasks')
    gate = d.read(archive / 'official_test/selection.json')
    if gate['freeze_sha256'] != d.sha(archive / 'freeze.json'):
        raise ValueError('Test gate freeze hash mismatch')
    if gate['test_sha256'] != d.sha(archive / 'official_test/FB15K237/test2id.txt'):
        raise ValueError('Test gate dataset hash mismatch')

    recomputed = {row['task']['id']: row for row in d.read(analysis_dir / 'recomputed_tasks.json')}
    if len(recomputed) != 24:
        raise ValueError('recomputed_tasks.json does not contain 24 tasks')

    m10cpu_test = {}
    m10cpu_q = []
    for task in freeze['tasks']:
        tid = task['id']
        path = archive / outcomes[tid]['path']
        d.verify_seal(path)
        row = recomputed[tid]
        if task['kind'] == 'E':
            raw = cr.rank_file(path / 'test_metrics.json', 20466)
            for side in SIDES:
                for metric in METRICS:
                    cr.close(raw[side][metric], row['metrics'][side][metric])
            m10cpu_test[task['seed']] = {'metrics': raw}
        else:
            if gate['outcomes'][tid] != outcomes[tid]:
                raise ValueError(f'Frozen pre-test outcome mismatch: {tid}')
            history = cr.rows(path / 'validation.csv')
            if len(history) != 100 or [int(x['epoch']) for x in history] != list(range(10, 1001, 10)):
                raise ValueError(f'Incomplete validation curve in {tid}')
            for pt in history:
                epoch = int(pt['epoch'])
                cr.close(cr.rank_file(path / 'validation' / f'epoch-{epoch:04d}.json', 17535)['overall']['mrr'], pt['mrr'])
            best = max(history, key=lambda pt: (float(pt['mrr']), -int(pt['epoch'])))
            selected = gate['selection'][tid]
            if int(best['epoch']) != selected['epoch']:
                raise ValueError(f'Best epoch mismatch for {tid}')
            if d.sha(archive / selected['checkpoint']) != selected['checkpoint_sha256']:
                raise ValueError(f'Best checkpoint hash mismatch for {tid}')
            cr.close(float(best['mrr']), selected['mrr'])
            m10cpu_q.append({'task': task, 'initial_weights': d.read(path / 'initial_weights.json'), 'order': row['order']})

    paired_seeds = verify_baseline_pairing(m10cpu_q, baseline)
    if paired_seeds != list(r.SEEDS):
        raise ValueError(f'Incomplete baseline pairing: {paired_seeds}')

    # Recompute and verify all reported comparisons from raw ranks + verified baseline.
    e_gpu = baseline['records']['E']['M10-GPU']
    e_a = baseline['records']['E']['A']
    for comp_name, num_map, den_map in (
        ('M10-GPU/M10-CPU', e_gpu, m10cpu_test),
        ('M10-CPU/A', m10cpu_test, e_a),
    ):
        for side in SIDES:
            for metric in METRICS:
                re_calc = paired_ratio(
                    {s: num_map[s]['metrics'][side][metric] for s in r.SEEDS},
                    {s: den_map[s]['metrics'][side][metric] for s in r.SEEDS},
                    r.SEEDS,
                )
                saved = summary['comparisons'][comp_name][side][metric]
                if saved['n_pairs'] != 12:
                    raise ValueError(f'Expected 12 pairs for {comp_name}/{side}/{metric}')
                cr.close(re_calc['geometric_mean'], saved['geometric_mean'])
                cr.close(re_calc['ci95'][0], saved['ci95'][0])
                cr.close(re_calc['ci95'][1], saved['ci95'][1])

    expected_decision = decide_primary(summary['comparisons']['M10-GPU/M10-CPU']['overall']['mrr'])
    if summary['primary_decision']['verdict'] != expected_decision['verdict']:
        raise ValueError('Primary verdict mismatch between independent audit and summary.json')

    return {
        'status': 'verified',
        'tasks': 24,
        'paired_seeds': len(paired_seeds),
        'verdict': expected_decision['verdict'],
        'analysis_sha256': d.sha(analysis_dir / 'artifacts.json'),
        'archive_sha256': d.sha(archive / 'artifacts.json'),
    }

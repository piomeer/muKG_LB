"""Frozen supplement protocol controller and worker for M10-CPU quality evaluation.

Reuses components from ``src.py.experiments.formal_v1`` strictly by import without
modifying ``formal_v1/`` or ``output/results/confirmation_v1/``.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from ..formal_v1 import confirmation as c, diagnostics as d

PROTOCOL = 'confirmation-v1-suppl-m10cpu'
GROUP = 'M10-CPU'
SEEDS = tuple(range(501, 513))
PHASES = ('Q', 'E')
BATCH_SIZE = 5000
OUTPUT = d.ROOT / 'output/results/confirmation_v1_suppl_m10cpu'
BASELINE_ROOT = d.ROOT / 'output/results/confirmation_v1'
BRIEF_DOC = d.ROOT / 'docs/formal_v1/SUPPL_M10CPU_QUALITY_BRIEF.md'
EXECUTION_POLICY = {
    'parallel_jobs': 1,
    'mode': 'serial',
    'torch_threads': 10,
    'interop_threads': 1,
    'reason': (
        'Single RTX 3070 GPU and 10 physical CPU cores '
        '(< 2 GPUs and < 20 physical cores required for 2-way parallelism)'
    ),
}
TEST_PATTERNS = ('test_formal_v1_suppl.py', 'test_confirmation.py')


def config():
    from ..formal_v1.protocol import Config
    return Config(protocol=PROTOCOL, max_epochs=1000, batch_size=BATCH_SIZE, validation_every=10)


def verify_config_matches_run01(baseline_root=BASELINE_ROOT):
    baseline_root = Path(baseline_root)
    run01 = baseline_root / 'run-01'
    freeze_path = run01 / 'freeze.json'
    seal_path = run01 / 'freeze_seal.json'
    if d.read(seal_path)['sha256'] != d.sha(freeze_path):
        raise ValueError('run-01 freeze_seal.json does not match freeze.json')
    run01_cfg = d.read(freeze_path)['config']
    suppl_cfg = config().to_dict()
    comparable_run01 = {k: v for k, v in run01_cfg.items() if k != 'protocol'}
    comparable_suppl = {k: v for k, v in suppl_cfg.items() if k != 'protocol'}
    if comparable_suppl != comparable_run01:
        raise ValueError(
            f'Supplement config diverges from run-01 freeze.json: '
            f'{comparable_suppl!r} != {comparable_run01!r}'
        )
    return run01_cfg


def catalog():
    tasks = []
    for phase in PHASES:
        for seed in SEEDS:
            tasks.append({
                'id': f'{phase}-{GROUP}-{seed}',
                'kind': phase,
                'group': GROUP,
                'seed': seed,
            })
    return tasks


def parse_seeds(spec):
    if spec is None:
        return None
    if isinstance(spec, (set, list, tuple)):
        seeds = {int(s) for s in spec}
    else:
        seeds = set()
        for part in str(spec).split(','):
            token = part.strip()
            if not token:
                continue
            if '-' in token:
                bounds = token.split('-')
                if len(bounds) != 2 or not all(b.strip().isdigit() for b in bounds):
                    raise ValueError(f'Invalid seed range token: {token!r}')
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if lo > hi:
                    raise ValueError(f'Reversed seed range: {token!r}')
                seeds.update(range(lo, hi + 1))
            elif token.isdigit():
                seeds.add(int(token))
            else:
                raise ValueError(f'Invalid seed token: {token!r}')
    if not seeds:
        raise ValueError('Seed selection must be nonempty')
    invalid = sorted(seeds - set(SEEDS))
    if invalid:
        raise ValueError(f'Seeds outside authorized range 501-512: {invalid}')
    return seeds


def source():
    suppl_dir = Path(__file__).parent
    formal_dir = Path(c.__file__).parent
    entries = {}
    for prefix, base in (('formal_v1_suppl/', suppl_dir), ('formal_v1/', formal_dir)):
        for path in sorted(base.rglob('*.py')):
            entries[prefix + path.relative_to(base).as_posix()] = d.sha(path)
    return dict(sorted(entries.items()))


def _copy_source_snapshot(target_dir, expected_source):
    suppl_dir = Path(__file__).parent
    formal_dir = Path(c.__file__).parent
    roots = {'formal_v1_suppl': suppl_dir, 'formal_v1': formal_dir}
    target_dir.mkdir(parents=True, exist_ok=False)
    for rel_key in expected_source:
        prefix, _, inner = rel_key.partition('/')
        if prefix not in roots or not inner:
            raise ValueError(f'Unexpected source key: {rel_key!r}')
        src = roots[prefix] / inner
        dst = target_dir / rel_key
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    actual = {rel_key: d.sha(target_dir / rel_key) for rel_key in expected_source}
    if actual != expected_source:
        raise ValueError('Live source changed during snapshot copy')
    return d.seal(target_dir)


def guard_output(output, *inputs):
    output = Path(output).resolve()
    protected = (
        *(Path(p).resolve() for p in inputs),
        c.DATA.resolve(),
        BASELINE_ROOT.resolve(),
        Path(c.__file__).parent.resolve(),
        Path(__file__).parent.resolve(),
    )
    for path in protected:
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError(f'Output overlaps a protected input, baseline, or source directory: {path}')


def launch_worker(root, output, task, cfg, binding, inputs, input_hashes, selection=None):
    """Launch an isolated worker process invoking ``src.py.experiments.formal_v1_suppl _worker``."""
    root = Path(root)
    output = Path(output)
    request = {
        **task,
        'task': task,
        'output': str(output),
        'data_dir': str(inputs),
        'config': cfg,
        'input_hashes': input_hashes,
        'selection': selection,
        'binding': binding,
        'run': str(root),
    }
    with c.gpu_slot(root):
        d.stopped(root)
        if d.gpu_processes():
            raise RuntimeError('GPU already has a compute process')
        output.parent.mkdir(parents=True, exist_ok=True)
        req = output.with_name(output.name + '.request.json')
        if output.exists() or req.exists():
            raise FileExistsError(output)
        payload = {**request, 'controller_pid': os.getpid()}
        d.write(req, payload)
        d.write(root / 'active.json', {
            'output': str(output),
            'request': str(req),
            'controller_pid': os.getpid(),
        })
        cmd = [
            sys.executable, '-B', '-m', 'src.py.experiments.formal_v1_suppl',
            '_worker', '--request', str(req.resolve()),
        ]
        d.event(root, 'worker_start', output=str(output), kind=task['kind'], group=task['group'], task=task['id'])
        stdout_path = output.with_name(output.name + '.stdout.log')
        stderr_path = output.with_name(output.name + '.stderr.log')
        with stdout_path.open('w') as out, stderr_path.open('w') as err:
            process = subprocess.Popen(
                cmd,
                cwd=d.ROOT,
                stdout=out,
                stderr=err,
                start_new_session=True,
                env={
                    **os.environ,
                    'PYTHONHASHSEED': str(task['seed']),
                    'PYTHONDONTWRITEBYTECODE': '1',
                    'OMP_NUM_THREADS': '10',
                    'MKL_NUM_THREADS': '10',
                },
            )
            try:
                d.write(root / 'active.json', {
                    'output': str(output),
                    'request': str(req),
                    'controller_pid': os.getpid(),
                    'controller_identity': d.process_identity(os.getpid()),
                    'worker_pid': process.pid,
                    'worker_identity': d.process_identity(process.pid),
                })
                while process.poll() is None:
                    d.stopped(root)
                    time.sleep(1)
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                if not (output / 'status.json').exists():
                    d.write(output / 'status.json', {'status': 'interrupted', 'error_type': 'InterruptedError'})
                raise
        result = d.read(output / 'status.json') if (output / 'status.json').exists() else {'status': 'running'}
        result = d.exit_state(result, process.returncode or (1 if result.get('status') == 'running' else 0))
        if result.get('error_type') == 'UnclassifiedWorkerExit':
            d.write(output / 'status.json', result)
        d.event(
            root, 'worker_end',
            output=str(output),
            task=task['id'],
            returncode=process.returncode,
            status=result.get('status'),
            error_type=result.get('error_type'),
        )
        (root / 'active.json').unlink(missing_ok=True)
        return result


def check(output, baseline_root=BASELINE_ROOT):
    output = Path(output).resolve()
    guard_output(output, baseline_root)
    verify_config_matches_run01(baseline_root)
    output.mkdir(parents=True, exist_ok=False)
    identity = source()
    hardware = c.environment()
    commands = []
    test_sources = output / 'test_sources'
    test_sources.mkdir()
    for pattern in TEST_PATTERNS:
        tests = sorted((d.ROOT / 'tests').glob(pattern))
        if not tests:
            raise FileNotFoundError(f'Missing test file matching {pattern}')
        for test in tests:
            shutil.copy2(test, test_sources / test.name)
        command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern]
        name = pattern.replace('*', 'all') + '.log'
        with c.gpu_slot(output), (output / name).open('w') as stream:
            result = subprocess.run(
                command,
                cwd=d.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={**os.environ, 'OMP_NUM_THREADS': '10', 'MKL_NUM_THREADS': '10'},
            )
        commands.append({'command': command, 'log': name, 'returncode': result.returncode})
        log = (output / name).read_text()
        if result.returncode or not re.search(r'Ran [1-9]\d* tests? in', log) or 'skipped=' in log:
            raise RuntimeError(f'Supplement checks failed, see {output / name}')
    if identity != source() or any(
        c.hashes(d.ROOT / 'tests', [p.name]) != {p.name: d.sha(p)}
        for p in test_sources.glob('*.py')
    ):
        raise ValueError('Source or tests changed during correctness checks')
    receipt = {
        'status': 'passed',
        'protocol': PROTOCOL,
        'source': identity,
        'environment': hardware,
        'commands': commands,
    }
    d.write(output / 'verification.json', receipt)
    d.seal(output)
    return receipt


def preflight(checks, output, baseline_root=BASELINE_ROOT):
    from ..formal_v1 import confirmation_report as cr
    checks = Path(checks).resolve()
    output = Path(output).resolve()
    guard_output(output, checks, baseline_root)
    verify_config_matches_run01(baseline_root)
    d.verify_seal(checks)
    hardware, identity = c.environment(), source()
    receipt = d.read(checks / 'verification.json')
    if (receipt['status'], receipt['environment'], receipt['source']) != ('passed', hardware, identity):
        raise ValueError('Current environment and source require a fresh correctness check')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(checks, output / 'checks')
    validation = c.hashes(c.DATA, c.VALID_FILES)
    expected_validation = {name: c.OFFICIAL[name] for name in c.VALID_FILES}
    if validation != expected_validation:
        raise ValueError('Official FB15k-237 training or validation files differ from OFFICIAL hashes')
    c.copy_inputs(c.DATA, output / 'valid/FB15K237', validation)
    binding_payload = {'source': identity, 'environment': hardware}
    task = {'id': f'P-{BATCH_SIZE}-{GROUP}-550', 'kind': 'P', 'group': GROUP, 'seed': 550}
    output_path = output / 'attempts' / task['id']
    result = launch_worker(
        output, output_path, task, config().to_dict(), binding_payload,
        output / 'valid/FB15K237', validation,
    )
    if result['status'] != 'complete':
        raise RuntimeError(f'Preflight failed at {task["id"]}: {result}')
    d.verify_seal(output_path)
    cr.rank_file(output_path / 'validation.json', 17535)
    if result['peak_reserved_bytes'] >= 0.9 * result['total_bytes']:
        raise RuntimeError('Preflight reserved CUDA memory exceeded 90% threshold')
    record = {
        'status': 'passed',
        'protocol': PROTOCOL,
        'group': GROUP,
        'batch_size': BATCH_SIZE,
        'source': identity,
        'environment': hardware,
        'validation': validation,
        'probe': result,
    }
    d.write(output / 'preflight.json', record)
    d.seal(output)
    return record


def estimate(task, measured):
    phase = task['kind']
    if phase == 'Q':
        seconds = 1000 * measured['measured_seconds'] + 100 * measured['validation_seconds']
        basis = 'seed 550 complete training epoch ×1000 and full validation ×100'
    elif phase == 'E':
        seconds = measured['validation_seconds'] * 20466 / 17535
        basis = 'seed 550 full validation scaled by official test/validation query count'
    else:
        raise ValueError(f'Unexpected phase: {phase!r}')
    return {'seconds': seconds, 'scheduled_seconds': 1.30 * seconds, 'basis': basis}


def freeze(preparation, root, baseline_root=BASELINE_ROOT):
    from . import report as sr
    preparation = Path(preparation).resolve()
    root = Path(root).resolve()
    baseline_root = Path(baseline_root).resolve()
    guard_output(root, preparation, baseline_root)
    d.verify_seal(preparation)
    prep = d.read(preparation / 'preflight.json')
    if (
        prep['status'] != 'passed'
        or prep['batch_size'] != BATCH_SIZE
        or prep['source'] != source()
        or prep['environment'] != c.environment()
    ):
        raise ValueError('Freeze requires a passing current preflight at batch_size=5000')
    if prep['validation'] != c.hashes(c.DATA, c.VALID_FILES):
        raise ValueError('Official training or validation identity changed')
    test_identity = d.sha(c.DATA / c.TEST_FILE)
    if test_identity != c.OFFICIAL[c.TEST_FILE]:
        raise ValueError('Official test file differs from OFFICIAL hash')
    verify_config_matches_run01(baseline_root)
    baseline = sr.load_baseline(baseline_root)

    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(preparation, root / 'preflight')
    c.copy_inputs(preparation / 'valid/FB15K237', root / 'inputs/valid/FB15K237', prep['validation'])
    source_sha256 = _copy_source_snapshot(root / 'source', prep['source'])
    shutil.copy2(BRIEF_DOC, root / 'PROTOCOL.md')

    tasks = catalog()
    cards = []
    for task in tasks:
        command = [
            sys.executable, '-B', '-m', 'src.py.experiments.formal_v1_suppl',
            'run-task', '--run', str(root), '--task', task['id'],
        ]
        card = {
            **task,
            'command': command,
            'config': config().to_dict(),
            'estimate': estimate(task, prep['probe']),
            'prior_phases': ['Q'] if task['kind'] == 'E' else [],
        }
        d.write(root / 'cards' / f'{task["id"]}.json', card)
        cards.append(card)
    (root / 'TASKS.md').write_text(
        f'# {len(cards)} 张补充实验独立任务卡（M10-CPU）\n\n'
        + '\n'.join(
            f'- {card["id"]} · {card["estimate"]["scheduled_seconds"]/3600:.3f} 小时（含 30%）· `{shlex.join(card["command"])}`'
            for card in cards
        )
        + '\n'
    )
    git_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=d.ROOT, text=True).strip()
    git_branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=d.ROOT, text=True).strip()
    git_tracked_dirty = bool(
        subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=d.ROOT, text=True).strip()
    )
    record = {
        'protocol': PROTOCOL,
        'group': GROUP,
        'seeds': list(SEEDS),
        'source': prep['source'],
        'environment': prep['environment'],
        'execution_policy': EXECUTION_POLICY,
        'config': config().to_dict(),
        'validation': prep['validation'],
        'test_sha256': test_identity,
        'baseline': {
            'run01_freeze_sha256': baseline['hashes']['run01_freeze_sha256'],
            'run01_archive_sha256': baseline['hashes']['run01_archive_sha256'],
            'analysis01_sha256': baseline['hashes']['analysis01_sha256'],
        },
        'tasks': tasks,
        'protocol_sha256': d.sha(root / 'PROTOCOL.md'),
        'cards_sha256': d.seal(root / 'cards'),
        'source_sha256': source_sha256,
        'preflight_sha256': d.sha(root / 'preflight/artifacts.json'),
        'task_index_sha256': d.sha(root / 'TASKS.md'),
        'git_head': git_head,
        'git_branch': git_branch,
        'git_tracked_dirty': git_tracked_dirty,
        'created_unix': time.time(),
    }
    d.write(root / 'freeze.json', record)
    d.write(root / 'freeze_seal.json', {'sha256': d.sha(root / 'freeze.json')})
    d.write(root / 'status.json', {'status': 'frozen', 'completed': 0, 'tasks': len(cards)})
    return {
        'status': 'frozen',
        'protocol': PROTOCOL,
        'batch_size': BATCH_SIZE,
        'tasks': len(cards),
        'git_head': git_head,
        'git_tracked_dirty': git_tracked_dirty,
        'scheduled_hours': sum(card['estimate']['scheduled_seconds'] for card in cards) / 3600,
    }


def read_freeze(root):
    root = Path(root)
    record = d.read(root / 'freeze.json')
    if (
        d.read(root / 'freeze_seal.json')['sha256'] != d.sha(root / 'freeze.json')
        or record['protocol'] != PROTOCOL
        or record['tasks'] != catalog()
        or record['config'] != config().to_dict()
    ):
        raise ValueError('Frozen supplement protocol, config, or task order changed')
    for name, key in (
        ('PROTOCOL.md', 'protocol_sha256'),
        ('TASKS.md', 'task_index_sha256'),
        ('cards/artifacts.json', 'cards_sha256'),
        ('source/artifacts.json', 'source_sha256'),
        ('preflight/artifacts.json', 'preflight_sha256'),
    ):
        if d.sha(root / name) != record[key]:
            raise ValueError(f'Frozen material changed: {name}')
    for name in ('cards', 'source', 'preflight'):
        d.verify_seal(root / name)
    return record


def binding(root, record):
    return {
        'source': record['source'],
        'environment': record['environment'],
        'freeze_sha256': d.sha(Path(root) / 'freeze.json'),
    }


def gate_payload(root, record, outcomes, verified):
    required = {task['id'] for task in record['tasks'] if task['kind'] == 'Q'}
    pretest = {row['task']['id']: row for row in verified if row['task']['kind'] == 'Q'}
    if set(pretest) != required:
        raise ValueError('All 12 Q tasks are required before official test access')
    return {
        'freeze_sha256': d.sha(Path(root) / 'freeze.json'),
        'test_sha256': record['test_sha256'],
        'outcomes': {key: outcomes[key] for key in sorted(required)},
        'selection': {key: pretest[key]['selection'] for key in sorted(required)},
    }


def open_gate(root, record, outcomes, baseline_root=BASELINE_ROOT):
    from . import report as sr
    root = Path(root)
    required = [task for task in record['tasks'] if task['kind'] == 'Q']
    if any(outcomes.get(task['id'], {}).get('status') != 'complete' for task in required):
        raise ValueError('All 12 Q tasks are required before official test access')
    verified = [sr.verify_task(root, record, task, outcomes[task['id']]) for task in required]
    baseline = sr.load_baseline(baseline_root)
    sr.verify_baseline_pairing(verified, baseline)
    gate = gate_payload(root, record, outcomes, verified)
    if d.sha(c.DATA / c.TEST_FILE) != record['test_sha256']:
        raise ValueError('Official test identity differs from freeze')
    gate_dir = root / 'official_test'
    if gate_dir.exists():
        d.verify_seal(gate_dir)
        if d.read(gate_dir / 'selection.json') != gate:
            raise ValueError('Selection or pre-test outcomes changed after gate opening')
    else:
        staging = root / f'.gate-{os.getpid()}-{time.time_ns()}'
        identities = {**record['validation'], c.TEST_FILE: record['test_sha256']}
        dataset = staging / 'FB15K237'
        c.copy_inputs(root / 'inputs/valid/FB15K237', dataset, record['validation'])
        shutil.copy2(c.DATA / c.TEST_FILE, dataset / c.TEST_FILE)
        if c.hashes(dataset, identities) != identities:
            raise ValueError('Gated dataset changed during copy')
        d.write(staging / 'selection.json', gate)
        d.seal(staging)
        staging.rename(gate_dir)
    return gate


def dispatch(root, record, task, output, gate):
    phase = task['kind']
    inputs = Path(root) / 'inputs/valid/FB15K237'
    input_hashes = record['validation']
    selection = None
    bound = binding(root, record)
    if phase == 'E':
        if gate is None:
            raise ValueError('Official test gate is required')
        inputs = Path(root) / 'official_test/FB15K237'
        input_hashes = {**input_hashes, c.TEST_FILE: record['test_sha256']}
        selection = gate['selection']['Q' + task['id'][1:]]
        bound['gate_sha256'] = d.sha(Path(root) / 'official_test/selection.json')
    return launch_worker(root, output, task, record['config'], bound, inputs, input_hashes, selection)


def run_one(root, record, task, prior, resume, gate):
    from . import report as sr
    root = Path(root)
    directory = root / 'jobs' / task['id']
    numbers = sorted({int(path.name.split('.')[0].split('-')[1]) for path in directory.glob('attempt-*')})
    if prior and prior['status'] == 'complete':
        sr.verify_task(root, record, task, prior)
        return prior
    infra = 0
    for index in numbers:
        path = directory / f'attempt-{index:02d}'
        state = d.read(path / 'status.json') if (path / 'status.json').exists() else {'status': 'interrupted'}
        if state['status'] == 'complete':
            if (path / 'artifacts.json').is_file():
                result = c.outcome(root, path, state)
                sr.verify_task(root, record, task, result)
                return result
            d.write(path / 'recovery.json', {'prior_state': state, 'recovered_unix': time.time()})
            state = {**state, 'status': 'interrupted', 'error_type': 'UnsealedCompletion'}
        if state['status'] == 'running':
            state = d.recover_running(root, path, state)
        if not (path / 'artifacts.json').exists():
            d.write(path / 'status.json', state)
            d.seal(path)
        d.verify_seal(path)
        if c.interrupted(state):
            if not resume:
                raise InterruptedError(f'{task["id"]} requires explicit --resume')
        elif state.get('error_type') == 'InfrastructureError':
            infra += 1
            if infra >= 2:
                return {**state, 'path': path.relative_to(root).as_posix()}
        else:
            return {**state, 'path': path.relative_to(root).as_posix()}
    index = max(numbers, default=0) + 1
    while True:
        d.stopped(root)
        path = directory / f'attempt-{index:02d}'
        state = dispatch(root, record, task, path, gate)
        if state['status'] == 'complete':
            result = c.outcome(root, path, state)
            sr.verify_task(root, record, task, result)
            return result
        if state.get('error_type') != 'InfrastructureError' or infra:
            return {**state, 'path': path.relative_to(root).as_posix()}
        infra += 1
        d.event(root, 'retry_infrastructure', task=task['id'], previous_attempt=index)
        index += 1


def queue(root, task_id=None, phase=None, seeds=None, resume=False, baseline_root=BASELINE_ROOT):
    root = Path(root).resolve()
    if (root / 'artifacts.json').exists():
        raise FileExistsError('Closed supplement run is immutable')
    record = read_freeze(root)
    if source() != record['source'] or c.environment() != record['environment']:
        raise ValueError('Live source or environment changed after freeze')
    seed_filter = parse_seeds(seeds)
    tasks = [
        task for task in record['tasks']
        if (not task_id or task['id'] == task_id)
        and (not phase or task['kind'] == phase)
        and (seed_filter is None or task['seed'] in seed_filter)
    ]
    if not tasks:
        raise ValueError('No matching frozen tasks')
    with d.lock(root):
        if (root / 'active.json').exists():
            active = d.read(root / 'active.json')
            for key in ('worker_identity', 'controller_identity'):
                identity = active.get(key)
                if identity and d.process_identity(identity['pid']) == identity:
                    raise RuntimeError('Previous worker or controller remains alive')
        if resume:
            (root / 'STOP').unlink(missing_ok=True)
        outcomes = d.read(root / 'outcomes.json') if (root / 'outcomes.json').exists() else {}
        gate = None
        try:
            for task in tasks:
                d.stopped(root)
                if outcomes.get(task['id'], {}).get('status') != 'complete':
                    next_task = next(
                        item for item in record['tasks']
                        if outcomes.get(item['id'], {}).get('status') != 'complete'
                    )
                    if next_task != task:
                        raise ValueError(f'Frozen order requires {next_task["id"]} before {task["id"]}')
                if task['kind'] == 'E' and gate is None:
                    gate = open_gate(root, record, outcomes, baseline_root=baseline_root)
                d.write(root / 'status.json', {
                    'status': 'running',
                    'task': task['id'],
                    'completed': sum(x['status'] == 'complete' for x in outcomes.values()),
                    'tasks': len(record['tasks']),
                })
                result = run_one(root, record, task, outcomes.get(task['id']), resume, gate)
                outcomes[task['id']] = result
                d.write(root / 'outcomes.json', outcomes)
                if c.interrupted(result):
                    raise InterruptedError(f'Explicit resume required after {task["id"]}')
                if result['status'] != 'complete':
                    raise RuntimeError(f'Dispatch halted at {task["id"]}: {result.get("error")}')
            count = sum(x['status'] == 'complete' for x in outcomes.values())
            status_label = (
                'complete' if count == len(record['tasks'])
                else 'selection_complete' if count == len(SEEDS)
                else 'partial_complete'
            )
            result = {'status': status_label, 'completed': count, 'tasks': len(record['tasks'])}
            d.write(root / 'status.json', result)
            return result
        except BaseException as exc:
            d.write(root / 'status.json', {
                'status': 'interrupted' if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 'failed',
                'error': str(exc),
            })
            raise


def worker(request_path):
    import torch
    from ..formal_v1 import confirmation_jobs
    request_path = Path(request_path).resolve()
    request = d.read(request_path)
    d.arm_parent_death(request['controller_pid'])
    root = Path(request['run']).resolve()
    active = d.read(root / 'active.json')
    if (
        active['controller_pid'] != os.getppid()
        or Path(active['request']).resolve() != request_path
        or Path(active['output']).resolve() != Path(request['output']).resolve()
    ):
        raise ValueError('Worker requires the active controller launch record')
    task = request['task']
    cfg = config()
    if request['config'] != cfg.to_dict() or task['group'] != GROUP or task['kind'] not in ('P', 'Q', 'E'):
        raise ValueError('Worker task or config outside M10-CPU supplement protocol')
    env = c.environment()
    if torch.get_num_threads() != 10 or torch.get_num_interop_threads() != 1:
        raise RuntimeError(
            f'Unexpected thread settings: torch={torch.get_num_threads()}, '
            f'interop={torch.get_num_interop_threads()}'
        )
    bound = request['binding']
    if bound['source'] != source() or bound['environment'] != env:
        raise ValueError('Worker source or environment changed')
    phase = task['kind']
    if phase == 'P':
        expected = {'id': f'P-{BATCH_SIZE}-{GROUP}-550', 'kind': 'P', 'group': GROUP, 'seed': 550}
        if task != expected or Path(request['output']).resolve() != (root / 'attempts' / task['id']).resolve():
            raise ValueError('Invalid supplement preflight task')
        inputs = root / 'valid/FB15K237'
        expected_hashes = {name: c.OFFICIAL[name] for name in c.VALID_FILES}
    else:
        record = read_freeze(root)
        if (
            task not in record['tasks']
            or record['config'] != request['config']
            or Path(request['output']).resolve().parent != (root / 'jobs' / task['id']).resolve()
        ):
            raise ValueError('Worker task outside frozen supplement catalog')
        expected_binding = binding(root, record)
        inputs = root / 'inputs/valid/FB15K237'
        expected_hashes = record['validation']
        if phase == 'E':
            gate_dir = root / 'official_test'
            d.verify_seal(gate_dir)
            gate_path = gate_dir / 'selection.json'
            gate = d.read(gate_path)
            expected_binding['gate_sha256'] = d.sha(gate_path)
            required = {item['id'] for item in record['tasks'] if item['kind'] == 'Q'}
            if (
                set(gate['outcomes']) != required
                or any(item['status'] != 'complete' for item in gate['outcomes'].values())
                or gate['selection'].get('Q' + task['id'][1:]) != request['selection']
                or gate['freeze_sha256'] != expected_binding['freeze_sha256']
                or gate['test_sha256'] != record['test_sha256']
            ):
                raise ValueError('Test request differs from fixed selection')
            inputs = gate_dir / 'FB15K237'
            expected_hashes = {**expected_hashes, c.TEST_FILE: record['test_sha256']}
        if bound != expected_binding:
            raise ValueError('Worker binding differs from freeze')
    if phase != 'E' and request['selection'] is not None:
        raise ValueError('Only an E worker may receive a test selection')
    if Path(request['data_dir']).resolve() != inputs.resolve() or request['input_hashes'] != expected_hashes:
        raise ValueError('Invalid worker input paths or identities')
    return confirmation_jobs.execute(request, cfg)


def main(argv):
    parser = argparse.ArgumentParser(description='muKG M10-CPU quality supplement experiment')
    commands = parser.add_subparsers(dest='command', required=True)
    defaults = {'check': 'checks-01', 'preflight': 'preflight-01', 'freeze': 'run-01', 'analyze': 'analysis-01'}
    for name, default in defaults.items():
        cmd_p = commands.add_parser(name)
        cmd_p.add_argument('--output', type=Path, default=OUTPUT / default)
        if name == 'preflight':
            cmd_p.add_argument('--checks', type=Path, default=OUTPUT / 'checks-01')
        if name == 'freeze':
            cmd_p.add_argument('--preflight', type=Path, default=OUTPUT / 'preflight-01')
        if name == 'analyze':
            cmd_p.add_argument('--run', type=Path, default=OUTPUT / 'run-01')
        if name in ('check', 'preflight', 'freeze', 'analyze'):
            cmd_p.add_argument('--baseline-dir', type=Path, default=BASELINE_ROOT)
    for name in ('run-task', 'run-queue', 'status', 'stop'):
        cmd_p = commands.add_parser(name)
        cmd_p.add_argument('--run', type=Path, default=OUTPUT / 'run-01')
        if name in ('run-task', 'run-queue'):
            cmd_p.add_argument('--resume', action='store_true')
            cmd_p.add_argument('--baseline-dir', type=Path, default=BASELINE_ROOT)
        if name == 'run-task':
            cmd_p.add_argument('--task', required=True)
        if name == 'run-queue':
            cmd_p.add_argument('--phase', choices=PHASES)
            cmd_p.add_argument('--seeds', default=None)
    verify_p = commands.add_parser('verify')
    verify_p.add_argument('--analysis', type=Path, required=True)
    verify_p.add_argument('--baseline-dir', type=Path, default=BASELINE_ROOT)
    worker_p = commands.add_parser('_worker')
    worker_p.add_argument('--request', type=Path, required=True)
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        d.STOPPED = True
        raise InterruptedError(f'Signal {signum}')

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    cmd = args.command
    if cmd == 'status':
        result = d.status(args.run)
    elif cmd == 'stop':
        root = args.run.resolve()
        if not (root / 'status.json').is_file():
            raise ValueError('Unknown supplement run')
        if (root / 'artifacts.json').exists():
            result = {'status': 'already_closed'}
        else:
            d.write(root / 'STOP', {'requested_unix': time.time()})
            result = {'status': 'stop_requested'}
    elif cmd == 'check':
        result = check(args.output.resolve(), baseline_root=args.baseline_dir.resolve())
    elif cmd == 'preflight':
        result = preflight(args.checks.resolve(), args.output.resolve(), baseline_root=args.baseline_dir.resolve())
    elif cmd == 'freeze':
        result = freeze(args.preflight.resolve(), args.output.resolve(), baseline_root=args.baseline_dir.resolve())
    elif cmd in ('run-task', 'run-queue'):
        result = queue(
            args.run.resolve(),
            getattr(args, 'task', None),
            getattr(args, 'phase', None),
            getattr(args, 'seeds', None),
            args.resume,
            baseline_root=args.baseline_dir.resolve(),
        )
    elif cmd == 'analyze':
        from .report import analyze
        result = analyze(args.run.resolve(), args.output.resolve(), baseline_root=args.baseline_dir.resolve())
    elif cmd == 'verify':
        from .report import verify_analysis
        result = verify_analysis(args.analysis.resolve(), baseline_root=args.baseline_dir.resolve())
    elif cmd == '_worker':
        path = args.request.resolve()
        try:
            result = worker(path)
        except Exception as exc:
            target = path.with_name(path.name.removesuffix('.request.json'))
            if path.name.endswith('.request.json') and not target.exists():
                import traceback
                target.mkdir()
                (target / 'error.log').write_text(traceback.format_exc())
                d.write(target / 'status.json', {
                    'status': 'interrupted' if isinstance(exc, InterruptedError) else 'failed',
                    'error_type': type(exc).__name__,
                    'error': str(exc),
                })
                d.seal(target)
            raise
    else:
        raise ValueError(f'Unknown command: {cmd!r}')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

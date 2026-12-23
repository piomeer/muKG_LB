"""Relation-type stratification on the frozen confirmation-v1 quality runs (read only).

Part 1 (CPU): per-side test MRR by relation type from each E task's test_metrics.json.
Part 2 (GPU): self-adversarial head-weight share and ESS by relation type, using each
Q task's validation-selected best.pt, under the mixed (M00) and single-direction (M10) rules.

Every input file is checked against the SHA-256 recorded in analysis-01. Nothing under
confirmation_v1 is written. Results go to --out.
"""
import argparse, hashlib, json, math, random, re, sys
from collections import defaultdict
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/py'))
from experiments.formal_v1 import data, core
from experiments.formal_v1.mechanism_sampling import PolicySampler

CATS = ('1-1', '1-N', 'N-1', 'N-N')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def categories(train, relations):
    """Bordes 2013 / TransH convention: mean tails per (h,r) and heads per (r,t), threshold 1.5."""
    hr, rt = defaultdict(set), defaultdict(set)
    for h, r, t in train:
        hr[h, r].add(t); rt[r, t].add(h)
    tph, hpt = defaultdict(list), defaultdict(list)
    for (h, r), s in hr.items(): tph[r].append(len(s))
    for (r, t), s in rt.items(): hpt[r].append(len(s))
    cat = {}
    for r in range(relations):
        a = sum(tph[r])/len(tph[r]); b = sum(hpt[r])/len(hpt[r])
        cat[r] = ('1' if b < 1.5 else 'N')+'-'+('1' if a < 1.5 else 'N')
    return cat


def geo(values):
    n = len(values)
    logs = [math.log(v) for v in values]
    mean = sum(logs)/n
    if n < 2:
        return {'ratio': math.exp(mean), 'n': n}
    sd = math.sqrt(sum((x-mean)**2 for x in logs)/(n-1))
    # two-sided 95% t quantiles for small n
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
          10: 2.262, 11: 2.228, 12: 2.201}.get(n, 1.96)
    half = tq*sd/math.sqrt(n)
    return {'ratio': math.exp(mean), 'ci95': [math.exp(mean-half), math.exp(mean+half)], 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--confirmation', default=str(ROOT/'output/results/confirmation_v1'))
    ap.add_argument('--out', default=str(ROOT/'output/results/thesis_relation_strat_v1'))
    ap.add_argument('--groups', default='A,M00,M10-GPU')
    ap.add_argument('--seeds', default='501-512')
    ap.add_argument('--positives', type=int, default=20000)
    ap.add_argument('--skip-weights', action='store_true')
    ap.add_argument('--checkpoint-override', help='testing only: use this .pt for every group')
    ap.add_argument('--metrics-override', help='testing only: use this test_metrics.json for every group')
    a = ap.parse_args()
    conf = Path(a.confirmation); out = Path(a.out)
    if out.resolve().is_relative_to(conf.resolve()):
        raise SystemExit('--out must be outside confirmation_v1')
    lo, hi = map(int, a.seeds.split('-')); seeds = range(lo, hi+1)
    groups = a.groups.split(',')
    artifacts = json.loads((conf/'analysis-01/artifacts.json').read_text())
    tasks = {t['task']['id']: t for t in json.loads((conf/'analysis-01/recomputed_tasks.json').read_text())}
    archive = conf/'analysis-01/archive'

    d = data.load(ROOT/'src/py/data/FB15K237', include_test=True)
    n, R, train, test = d['entities'], d['relations'], d['train'], d['test']
    cat = categories(train, R)
    result = {'relation_counts': {c: sum(v == c for v in cat.values()) for c in CATS},
              'test_queries_per_category': {c: sum(cat[r] == c for _, r, _ in test) for c in CATS},
              'inputs': {}, 'test_mrr': {}, 'test_mrr_ratio': {}, 'weights': {}, 'weights_per_seed': {}}

    def checked(rel):
        path = archive/rel
        expect = artifacts['archive/'+rel]['sha256']
        if sha(path) != expect:
            raise SystemExit(f'SHA-256 mismatch: {path}')
        result['inputs'][rel] = expect
        return path

    # Part 1: per-side test MRR by relation type
    per = defaultdict(dict)  # per[group][seed] = {cat: {side: mrr}}
    for g in groups:
        for s in seeds:
            if a.metrics_override:
                path = Path(a.metrics_override)
            else:
                cands = sorted(k[len('archive/'):] for k in artifacts
                               if re.fullmatch(rf'archive/jobs/E-{re.escape(g)}-{s}/attempt-\d+/test_metrics\.json', k))
                if len(cands) != 1:
                    raise SystemExit(f'Expected one test_metrics for E-{g}-{s}, found {cands}')
                path = checked(cands[0])
            ranks = json.loads(path.read_text())['ranks']
            if len(ranks['head']) != len(test) or len(ranks['tail']) != len(test):
                raise SystemExit('Rank count does not match test split')
            row = {}
            for c in CATS:
                idx = [i for i, (_, r, _) in enumerate(test) if cat[r] == c]
                row[c] = {side: sum(1/ranks[side][i] for i in idx)/len(idx) for side in ('head', 'tail')}
            per[g][s] = row
        result['test_mrr'][g] = {c: {side: sum(per[g][s][c][side] for s in seeds)/len(seeds)
                                     for side in ('head', 'tail')} for c in CATS}
    for g in groups:
        if g == 'A':
            continue
        result['test_mrr_ratio'][f'{g}/A'] = {c: {side: geo([per[g][s][c][side]/per['A'][s][c][side] for s in seeds])
                                                  for side in ('head', 'tail')} for c in CATS}

    # Part 2: head-weight share and ESS by relation type on selected checkpoints
    if not a.skip_weights:
        rng = random.Random(2)
        batch = torch.tensor(rng.sample(train, a.positives), device='cuda')
        cs = [cat[r] for r in batch[:, 1].tolist()]
        index = {c: torch.tensor([i for i, x in enumerate(cs) if x == c], device='cuda') for c in CATS}
        for g in groups:
            rows = []
            for s in seeds:
                if a.checkpoint_override:
                    path = Path(a.checkpoint_override)
                else:
                    sel = tasks[f'Q-{g}-{s}']['selection']
                    path = checked(sel['checkpoint'])
                    if sha(path) != sel['checkpoint_sha256']:
                        raise SystemExit(f'Selection hash mismatch: {path}')
                state = torch.load(path, map_location='cuda', weights_only=True)
                model = core.TransE(n, R).cuda(); model.load_state_dict(state.get('model', state)); model.eval()
                row = {}
                with torch.no_grad():
                    for rule in ('M00', 'M10'):
                        sampler = PolicySampler(n, R, 150, train, rule, seed=9, device='cuda')
                        neg = torch.cat([sampler.generate(batch[i:i+5000]) for i in range(0, len(batch), 5000)])
                        # Score in chunks: 20,000 x 150 x 250 floats at once exceeds 8 GB of VRAM.
                        z = torch.cat([model(x[:, :, 0], x[:, :, 1], x[:, :, 2]) for x in neg.split(1000)])
                        w = torch.softmax(-2.0*z, -1)
                        head = (neg[:, :, 0] != batch[:, None, 0])
                        share = (w*head).sum(-1); ess = 1/(w**2).sum(-1)
                        row[rule] = {'all': {'head_share': share.mean().item(), 'ess': ess.mean().item()},
                                     **{c: {'head_share': share[index[c]].mean().item(),
                                            'ess': ess[index[c]].mean().item(), 'rows': len(index[c])}
                                        for c in CATS if len(index[c])}}
                rows.append(row)
            result['weights_per_seed'][g] = dict(zip(map(str, seeds), rows))
            result['weights'][g] = {rule: {k: {m: sum(r[rule][k][m] for r in rows)/len(rows)
                                               for m in ('head_share', 'ess')}
                                           for k in rows[0][rule]} for rule in ('M00', 'M10')}
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    if not a.skip_weights:
        print('peak VRAM MiB', torch.cuda.max_memory_allocated() >> 20)
    print(json.dumps({k: result[k] for k in ('relation_counts', 'test_mrr_ratio', 'weights')}, indent=1))


if __name__ == '__main__':
    main()

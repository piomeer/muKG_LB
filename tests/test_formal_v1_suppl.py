import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from src.py.experiments.formal_v1 import confirmation as c, confirmation_jobs as jobs, runtime
from src.py.experiments.formal_v1_suppl import report as sr, runner as r


class ProtocolTests(unittest.TestCase):
    def test_catalog_exact_24_tasks(self):
        tasks = r.catalog()
        self.assertEqual(len(tasks), 24)
        self.assertEqual(len({t['id'] for t in tasks}), 24)
        expected_ids = (
            [f'Q-M10-CPU-{s}' for s in range(501, 513)]
            + [f'E-M10-CPU-{s}' for s in range(501, 513)]
        )
        self.assertEqual([t['id'] for t in tasks], expected_ids)
        self.assertTrue(all(t['group'] == 'M10-CPU' for t in tasks))

    def test_config_matches_run01_except_protocol(self):
        run01_cfg = r.verify_config_matches_run01()
        suppl_cfg = r.config().to_dict()
        self.assertEqual(suppl_cfg['protocol'], 'confirmation-v1-suppl-m10cpu')
        self.assertEqual(run01_cfg['protocol'], 'confirmation-v1')
        self.assertEqual(
            {k: v for k, v in suppl_cfg.items() if k != 'protocol'},
            {k: v for k, v in run01_cfg.items() if k != 'protocol'},
        )

    def test_parse_seeds(self):
        self.assertEqual(r.parse_seeds('501-503'), {501, 502, 503})
        self.assertEqual(r.parse_seeds('504,506,512'), {504, 506, 512})
        self.assertIsNone(r.parse_seeds(None))
        with self.assertRaises(ValueError):
            r.parse_seeds('500-503')
        with self.assertRaises(ValueError):
            r.parse_seeds('510-505')

    def test_guard_output_blocks_protected_dirs(self):
        for bad in (
            Path(c.__file__).parent / 'sub',
            Path(r.__file__).parent / 'sub',
            r.BASELINE_ROOT / 'sub',
            c.DATA / 'sub',
        ):
            with self.assertRaises(ValueError):
                r.guard_output(bad)

    def test_load_baseline_verifies_real_confirmation_v1(self):
        baseline = sr.load_baseline()
        self.assertEqual(len(baseline['records']['Q']['A']), 12)
        self.assertEqual(len(baseline['records']['Q']['M10-GPU']), 12)
        self.assertEqual(len(baseline['records']['E']['A']), 12)
        self.assertEqual(len(baseline['records']['E']['M10-GPU']), 12)
        self.assertEqual(baseline['hashes']['run01_archive_sha256'],
                         '2201c903a9e4d259a4192743eb2838f5ff73b6c8c7e266eaaa40068438a8bdf4')

    def test_decide_primary_all_four_branches(self):
        interim = sr.decide_primary({
            'n_pairs': 3, 'missing_seeds': list(range(504, 513)),
            'geometric_mean': 1.001, 'ci95': [0.99, 1.012],
        })
        self.assertEqual(interim['verdict'], 'interim_no_decision')

        supported = sr.decide_primary({
            'n_pairs': 12, 'missing_seeds': [],
            'geometric_mean': 1.001, 'ci95': [0.995, 1.007],
        })
        self.assertEqual(supported['verdict'], 'supported_no_material_effect')

        insufficient = sr.decide_primary({
            'n_pairs': 12, 'missing_seeds': [],
            'geometric_mean': 1.005, 'ci95': [0.988, 1.023],
        })
        self.assertEqual(insufficient['verdict'], 'insufficient_evidence')

        effect = sr.decide_primary({
            'n_pairs': 12, 'missing_seeds': [],
            'geometric_mean': 1.025, 'ci95': [1.015, 1.035],
        })
        self.assertEqual(effect['verdict'], 'environment_effect_detected')
        self.assertIn('M10-GPU 高于 M10-CPU', effect['headline_sentence'])

    def test_open_gate_refuses_incomplete_q(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'All 12 Q tasks'):
                r.open_gate(root, {'tasks': r.catalog()}, {'Q-M10-CPU-501': {'status': 'complete'}})
            self.assertFalse((root / 'official_test').exists())

    def test_worker_cli_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'jobs/Q-M10-CPU-501/attempt-01'
            task = r.catalog()[0]
            fake_proc = MagicMock()
            fake_proc.pid = 999999
            fake_proc.poll.return_value = 0
            fake_proc.returncode = 0

            def write_status(*args, **kwargs):
                output.mkdir(parents=True, exist_ok=True)
                (output / 'status.json').write_text(json.dumps({'status': 'complete'}))
                return fake_proc

            with (
                patch.object(c, 'gpu_slot'),
                patch.object(r.d, 'gpu_processes', return_value=[]),
                patch.object(r.d, 'process_identity', return_value={'pid': 1, 'start_tick': '1'}),
                patch.object(r.subprocess, 'Popen', side_effect=write_status) as popen,
            ):
                result = r.launch_worker(
                    root, output, task, r.config().to_dict(), {}, root / 'inputs', {},
                )
            self.assertEqual(result['status'], 'complete')
            cmd = popen.call_args.args[0]
            self.assertIn('src.py.experiments.formal_v1_suppl', cmd)
            self.assertIn('_worker', cmd)
            self.assertNotIn('src.py.experiments.formal_v1', cmd)

    def test_synthetic_summarize_and_render_report(self):
        baseline = sr.load_baseline()
        results = []
        for seed in r.SEEDS:
            ref_q = baseline['records']['Q']['M10-GPU'][seed]
            ref_e = baseline['records']['E']['M10-GPU'][seed]
            results.append({
                'task': {'id': f'Q-M10-CPU-{seed}', 'kind': 'Q', 'group': 'M10-CPU', 'seed': seed},
                'initial_weights': ref_q['initial_weights'],
                'order': ref_q['order'],
                'selection': dict(ref_q['selection']),
                'history': ref_q['history'],
                'epoch_mean_seconds': 10.6,
                'training_seconds': 10600.0,
                'validation_seconds': 2760.0,
                'wall_seconds': 13400.0,
            })
            results.append({
                'task': {'id': f'E-M10-CPU-{seed}', 'kind': 'E', 'group': 'M10-CPU', 'seed': seed},
                'metrics': ref_e['metrics'],
                'test_seconds': 37.5,
                'wall_seconds': 38.0,
            })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            out = Path(tmp) / 'analysis'
            root.mkdir()
            out.mkdir()
            (root / 'freeze.json').write_text(json.dumps({'protocol': r.PROTOCOL}))
            record = {
                'config': r.config().to_dict(),
                'git_head': '0' * 40,
                'git_branch': 'exp/m10cpu-quality',
                'git_tracked_dirty': False,
                'execution_policy': r.EXECUTION_POLICY,
                'environment': {
                    'torch_threads': 10, 'interop_threads': 1,
                    'gpu': 'RTX 3070', 'torch': '2.7.1+cu118', 'python': '3.13.12',
                },
                'tasks': r.catalog(),
            }
            data = sr.summarize(root, record, results, {}, baseline)
            self.assertEqual(data['primary_decision']['verdict'], 'supported_no_material_effect')
            self.assertAlmostEqual(data['comparisons']['M10-GPU/M10-CPU']['overall']['mrr']['geometric_mean'], 1.0, places=12)
            sr.render_report(out, data)
            text = (out / 'report.md').read_text()
            self.assertIn('执行环境对精度无实质影响（支持）', text)
            self.assertIn('M10-CPU / A', text)


class CudaAcceptanceTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'Actual CUDA required')
    def test_m10cpu_sampler_on_cpu_and_model_on_cuda(self):
        ds = {'entities': 256, 'relations': 2, 'train': [(0, 0, 1), (2, 1, 3), (1, 0, 1), (0, 0, 0)]}
        batch = torch.tensor(ds['train'][:2])
        cfg = r.config()
        identities = {}
        models = {}
        for group in ('A', 'M10-GPU', 'M10-CPU'):
            model, opt, sampler = jobs.build(ds, cfg, group, 550, 'cuda')
            identities[group] = jobs.weights_identity(model)
            models[group] = (model, opt, sampler)
            self.assertTrue(all(p.is_cuda for p in model.parameters()))
        self.assertEqual(identities['A'], identities['M10-CPU'])
        self.assertEqual(identities['M10-GPU'], identities['M10-CPU'])

        model, opt, sampler = models['M10-CPU']
        self.assertEqual(sampler.device, torch.device('cpu'))
        negatives = sampler.generate(batch)
        self.assertEqual(negatives.device, torch.device('cpu'))
        for pos, row in zip(batch.tolist(), negatives.tolist()):
            self.assertTrue(all(tuple(triple) not in ds['train'] for triple in row))
            self.assertTrue(all(h == pos[0] or t == pos[2] for h, rel, t in row))
            heads = sum(h != pos[0] for h, _, _ in row)
            self.assertIn(heads, (0, cfg.negatives))

        before = model.ent_embeddings.weight.detach().clone()
        loss, parts = runtime.step(model, opt, sampler, batch, cfg, 'cuda', trace=True, split_sampling=True)
        self.assertTrue(loss.is_cuda)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(sum(parts[k] for k in jobs.COMPONENTS), parts['total_step_ns'])
        self.assertFalse(torch.equal(before, model.ent_embeddings.weight.detach()))

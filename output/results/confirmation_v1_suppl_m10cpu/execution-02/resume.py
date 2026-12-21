"""Documented recovery and continuation driver for confirmation-v1-suppl-m10cpu run-01.

Mirrors ``output/results/confirmation_v1/execution-02/resume.py`` without modifying
``src/py/experiments/formal_v1_suppl/``, ``src/py/experiments/formal_v1/``, or any
frozen artifact in ``run-01/``.
"""
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path.cwd()))

from src.py.experiments.formal_v1 import confirmation as c, diagnostics as d
from src.py.experiments.formal_v1_suppl import report as sr, runner as r

ROOT = r.OUTPUT / 'run-01'
EXEC_DIR = r.OUTPUT / 'execution-02'
QUIET_SECONDS = 1200
POLL_SECONDS = 30
MAX_INFRA_ATTEMPTS = 6


def wait_gpu_quiet(root, quiet_seconds=QUIET_SECONDS, poll_seconds=POLL_SECONDS):
    """Wait until external GPU compute processes stay absent for ``quiet_seconds``."""
    quiet_since = None
    busy_logged = False
    while True:
        d.stopped(root)
        others = [pid for pid in d.gpu_processes() if pid != os.getpid()]
        if others:
            quiet_since = None
            if not busy_logged:
                d.event(
                    root,
                    'waiting_gpu_quiet_window',
                    compute_pids=others,
                    quiet_target_seconds=quiet_seconds,
                )
                busy_logged = True
            d.write(root / 'status.json', {
                'status': 'waiting_gpu_quiet',
                'compute_pids': others,
                'quiet_elapsed_seconds': 0.0,
                'quiet_target_seconds': quiet_seconds,
            })
        else:
            busy_logged = False
            now = time.monotonic()
            if quiet_since is None:
                quiet_since = now
            elapsed = now - quiet_since
            if elapsed >= quiet_seconds:
                d.event(
                    root,
                    'gpu_quiet_window_ready',
                    quiet_elapsed_seconds=round(elapsed, 2),
                    quiet_target_seconds=quiet_seconds,
                )
                return
            d.write(root / 'status.json', {
                'status': 'waiting_gpu_quiet',
                'compute_pids': [],
                'quiet_elapsed_seconds': round(elapsed, 1),
                'quiet_target_seconds': quiet_seconds,
            })
        time.sleep(poll_seconds)


def _list_attempt_dirs(task_dir):
    if not task_dir.exists():
        return []
    found = []
    for path in task_dir.iterdir():
        if path.is_dir() and path.name.startswith('attempt-'):
            suffix = path.name.split('-', 1)[1]
            if suffix.isdigit():
                found.append((int(suffix), path))
    return sorted(found, key=lambda item: item[0])


def main():
    record = r.read_freeze(ROOT)
    if r.source() != record['source'] or c.environment() != record['environment']:
        raise ValueError('Current source or environment differs from frozen run-01')

    with d.lock(ROOT):
        if (ROOT / 'STOP').exists():
            raise InterruptedError('A user stop is pending')
        if (ROOT / 'active.json').exists():
            active = d.read(ROOT / 'active.json')
            for key in ('worker_identity', 'controller_identity'):
                identity = active.get(key)
                if identity and d.process_identity(identity['pid']) == identity:
                    raise RuntimeError('Previous worker or controller remains alive')

        outcomes = d.read(ROOT / 'outcomes.json') if (ROOT / 'outcomes.json').exists() else {}
        gate = None

        for task in record['tasks']:
            d.stopped(ROOT)
            task_id = task['id']

            if outcomes.get(task_id, {}).get('status') == 'complete':
                sr.verify_task(ROOT, record, task, outcomes[task_id])
                continue

            if task['kind'] == 'E' and gate is None:
                gate = r.open_gate(ROOT, record, outcomes)

            task_dir = ROOT / 'jobs' / task_id
            existing = _list_attempt_dirs(task_dir)
            previous_artifacts = {}
            max_attempt_num = 0
            recovered = False

            for index, path in existing:
                max_attempt_num = max(max_attempt_num, index)
                d.verify_seal(path)
                state = d.read(path / 'status.json') if (path / 'status.json').exists() else {}
                if state.get('status') == 'complete':
                    outcome = c.outcome(ROOT, path, state)
                    sr.verify_task(ROOT, record, task, outcome)
                    outcomes[task_id] = outcome
                    d.write(ROOT / 'outcomes.json', outcomes)
                    recovered = True
                    break
                if state.get('error_type') != 'InfrastructureError':
                    raise RuntimeError(
                        f'Refusing automatic recovery for non-InfrastructureError attempt: '
                        f'{path.relative_to(ROOT)} ({state.get("error_type")}: {state.get("error")})'
                    )
                previous_artifacts[path.relative_to(ROOT).as_posix()] = d.sha(path / 'artifacts.json')

            if recovered:
                continue

            infra_failures = len(previous_artifacts)
            completed_task = False

            while infra_failures < MAX_INFRA_ATTEMPTS:
                d.stopped(ROOT)
                if infra_failures >= 1:
                    wait_gpu_quiet(ROOT)

                next_index = max_attempt_num + 1
                attempt_path = task_dir / f'attempt-{next_index:02d}'
                if attempt_path.exists() or attempt_path.with_name(attempt_path.name + '.request.json').exists():
                    raise FileExistsError(f'Attempt path already exists: {attempt_path}')

                completed_count = sum(x.get('status') == 'complete' for x in outcomes.values())
                if next_index >= 3:
                    receipt_path = ROOT / 'recovery' / f'recovery-{task_id}-attempt-{next_index:02d}.json'
                    if receipt_path.exists():
                        raise FileExistsError(receipt_path)
                    receipt = {
                        'authorization': (
                            'Autonomous accuracy-only continuation mirroring run-01 manual recovery '
                            'after external shared-GPU InfrastructureError interference.'
                        ),
                        'execution_policy_exception': (
                            f'Attempt {next_index} scheduled strictly for InfrastructureError recovery '
                            f'with {QUIET_SECONDS}s quiet GPU window (cap {MAX_INFRA_ATTEMPTS} attempts/task).'
                        ),
                        'freeze_sha256': d.sha(ROOT / 'freeze.json'),
                        'previous_attempt_artifacts': dict(previous_artifacts),
                        'previous_outcomes_sha256': d.sha(ROOT / 'outcomes.json'),
                        'verified_completed_tasks': completed_count,
                        'task': task,
                        'new_attempt': attempt_path.relative_to(ROOT).as_posix(),
                        'quiet_window_seconds': QUIET_SECONDS,
                        'started_unix': time.time(),
                    }
                    d.write(receipt_path, receipt)
                    d.event(
                        ROOT,
                        'documented_infrastructure_recovery',
                        task=task_id,
                        attempt=next_index,
                        receipt=receipt_path.relative_to(ROOT).as_posix(),
                    )

                d.write(ROOT / 'status.json', {
                    'status': 'running',
                    'task': task_id,
                    'attempt': next_index,
                    'completed': completed_count,
                    'tasks': len(record['tasks']),
                })

                result = r.dispatch(ROOT, record, task, attempt_path, gate)
                if result['status'] == 'complete':
                    outcome = c.outcome(ROOT, attempt_path, result)
                    sr.verify_task(ROOT, record, task, outcome)
                    outcomes[task_id] = outcome
                    d.write(ROOT / 'outcomes.json', outcomes)
                    if next_index >= 3:
                        d.event(ROOT, 'recovery_attempt_complete', task=task_id, attempt=next_index)
                    completed_task = True
                    break

                outcomes[task_id] = {**result, 'path': attempt_path.relative_to(ROOT).as_posix()}
                d.write(ROOT / 'outcomes.json', outcomes)
                if result.get('error_type') != 'InfrastructureError':
                    raise RuntimeError(f'Halted at {task_id}: {result}')

                d.verify_seal(attempt_path)
                previous_artifacts[attempt_path.relative_to(ROOT).as_posix()] = d.sha(attempt_path / 'artifacts.json')
                max_attempt_num = next_index
                infra_failures += 1
                d.event(
                    ROOT,
                    'retry_infrastructure',
                    task=task_id,
                    previous_attempt=next_index,
                    infra_failures=infra_failures,
                    max_infra_attempts=MAX_INFRA_ATTEMPTS,
                )

            if not completed_task:
                raise RuntimeError(f'Exhausted {MAX_INFRA_ATTEMPTS} InfrastructureError attempts at {task_id}')

        final_state = {
            'status': 'complete',
            'completed': sum(x.get('status') == 'complete' for x in outcomes.values()),
            'tasks': len(record['tasks']),
        }
        d.write(ROOT / 'status.json', final_state)
        return final_state


if __name__ == '__main__':
    def interrupt(signum, frame):
        d.STOPPED = True
        raise InterruptedError(f'User signal {signum}')

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        output = main()
        d.write(EXEC_DIR / 'driver-status.json', {**output, 'finished_unix': time.time()})
        print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else 'failed'
        d.write(ROOT / 'status.json', {'status': status, 'error_type': type(exc).__name__, 'error': str(exc)})
        d.write(EXEC_DIR / 'driver-status.json', {'status': status, 'error': str(exc), 'finished_unix': time.time()})
        raise

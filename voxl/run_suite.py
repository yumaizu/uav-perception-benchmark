#!/usr/bin/env python3
"""Run C0, C1 and C1-Max sequentially with one shared temperature reference."""
import argparse
import json
import os
import pathlib
import time
import benchmark


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, help='New suite output directory')
    p.add_argument('--duration', type=int, default=300)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--runs', type=int, default=3, help='Repetitions per configuration')
    p.add_argument('--temperature-tolerance', type=float, default=5.0)
    p.add_argument('--stable-seconds', type=int, default=10)
    p.add_argument('--cooldown-timeout', type=int, default=900)
    p.add_argument('--confirm-safe-bench', action='store_true',
                   help='Confirm disarmed, propellers removed, continuous external cooling, flight scripts stopped and operator nearby')
    args = p.parse_args()
    if not args.confirm_safe_bench or os.geteuid() != 0:
        p.error('Run as root and explicitly confirm a safe, supervised bench')
    if min(args.duration, args.runs) < 1 or args.warmup < 0:
        p.error('Invalid duration, warmup or repetition count')
    if not 0 < args.temperature_tolerance <= 5 or not 1 <= args.stable_seconds < args.cooldown_timeout:
        p.error('Require 0 < tolerance <= 5 C and 1 <= stable seconds < cooldown timeout')
    root = pathlib.Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    reference = root / 'temperature_reference.json'
    plan = [('C0', 'baseline', 5), ('C1', 'onboard', 5), ('C1_max', 'onboard', 0)]
    status = {
        'status': 'running',
        'configuration_order': [item[0] for item in plan],
        'completed_configurations': [],
        'duration_s': args.duration,
        'warmup_s': args.warmup,
        'repetitions_per_configuration': args.runs,
        'temperature_tolerance_c': args.temperature_tolerance,
        'stable_seconds': args.stable_seconds,
        'cooldown_timeout_s': args.cooldown_timeout,
    }
    status_path = root / 'suite_status.json'
    def save():
        with status_path.open('w') as f:
            json.dump(status, f, indent=2)
    start = time.monotonic()
    save()
    print('Suite: C0 -> C1 -> C1-Max | {} repetitions each'.format(args.runs), flush=True)
    print('All starts share the first accepted C0 temperature reference.', flush=True)
    print('Keep external cooling on and remain nearby; Ctrl+C cancels the suite.', flush=True)
    print('Results: {}'.format(root), flush=True)
    try:
        for name, mode, skip in plan:
            status['active_configuration'] = name
            save()
            print('\n=== {} ==='.format(name), flush=True)
            # Invoke the existing guarded runner in-process. This preserves its
            # signal handling and subprocess cleanup; no parallel benchmarks.
            benchmark.main([
                mode, '--out', str(root / name),
                '--duration', str(args.duration), '--warmup', str(args.warmup),
                '--runs', str(args.runs), '--skip', str(skip),
                '--auto-start', '--temperature-reference', str(reference),
                '--temperature-tolerance', str(args.temperature_tolerance),
                '--stable-seconds', str(args.stable_seconds),
                '--cooldown-timeout', str(args.cooldown_timeout),
                '--confirm-safe-bench',
            ])
            # Refuse to advance unless every repetition actually completed.
            for i in range(1, args.runs + 1):
                with (root / name / ('run_%02d' % i) / 'status.json').open() as f:
                    run_status = json.load(f)
                if run_status.get('status') != 'complete' or run_status.get('start_temperature_comparable') is not True:
                    raise RuntimeError('Incomplete or unmatched repetition in {}'.format(name))
            status['completed_configurations'].append(name)
            save()
        status['status'] = 'complete'
        status['active_configuration'] = None
        print('Suite complete: {}'.format(root), flush=True)
        return 0
    except BaseException as exc:
        status['status'] = 'aborted'
        status['reason'] = str(exc) or type(exc).__name__
        print('Suite aborted: {}. No further configurations will start.'.format(status['reason']), flush=True)
        if isinstance(exc, KeyboardInterrupt):
            return 130
        return 1
    finally:
        status['elapsed_s'] = time.monotonic() - start
        if reference.exists():
            status['shared_temperature_reference_c'] = benchmark.load_reference(reference)
        save()


if __name__ == '__main__':
    raise SystemExit(main())

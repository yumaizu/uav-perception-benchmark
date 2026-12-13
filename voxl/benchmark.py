#!/usr/bin/env python3
"""Python 3.6+: guarded stationary VOXL benchmark. No flight commands."""
import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import threading
import time
import hashlib
import select
import sys


def thermal_reason(record, limit=80.0):
    flags = record['flags']
    for flag in ('cpu_overheat_critical', 'cpu_overheat_warn', 'memory_leak_detected', 'cpu_overload'):
        if flags.get(flag):
            return flag
    if flags.get('cpu_governor') != 'cool' or flags.get('automatic_pitmode_enabled') is not True or flags.get('pitmode_active') is not True:
        return 'expected cool governor and active automatic pit mode'
    temps = [float(c['temp_c']) for c in record['cpus']]
    temps += [float(record[k]['temp_c']) for k in ('gpu', 'memory')]
    if not all(-20 < t < 150 for t in temps) or max(temps) >= limit:
        return 'temperature outside bench limit: {:.1f} C'.format(max(temps))
    return None


def temperatures(record):
    return {
        'cpu_max_c': max(float(c['temp_c']) for c in record['cpus']),
        'gpu_c': float(record['gpu']['temp_c']),
        'memory_c': float(record['memory']['temp_c']),
    }


def format_temperatures(values):
    return 'CPU {:.1f} C | GPU {:.1f} C | RAM {:.1f} C'.format(
        values['cpu_max_c'], values['gpu_c'], values['memory_c'])


def comparable_temperatures(current, reference, tolerance=5.0):
    return all(abs(current[k] - reference[k]) <= tolerance for k in reference)


class CooldownGate:
    """Require a sustained temperature match using fresh telemetry samples."""
    def __init__(self, reference=None, tolerance=5.0, hold_seconds=10):
        self.reference = reference
        self.tolerance = tolerance
        self.hold_seconds = hold_seconds
        self.candidate = None
        self.since = None

    def update(self, current, sample_time):
        if max(current.values()) >= 70:
            self.candidate = self.since = None
            return False
        if self.reference is None and self.candidate is None:
            self.candidate = dict(current)
        target = self.reference if self.reference is not None else self.candidate
        if not comparable_temperatures(current, target, self.tolerance):
            self.candidate = self.since = None
            return False
        if self.since is None:
            self.since = sample_time
        return sample_time - self.since >= self.hold_seconds


def load_reference(path):
    if path is None or not path.exists():
        return None
    with path.open() as f:
        values = json.load(f)
    keys = {'cpu_max_c', 'gpu_c', 'memory_c'}
    if not isinstance(values, dict) or set(values) != keys:
        raise ValueError('Invalid temperature reference file')
    values = {k: float(v) for k, v in values.items()}
    if not all(-20 < v < 70 for v in values.values()):
        raise ValueError('Temperature reference must be finite and below 70 C')
    return values


def stamp():
    return int(time.clock_gettime(time.CLOCK_MONOTONIC) * 1e9)


class Reader:
    def __init__(self, cmd, path, callback=None):
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1, start_new_session=True)
        self.path = path
        self.callback = callback
        self.error = None
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            with open(str(self.path), 'w') as f:
                for line in self.proc.stdout:
                    now = stamp()
                    f.write(line)
                    f.flush()
                    if self.callback:
                        self.callback(line, now)
        except Exception as exc:
            self.error = str(exc)

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.thread.join(timeout=3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['baseline', 'onboard', 'validate', 'guard'])
    p.add_argument('--out', required=True)
    p.add_argument('--duration', type=int, default=300)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--skip', type=int, choices=[0, 5], default=5)
    p.add_argument('--confirm-safe-bench', action='store_true', help='Confirm disarmed, propellers removed, external airflow, no flight script running')
    p.add_argument('--auto-start', action='store_true', help='Start all repetitions automatically after temperature stabilization; supervise the bench')
    p.add_argument('--temperature-reference', type=pathlib.Path, help='Shared JSON temperature reference; created from the first accepted start if absent')
    p.add_argument('--cooldown-timeout', type=int, default=900, help='Maximum seconds to wait before aborting an automatic start')
    p.add_argument('--stable-seconds', type=int, default=10, help='Seconds of consecutive matching fresh temperature samples')
    p.add_argument('--temperature-tolerance', type=float, default=5.0, help='Maximum absolute difference in C for each sensor (up to 5)')
    args = p.parse_args(argv)
    if not args.confirm_safe_bench or min(args.duration, args.runs) < 1 or args.warmup < 0:
        p.error('Safe bench confirmation and valid durations required')
    if os.geteuid() != 0:
        p.error('Run as root on the VOXL')
    if not 0 < args.temperature_tolerance <= 5 or not 1 <= args.stable_seconds < args.cooldown_timeout:
        p.error('Require 0 < temperature tolerance <= 5 C and 1 <= stable seconds < cooldown timeout')
    if args.temperature_reference is not None and not args.auto_start:
        p.error('--temperature-reference requires --auto-start')
    if not args.auto_start and not sys.stdin.isatty():
        p.error('Run interactively in a terminal for start confirmation')
    print('Preparing {} benchmark: {} run(s), {} s warmup, {} s measurement, skip={}'.format(
        args.mode, args.runs, args.warmup, args.duration, args.skip), flush=True)
    print('Output: {}'.format(args.out), flush=True)
    root = pathlib.Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    conf = '/etc/modalai/voxl-tflite-server.conf'
    shutil.copyfile(conf, str(root / 'original_tflite_config.json'))
    shutil.copyfile('/etc/modalai/voxl-cpu-monitor.conf', str(root / 'cpu_monitor_config.txt'))
    config = json.load(open(conf))
    config['skip_n_frames'] = args.skip
    if config.get('output_pipe_prefix') != 'yolo' or config.get('input_pipe', '').rstrip('/').split('/')[-1] != 'hires_timestamped':
        raise SystemExit('Expected hires_timestamped input and yolo output prefix; inspect config before running')
    with open(str(root / 'benchmark_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    with open(str(root / 'model_sha256.txt'), 'w') as f, open(config['model'], 'rb') as model:
        f.write(hashlib.sha256(model.read()).hexdigest() + '  ' + config['model'] + '\n')
    for name, cmd in [('version', ['voxl-version']), ('services', ['voxl-inspect-services'])]:
        with open(str(root / (name + '.txt')), 'w') as f:
            subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    # Linux process comm is truncated to 15 characters; use exact executable basename via ps.
    def tflite_running():
        return subprocess.call(['pgrep', '-f', r'(^|/)voxl-tflite-server( |$)'], stdout=subprocess.DEVNULL) == 0
    if tflite_running():
        raise SystemExit('Existing TFLite server detected; stop it manually before benchmark')

    starts = []
    reference_path = args.temperature_reference or (root / 'temperature_reference.json')
    reference = load_reference(reference_path) if args.auto_start else None

    def run(index):
        out = root / ('run_%02d' % index)
        out.mkdir()
        print('\nRun {}/{} | {}'.format(index, args.runs, args.mode), flush=True)
        readers = []
        files = []
        state = {'last': None, 'reason': None, 'record': None, 'measurement_start_ns': None, 'measurement_end_ns': None}
        status = {'status': 'aborted'}
        resource = open(str(out / 'resources.jsonl'), 'w'); files.append(resource)
        def sample(line, now):
            try:
                obj = json.loads(line)
            except ValueError:
                return
            reason = thermal_reason(obj)
            obj['receive_ns'] = now
            obj['receive_wall_ns'] = int(time.time()*1e9)
            resource.write(json.dumps(obj) + '\n'); resource.flush()
            state.update(last=time.monotonic(), record=obj)
            if reason:
                state['reason'] = reason
        def launch(cmd, filename, callback=None):
            r = Reader(['stdbuf', '-oL', '-eL'] + cmd, out / filename, callback)
            readers.append(r)
            return r
        def check():
            if state['reason']:
                raise RuntimeError(state['reason'])
            if state['last'] is None or time.monotonic() - state['last'] > 4:
                raise RuntimeError('Thermal telemetry missing or stale')
            for r in readers:
                if r.proc.poll() is not None or r.error:
                    raise RuntimeError('Logger/server stopped: ' + str(r.path) + ' ' + str(r.error))
        def monitored_sleep(seconds, phase):
            begin = time.monotonic()
            until = begin + seconds
            next_report = begin
            while time.monotonic() < until:
                check()
                now = time.monotonic()
                if now >= next_report:
                    elapsed = min(seconds, int(now - begin))
                    print('[{}/{}] {} {}/{} s ({:3.0f}%) | {} | CPU load {:.1f}% | GPU load {:.1f}%'.format(
                        index, args.runs, phase, elapsed, seconds,
                        100.0 * elapsed / seconds,
                        format_temperatures(temperatures(state['record'])),
                        state['record']['totals']['total_util_pct'],
                        state['record']['gpu']['util_pct']), flush=True)
                    next_report = now + 5
                time.sleep(min(0.1, max(0, until - time.monotonic())))
            check()

        def automatic_start():
            nonlocal reference
            print('Automatic start: keep external airflow on and supervise the disarmed aircraft.', flush=True)
            if reference is not None:
                print('Shared temperature reference: ' + format_temperatures(reference), flush=True)
            else:
                print('First accepted start will establish the shared reference.', flush=True)
            gate = CooldownGate(reference, args.temperature_tolerance, args.stable_seconds)
            deadline = time.monotonic() + args.cooldown_timeout
            next_report = 0
            last_sample = None
            while True:
                check()
                now = time.monotonic()
                if now >= deadline:
                    raise RuntimeError('Automatic cooldown timeout: temperature target not reached')
                record = state['record']
                current = temperatures(record)
                sample_time = record['receive_ns'] / 1e9
                if sample_time != last_sample:
                    last_sample = sample_time
                    if gate.update(current, sample_time):
                        check()
                        if reference is None:
                            # Exclusive creation prevents silently replacing a suite reference.
                            with reference_path.open('x') as f:
                                json.dump(current, f, indent=2)
                            reference = dict(current)
                        status['start_temperature_c'] = current
                        status['first_run_start_temperature_c'] = starts[0] if starts else current
                        status['previous_run_start_temperature_c'] = starts[-1] if starts else None
                        status['shared_temperature_reference_c'] = reference
                        status['start_temperature_comparable'] = comparable_temperatures(current, reference, args.temperature_tolerance)
                        status['temperature_tolerance_c'] = args.temperature_tolerance
                        status['stable_seconds'] = args.stable_seconds
                        print('Auto-start: ' + format_temperatures(current), flush=True)
                        return current
                if now >= next_report:
                    target = reference if reference is not None else gate.candidate
                    hold = max(0, sample_time - gate.since) if gate.since is not None else 0
                    print('Cooldown | {} | target {} | stable {:.0f}/{} s | timeout in {:.0f} s'.format(
                        format_temperatures(current),
                        format_temperatures(target) if target is not None else 'below 70 C',
                        min(hold, args.stable_seconds), args.stable_seconds,
                        max(0, deadline - now)), flush=True)
                    next_report = now + 5
                time.sleep(.2)

        def confirm_start():
            print('Keep fan running; aircraft disarmed and propellers removed.', flush=True)
            print('Press Enter to start, or type q to abort. Temperatures update every 2 s.', flush=True)
            if starts:
                print('First run start:    ' + format_temperatures(starts[0]), flush=True)
                print('Previous run start: ' + format_temperatures(starts[-1]), flush=True)
                print('Aim for +/-5 C of the first run for each sensor. Type start to explicitly accept a temperature difference.', flush=True)
            next_report = 0
            while True:
                check()
                now = time.monotonic()
                current = temperatures(state['record'])
                safe_start = max(current.values()) < 70
                comparable = not starts or comparable_temperatures(current, starts[0])
                if now >= next_report:
                    message = 'READY' if safe_start and comparable else (
                        'COOL BELOW 70 C' if not safe_start else 'OUTSIDE +/-5 C TARGET')
                    print('Current: {} | {}'.format(format_temperatures(current), message), flush=True)
                    next_report = now + 2
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                if not ready:
                    continue
                line = sys.stdin.readline()
                if not line or line.strip().lower() == 'q':
                    raise KeyboardInterrupt('operator cancelled before start')
                command = line.strip().lower()
                check()
                current = temperatures(state['record'])
                if max(current.values()) >= 70:
                    print('Start refused: all sensors must be below 70 C.', flush=True)
                    continue
                comparable = not starts or comparable_temperatures(current, starts[0])
                if command not in ('', 'start'):
                    print('Press Enter to start, or q to abort.', flush=True)
                    continue
                if not comparable and command != 'start':
                    print('Outside temperature target. Continue cooling or type start to record an explicit deviation.', flush=True)
                    continue
                status['start_temperature_c'] = current
                status['first_run_start_temperature_c'] = starts[0] if starts else current
                status['previous_run_start_temperature_c'] = starts[-1] if starts else None
                status['start_temperature_comparable'] = comparable
                print('Starting run: ' + format_temperatures(current), flush=True)
                return current
        def cam(pipe):
            dest = open(str(out / (pipe + '.jsonl')), 'w'); files.append(dest)
            def callback(line, now):
                try:
                    obj = json.loads(line)
                    for frame in obj['data']:
                        row = dict(frame)
                        row['receive_ns'] = now
                        # Never use inspector latency_ms or assume output timestamp is capture time.
                        dest.write(json.dumps(row) + '\n')
                    dest.flush()
                except (ValueError, KeyError, TypeError):
                    pass
            return launch(['voxl-inspect-cam', '-j', pipe], pipe + '.raw.log', callback)
        try:
            launch(['voxl-inspect-cpu', '-j'], 'resources.raw.log', sample)
            deadline = time.monotonic() + 4
            while state['last'] is None and time.monotonic() < deadline:
                time.sleep(.1)
            check()
            initial = automatic_start() if args.auto_start else confirm_start()
            check()
            if tflite_running():
                raise RuntimeError('Unexpected existing TFLite process before repetition')
            timing = None
            if args.mode in ('onboard', 'validate'):
                print('Starting TFLite server; waiting for output pipe...', flush=True)
                timing = launch(['voxl-tflite-server', '-t', '-p', str(root / 'benchmark_config.json')], 'timing.log')
                deadline = time.monotonic() + 30
                while not os.path.isdir('/run/mpa/yolo_tflite'):
                    check()
                    if time.monotonic() > deadline:
                        raise RuntimeError('No yolo_tflite pipe')
                    time.sleep(.2)
                monitored_sleep(args.warmup, 'Warmup')
                cam('hires_timestamped'); cam('yolo_tflite')
                if args.mode == 'validate':
                    cam('hires_color')
            else:
                monitored_sleep(args.warmup, 'Warmup')
            print('Measurement started. Progress every 5 s; Ctrl+C aborts.', flush=True)
            check()
            status['measurement_start_temperature_c'] = temperatures(state['record'])
            status['timing_start_bytes'] = timing.path.stat().st_size if timing else None
            status['measurement_start_ns'] = stamp()
            monitored_sleep(args.duration, 'Measurement')
            status['measurement_end_ns'] = stamp()
            status['measurement_end_temperature_c'] = temperatures(state['record'])
            status['timing_end_bytes'] = timing.path.stat().st_size if timing else None
            status['status'] = 'complete'
            starts.append(initial)
            print('Run {}/{} complete | {}'.format(index, args.runs,
                format_temperatures(status['measurement_end_temperature_c'])), flush=True)
        except BaseException as exc:
            status['reason'] = str(exc) or type(exc).__name__
            raise
        finally:
            # Stop inference immediately; never send flight commands or change governors.
            for r in sorted(readers, key=lambda r: 0 if r.path.name == 'timing.log' else 1):
                r.stop()
            for f in files:
                f.close()
            with open(str(out / 'status.json'), 'w') as f:
                json.dump(status, f, indent=2)
            print(json.dumps(status), flush=True)
    def terminate(signum, frame):
        raise KeyboardInterrupt('termination requested')
    signal.signal(signal.SIGTERM, terminate)
    for i in range(1, args.runs + 1):
        run(i)
    print('All repetitions complete. Results: {}'.format(root), flush=True)


if __name__ == '__main__':
    main()

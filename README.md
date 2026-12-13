# UAV Perception Benchmark

Stationary and retrospective experimental tools for the ICRCA 2027 study of perception latency, computational allocation, and physical aircraft response. No scripts arm the UAV, send intervention commands, or modify system configuration. Original flight software and data are not included. No license is assigned pending the author's decision.

## Safety first

**Do not benchmark a hot aircraft.** Restore the original CPU monitor configuration (automatic pit mode enabled, normal governor `auto`, pit-mode governor `cool`), remove propellers, keep the aircraft disarmed, disable any flight-trigger application, and provide continuous external airflow. The VOXL runner requires explicit operator confirmation, checks the cool governor and pit mode, starts only below 70 °C across monitored sensors, stops its own processes at 80 °C, and rejects thermal, overload, memory-leak or stale-telemetry flags. These conservative thresholds are experimental limits, not manufacturer ratings. The guard is not a hardware interlock: supervise the aircraft, disconnect power safely after shutdown if temperatures remain high, and stop other loads if a guard aborts. It cannot stop unrelated services or remotely shut down a workstation. Do not deliberately reproduce overheating. Do not fly using these scripts.

## Configurations

| ID | Test | Notes |
|---|---|---|
| C0 | VOXL background load, YOLO off | Same services and scene as C1 |
| C1 | VOXL 2 YOLOv8n TFLite GPU | Original skip=5, approximately 5 FPS |
| C1-Max | VOXL 2 YOLOv8n, skip=0 | Optional, only with thermal headroom; separate config copy |
| C2 | RTX 6000 Ada YOLOv8n | Matched model family; document weights, backend, precision, input dimensions |
| C3 | RTX 6000 Ada YOLO26x | Same workstation as C2 |

Use 30 s warmup, 300 s measurement, three independent runs per configuration. Use a repeatable static target, consistent lighting, cooling, background services and starting temperature. Record any deviations; do not equate stationary cool-mode conditions with flight conditions. A matched model family alone does not control runtime, precision, resolution, preprocessing or transport. For C2/C3, keep stream and backend settings fixed; optionally compare skip=5 separately from unrestricted frame selection. Report actual output rates, not advertised camera FPS.

## VOXL 2 (SDK 1.6.3, Python 3.6+)

Copy the `voxl/` directory onto the aircraft. The runner uses only the Python standard library plus existing ModalAI tools and Linux `stdbuf`/`pgrep`. It checks for an existing TFLite process, copies the configuration (without changing the live file), records versions and model hash, and starts/stops only its own subprocesses. Run as root on the disarmed aircraft. Use a new output directory for each command. The default mode is interactive in a terminal; use `--auto-start` for hands-free starts while remaining near the aircraft. Before every repetition, the runner displays live CPU (hottest core), GPU and memory temperatures every two seconds; press Enter when ready or q to abort. Subsequent runs show the first and previous start temperatures. The target is within ±5 °C of the first start for each sensor; type `start` to explicitly accept and record a deviation. The below-70 °C start requirement and all thermal guards still apply, including while waiting. During warmup and measurement the runner prints elapsed time, progress, temperatures and system CPU/GPU load every five seconds. `status.json` records pre-warmup start temperatures, comparability and measurement-start/end temperatures. Keep continuous external cooling.

```sh
# First validate timestamps for 10 s, not a 5-minute test.
python3 voxl/benchmark.py validate --out results/timestamp_validation --duration 10 --runs 1 --confirm-safe-bench

# Main benchmark (after validation; keep a fan running).
python3 voxl/benchmark.py baseline --out results/C0 --confirm-safe-bench
python3 voxl/benchmark.py onboard --out results/C1 --confirm-safe-bench

# Optional unrestricted sampling; not required for the paper.
python3 voxl/benchmark.py onboard --skip 0 --out results/C1_max --confirm-safe-bench
```

### Automatic repetitions and complete onboard suite

Keep the fan on throughout, including cooldown. Remain nearby with the aircraft disarmed and propellers removed; automation eliminates repeated keyboard input, not the requirement to supervise the bench. Do not leave it running overnight or unattended. Stop immediately if cooling fails or the aircraft shows any sign of overheating.

```sh
# Auto-start a single configuration and all its repetitions:
python3 voxl/benchmark.py onboard --out results/C1_auto_$(date +%Y%m%d_%H%M%S) --auto-start --confirm-safe-bench

# Short smoke test of all three configurations (not publication data):
python3 voxl/run_suite.py --out results/suite_pilot_$(date +%Y%m%d_%H%M%S) --duration 10 --warmup 10 --runs 1 --confirm-safe-bench

# Full sequential suite, C0 -> C1 (skip=5) -> C1-Max (skip=0):
python3 voxl/run_suite.py --out results/suite_$(date +%Y%m%d_%H%M%S) --confirm-safe-bench
```

The suite runs three repetitions per configuration by default, with 30 s warmup and 300 s measurement each (49.5 minutes of warmup and measurement, plus setup/cooldown). It creates one `temperature_reference.json` using the first accepted C0 pre-warmup temperature sample (hottest CPU core, GPU and memory sensor). Every subsequent start must stay within ±5 °C of **each** reference sensor for at least 10 seconds of fresh telemetry, and all sensors must remain below 70 °C at start. The first start also requires a stable window. No operator override is accepted in automatic mode. The 80 °C abort threshold and other thermal/telemetry guards remain in force during waiting, warmup and recording. If matching takes longer than 900 seconds, or a repetition fails, the entire suite stops. These are conservative experimental controls rather than manufacturer ratings. C1-Max is a higher-load diagnostic; do the short supervised suite first.

Options: `--temperature-tolerance 3` for tighter matching, `--stable-seconds 15` for longer stabilization, and `--cooldown-timeout 1200` for a longer bounded wait. Each individual configuration retains its run-level `status.json`; the top-level `suite_status.json` tracks completed configurations and the shared reference. Starting temperature is matched before warmup, not forced equal during measurement; record actual measurement-start/end temperatures and frequency/temperature trajectories. Progress and live temperatures are printed every five seconds. Ctrl+C cancels the suite and invokes the runner's normal cleanup. Existing interactive commands continue to work. The automatic mode and suite require a hardware smoke test before the full experiment.

The output pipe is expected to be `/run/mpa/yolo_tflite`, and input `hires_timestamped`. For C1 the input and output inspectors are active concurrently to match frame IDs; their overhead is part of the measurement configuration. Validation also subscribes to `hires_color`. All timestamps are logged with signed arithmetic; inspector `latency_ms` is deliberately ignored because it was corrupted in the pilot. The raw logs remain available. `status.json` marks a run complete or aborted and provides measurement window and timing-log byte offsets. Do not silently include aborted runs in publication summaries. The original runner passed a short hardware validation; the interactive progress update still requires hardware testing.

## RTX workstation (Python 3.9+)

Install a CUDA-compatible PyTorch build and the remaining dependencies in a virtual environment. Record `pip freeze` after installation. Provide locally obtained, appropriate YOLO weights and your RTSP URL; the URL is not written into the configuration record. Keep the VOXL cool and under supervision. Run its `guard` mode concurrently during streaming, and manually stop the remote benchmark immediately if the guard aborts. The guard uses the same thermal checks, but has no automatic connection to the workstation. Start it before offboard processing and ensure it lasts the entire session.

```sh
# On VOXL, one run long enough to cover server setup and benchmark:
python3 voxl/benchmark.py guard --out results/C2_voxl_guard --warmup 0 --duration 420 --runs 1 --confirm-safe-bench

# On workstation:
python -m pip install -r offboard/requirements.txt
python offboard/benchmark.py --source 'rtsp://DRONE_IP:8900/live' --model yolov8n.pt --out results/C2/run_01 --half --confirm-safe-bench
python offboard/benchmark.py --source 'rtsp://DRONE_IP:8900/live' --model yolo26x.pt --out results/C3/run_01 --half --confirm-safe-bench
```

Before long offboard tests, run a short timestamp diagnostic with the same live timestamped RTSP URL, e.g. `python offboard/benchmark.py --source 'rtsp://DRONE_IP:8900/live' --model yolov8n.pt --out results/C2_pilot --duration 10 --warmup 10 --timestamp-sample-every 10 --half --confirm-safe-bench`. Start a supervised VOXL guard before starting the workstation test, e.g. use `--auto-start --duration 240 --warmup 0 --runs 1` with a unique output directory and wait for measurement to begin. Verify the guard is active throughout; stop workstation processing immediately on any guard failure. Record both hosts' clock synchronization status and time zones before and after the diagnostic. The RTSP URL above is an example; use the actual timestamped stream. The workstation runner now logs all decoded input frame IDs and dimensions in `input_frames.jsonl`, paired monotonic and wall-clock receipt/result timestamps in `frames.jsonl`, the model SHA-256 and software versions in `config.json`, and progress every five seconds. Optional timestamp sample PNGs contain the bottom quarter of selected source frames; they are for validating embedded timestamp readability and matching frame IDs, not for primary throughput measurements. The script does not yet decode the overlay or establish cross-host clock accuracy. Timestamp samples use synchronous image writes and should not be enabled for primary performance runs until their overhead has been assessed. Never equate workstation receipt-to-result latency with source-to-output latency.

Repeat each model in three separate runs with unique output paths and a corresponding drone guard log. `--imgsz` defaults to 640; verify the actual TFLite dimensions before claiming matching resolution. `--device` defaults to GPU 0. `--half` is optional; document the actual precision. A capture thread retains the latest selected frame (rather than building an unbounded queue); OpenCV/RTSP may still buffer internally. Use live RTSP for the real-time experiment; local video files are not paced and are not a substitute for the live stream. GPU counters are device-wide, not per-process. The first CPU sample can reflect monitor initialization. No flight command path is included.

## Analysis (workstation)

```sh
python -m pip install -r analysis/requirements.txt
python analysis/validate_timestamps.py results/timestamp_validation/run_01
python analysis/summarize.py results/C1/run_01
python analysis/summarize.py results/C2/run_01
python analysis/flight_regression.py data/flight_trial_regression_data.csv --out results/flight_regression
python -m unittest discover -s tests
```

The flight CSV is the existing paired export, intentionally not included. The script calculates the offboard slope, intercept, R², RMSE, MAE and HC3 confidence interval, with separate delay calibration and missing-condition sensitivity results. It does not infer pairs from missing records. For the stationary benchmark summarize each repetition separately and report across-run variability; do not treat every frame as an independent replicate.

### Measurement definitions

- **VOXL inference time**: differences between consecutive native cumulative timing totals within the measurement window (approximate per-frame increments; inspect inconsistencies). Zero postprocessing totals are not evidence of zero postprocessing cost.
- **VOXL output intervals**: local receipt timestamp differences of output metadata; not inference completion timestamps. Throughput counts outputs in the measurement window.
- **VOXL matched-frame timing**: input-inspector receipt to output-inspector receipt, not exposure-to-command latency. Use the `--validated-input-clock` analysis flag only after independent source timestamp semantics and frame ID checks. The validation utility reports metadata shifts; it cannot prove exposure timing or remove observer overhead.
- **RTX inference**: Ultralytics reported inference stage and separately synchronized `predict()` wall time. Local decoded-frame receipt to prediction result excludes upstream camera and network buffering; not directly equivalent to VOXL capture-to-result or flight frame-to-command latency. No full cross-host latency claim until embedded timestamps or synchronized source metadata are instrumented and validated.
- **Resource use**: system-wide CPU/GPU and RAM samples; MiB throughout. VOXL unified memory has no separate discrete VRAM value. Monitor both ends of offloading. Resource changes alone do not prove causal bottlenecks.

Do not insert incomparable timing boundaries into a single manuscript latency column. Report the separate definitions or leave unsupported metrics unavailable. The repository is a bench-test toolkit, not a safety assurance certification or flight control system.

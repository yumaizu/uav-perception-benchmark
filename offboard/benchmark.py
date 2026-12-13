#!/usr/bin/env python3
"""Stationary YOLO benchmark. No MAVSDK, UDP triggers or aircraft control."""
import argparse
import csv
import json
import pathlib
import platform
import subprocess
import threading
import time
import cv2
import psutil
import torch
import ultralytics
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='RTSP URL or local video; do not commit credentials')
    p.add_argument('--model', required=True, help='Local weights, e.g. yolov8n.pt')
    p.add_argument('--out', required=True)
    p.add_argument('--duration', type=int, default=300)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--half', action='store_true')
    p.add_argument('--skip', type=int, default=0)
    p.add_argument('--conf', type=float, default=.6)
    p.add_argument('--confirm-safe-bench', action='store_true')
    a = p.parse_args()
    if not a.confirm_safe_bench or a.duration <= 0 or a.warmup < 0 or a.skip < 0:
        p.error('Confirm safe disarmed bench with external cooling and valid durations')
    if not pathlib.Path(a.model).is_file():
        p.error('Provide existing local model weights')
    if not torch.cuda.is_available():
        p.error('CUDA required for the RTX comparison')
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=False)
    settings = vars(a).copy(); settings.pop('source')
    settings.update(platform=platform.platform(), torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__, gpu=torch.cuda.get_device_name(a.device))
    (out / 'config.json').write_text(json.dumps(settings, indent=2))
    stop = threading.Event(); lock = threading.Lock(); latest = [None]; error = []
    cap = cv2.VideoCapture(a.source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError('Cannot open source')
    model = YOLO(a.model)
    def capture():
        seq = 0
        try:
            while not stop.is_set():
                ok, frame = cap.read(); now = time.monotonic_ns()
                if not ok:
                    raise RuntimeError('Source ended or disconnected')
                seq += 1
                if (seq-1) % (a.skip+1) == 0:
                    with lock:
                        latest[0] = (seq, now, frame)
        except Exception as e:
            error.append(str(e)); stop.set()
        finally:
            cap.release()
    def resources():
        proc = psutil.Process(); proc.cpu_percent(); psutil.cpu_percent()
        with (out / 'resources.jsonl').open('w') as f:
            while not stop.is_set():
                row = {'receive_ns': time.monotonic_ns(), 'cpu_pct': psutil.cpu_percent(), 'ram_used_bytes': psutil.virtual_memory().used, 'process_cpu_pct': proc.cpu_percent(), 'process_rss_bytes': proc.memory_info().rss}
                try:
                    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,temperature.gpu', '--format=csv,noheader,nounits'], text=True, timeout=3)
                    row['gpu_samples'] = list(csv.reader(raw.splitlines(), skipinitialspace=True))
                except (OSError, subprocess.SubprocessError):
                    row['gpu_samples'] = None
                f.write(json.dumps(row)+'\n'); f.flush(); stop.wait(1)
    for target in (capture, resources):
        threading.Thread(target=target, daemon=True).start()
    status = {'status': 'aborted'}
    try:
        warm_end = time.monotonic() + a.warmup
        end = warm_end + a.duration
        last = None
        status['measurement_start_ns'] = int(warm_end*1e9)
        with (out/'frames.jsonl').open('w') as f:
            while time.monotonic() < end:
                if stop.is_set():
                    raise RuntimeError('; '.join(error) or 'Capture stopped')
                with lock:
                    item = latest[0]
                if item is None or item[0] == last:
                    time.sleep(.001); continue
                seq, received, frame = item; last = seq
                torch.cuda.synchronize(a.device)
                start = time.monotonic_ns()
                result = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, half=a.half, verbose=False)[0]
                torch.cuda.synchronize(a.device)
                finish = time.monotonic_ns()
                classes = result.boxes.cls.detach().cpu().tolist() if result.boxes is not None else []
                person = any(result.names[int(c)] == 'person' for c in classes)
                if start >= status['measurement_start_ns'] and finish <= int(end*1e9):
                    row = {'frame_id':seq,'receive_ns':received,'inference_start_ns':start,'result_ns':finish,'receipt_to_result_ms':(finish-received)/1e6,'predict_wall_ms':(finish-start)/1e6,'speed_ms':result.speed,'person_detected':person,'width':frame.shape[1],'height':frame.shape[0]}
                    f.write(json.dumps(row)+'\n'); f.flush()
        status.update(status='complete', measurement_end_ns=int(end*1e9))
    except BaseException as exc:
        status['reason'] = str(exc) or type(exc).__name__; raise
    finally:
        stop.set(); (out/'status.json').write_text(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()

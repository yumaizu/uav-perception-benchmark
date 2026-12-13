#!/usr/bin/env python3
"""Stationary YOLO benchmark. No MAVSDK, UDP triggers or aircraft control."""
import argparse
import csv
import contextlib
import os
import numpy as np
import hashlib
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
    p.add_argument('--conf', type=float, default=.25, help='Model prediction confidence threshold')
    p.add_argument('--person-conf', type=float, default=.6, help='Separate person decision threshold')
    p.add_argument('--timestamp-sample-every', type=int, default=0,
                   help='Diagnostic only: save the bottom quarter of every Nth measured output frame as a PNG (0 disables)')
    p.add_argument('--timestamp-record', action='store_true', help='Record packed binary timestamp regions for offline decoding')
    p.add_argument('--confirm-safe-bench', action='store_true')
    a = p.parse_args()
    if not a.confirm_safe_bench or a.duration <= 0 or a.warmup < 0 or a.skip < 0 or a.timestamp_sample_every < 0:
        p.error('Confirm safe disarmed bench with external cooling and valid durations')
    if not 0 <= a.conf <= a.person_conf <= 1:
        p.error('Require 0 <= --conf <= --person-conf <= 1')
    if not pathlib.Path(a.model).is_file():
        p.error('Provide existing local model weights')
    if not torch.cuda.is_available():
        p.error('CUDA required for the RTX comparison')
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=False)
    print('Preparing {} | GPU {} | warmup {} s | measurement {} s'.format(
        a.model, a.device, a.warmup, a.duration), flush=True)
    digest = hashlib.sha256()
    with open(a.model, 'rb') as weights:
        for block in iter(lambda: weights.read(1024*1024), b''):
            digest.update(block)
    if a.timestamp_sample_every:
        (out / 'timestamp_samples').mkdir()
        print('Timestamp sample images enabled: diagnostic run, not primary performance data.', flush=True)
    settings = vars(a).copy(); settings.pop('source')
    settings['rtsp_transport_options'] = os.environ.get('OPENCV_FFMPEG_CAPTURE_OPTIONS', '')
    settings['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    settings['timestamp_geometry'] = {'height':90, 'width':740, 'threshold':128, 'bitorder':'big'} if a.timestamp_record else None
    settings.update(platform=platform.platform(), torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__, gpu=torch.cuda.get_device_name(a.device), model_sha256=digest.hexdigest(), cuda_version=torch.version.cuda, local_timezone=list(time.tzname))
    (out / 'config.json').write_text(json.dumps(settings, indent=2))
    stop = threading.Event(); lock = threading.Lock(); latest = [None]; error = []
    print('Opening RTSP source...', flush=True)
    cap = cv2.VideoCapture(a.source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
    if not cap.isOpened():
        raise RuntimeError('Cannot open source')
    model = YOLO(a.model)
    predict_kwargs = dict(imgsz=a.imgsz, conf=a.conf, device=a.device, rect=True,
                          iou=.7, max_det=300, augment=False, verbose=False)
    # Do not pass half=False: newer Ultralytics warns on every invocation.
    # Preserve the legacy optional FP16 flag, but primary runs use default FP32.
    if a.half:
        predict_kwargs['half'] = True
    def capture():
        seq = 0
        try:
            with (out / 'input_frames.jsonl').open('w') as inputs:
                while not stop.is_set():
                    ok, frame = cap.read()
                    now = time.monotonic_ns()
                    wall = time.time_ns()
                    if not ok:
                        raise RuntimeError('Source ended or disconnected')
                    seq += 1
                    row = {'frame_id': seq, 'receive_ns': now, 'receive_wall_ns': wall,
                           'width': frame.shape[1], 'height': frame.shape[0]}
                    if (seq-1) % (a.skip+1) == 0:
                        with lock:
                            latest[0] = (seq, now, wall, frame)
                    inputs.write(json.dumps(row)+'\n'); inputs.flush()
                    if seq == 1:
                        print('First decoded frame: {} x {}'.format(row['width'], row['height']), flush=True)
        except Exception as e:
            error.append(str(e)); stop.set()
        finally:
            cap.release()
    def resources():
        proc = psutil.Process(); proc.cpu_percent(); psutil.cpu_percent()
        with (out / 'resources.jsonl').open('w') as f:
            while not stop.is_set():
                row = {'receive_ns': time.monotonic_ns(), 'receive_wall_ns': time.time_ns(), 'cpu_pct': psutil.cpu_percent(), 'ram_used_bytes': psutil.virtual_memory().used, 'process_cpu_pct': proc.cpu_percent(), 'process_rss_bytes': proc.memory_info().rss}
                try:
                    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,temperature.gpu', '--format=csv,noheader,nounits'], text=True, timeout=3)
                    row['gpu_samples'] = list(csv.reader(raw.splitlines(), skipinitialspace=True))
                except (OSError, subprocess.SubprocessError):
                    row['gpu_samples'] = None
                f.write(json.dumps(row)+'\n'); f.flush(); stop.wait(1)
    threads = [threading.Thread(target=target, daemon=True) for target in (capture, resources)]
    for thread in threads:
        thread.start()
    status = {'status': 'aborted'}
    try:
        deadline = time.monotonic() + 30
        while latest[0] is None:
            if stop.is_set() or time.monotonic() >= deadline:
                raise RuntimeError('No decoded frames received during initialization')
            time.sleep(.05)
        begin = time.monotonic()
        warm_end = begin + a.warmup
        end = warm_end + a.duration
        next_report = begin
        count = 0
        measurement_announced = False
        last = None
        status['measurement_start_ns'] = int(warm_end*1e9)
        timestamp_file = (out/'timestamp_bits.bin').open('wb') if a.timestamp_record else contextlib.nullcontext(None)
        with (out/'frames.jsonl').open('w') as f, timestamp_file as bits:
            while time.monotonic() < end:
                if stop.is_set():
                    raise RuntimeError('; '.join(error) or 'Capture stopped')
                now = time.monotonic()
                if now >= warm_end and not measurement_announced:
                    print('Measurement started.', flush=True)
                    measurement_announced = True
                if now >= next_report:
                    phase = 'Warmup' if now < warm_end else 'Measurement'
                    elapsed = now - (begin if now < warm_end else warm_end)
                    duration = a.warmup if now < warm_end else a.duration
                    print('{} {:.0f}/{} s | measured outputs {}'.format(
                        phase, max(0, elapsed), duration, count), flush=True)
                    next_report = now + 5
                with lock:
                    item = latest[0]
                if item is not None and time.monotonic_ns() - item[1] > 3_000_000_000:
                    raise RuntimeError('Decoded source stale for more than 3 seconds')
                if item is None or item[0] == last:
                    time.sleep(.001); continue
                seq, received, received_wall, frame = item; last = seq
                torch.cuda.synchronize(a.device)
                start = time.monotonic_ns()
                result = model.predict(frame, **predict_kwargs)[0]
                torch.cuda.synchronize(a.device)
                finish = time.monotonic_ns()
                finish_wall = time.time_ns()
                if count == 0 and start >= status['measurement_start_ns']:
                    status['effective_prediction'] = {k:getattr(model.predictor.args,k,None) for k in ('imgsz','half','conf','iou','rect','max_det','augment')}
                    status['model_dtype'] = str(next(model.model.parameters()).dtype)
                classes = result.boxes.cls.detach().cpu().tolist() if result.boxes is not None else []
                confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
                person = any(result.names[int(c)] == 'person' and conf >= a.person_conf
                             for c, conf in zip(classes, confidences))
                if start >= status['measurement_start_ns'] and finish <= int(end*1e9):
                    count += 1
                    row = {'frame_id':seq,'receive_ns':received,'receive_wall_ns':received_wall,
                           'inference_start_ns':start,'result_ns':finish,'result_wall_ns':finish_wall,
                           'receipt_to_result_ms':(finish-received)/1e6,
                           'predict_wall_ms':(finish-start)/1e6,'speed_ms':result.speed,
                           'person_detected':person,'width':frame.shape[1],'height':frame.shape[0]}
                    if bits is not None:
                        if frame.shape[0] < 90 or frame.shape[1] < 740:
                            raise RuntimeError('Frame too small for validated timestamp geometry')
                        record_start = time.monotonic_ns()
                        roi = cv2.cvtColor(frame[-90:, :740], cv2.COLOR_BGR2GRAY)
                        packed = np.packbits(roi > 128).tobytes()
                        if len(packed) != 8325:
                            raise RuntimeError('Unexpected timestamp record size')
                        bits.write(packed)
                        row['timestamp_index'] = count-1
                        row['timestamp_record_ms'] = (time.monotonic_ns()-record_start)/1e6
                    if a.timestamp_sample_every and (count-1) % a.timestamp_sample_every == 0:
                        name = 'frame_{:08d}.png'.format(seq)
                        crop = frame[frame.shape[0]*3//4:, :]
                        if not cv2.imwrite(str(out / 'timestamp_samples' / name), crop):
                            raise RuntimeError('Could not save timestamp sample')
                        row['timestamp_sample'] = name
                    f.write(json.dumps(row)+'\n'); f.flush()
        if stop.is_set():
            raise RuntimeError('Capture stopped before completion')
        if a.timestamp_record and (out/'timestamp_bits.bin').stat().st_size != count*8325:
            raise RuntimeError('Timestamp record count mismatch')
        if count == 0:
            raise RuntimeError('No completed outputs in measurement window')
        status.update(status='complete', measurement_end_ns=int(end*1e9), measured_outputs=count)
        print('Complete: {} measured outputs | {}'.format(count, out), flush=True)
    except BaseException as exc:
        status['reason'] = str(exc) or type(exc).__name__; raise
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=3)
        (out/'status.json').write_text(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()

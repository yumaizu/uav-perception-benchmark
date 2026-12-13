#!/usr/bin/env python3
"""Offline decoder for the validated fixed VOXL timestamp overlay."""
import argparse
import datetime as dt
import json
import pathlib
import cv2
import numpy as np

PATTERN = "0000-00-00 00:00:00.0000"
HEIGHT, WIDTH = 90, 740
RECORD_BYTES = HEIGHT * WIDTH // 8

def render(text):
    image = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.putText(image, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, 255, 2, cv2.LINE_AA)
    return image > 128

class TimestampDecoder:
    def __init__(self):
        base = render(PATTERN)
        self.digits = []
        for i, char in enumerate(PATTERN):
            if char != '0':
                continue
            masks = np.stack([render(PATTERN[:i] + str(d) + PATTERN[i+1:])
                              for d in range(10)])
            varying = np.any(masks != base, axis=0)
            self.digits.append((i, varying, masks[:, varying]))
        self.box = np.s_[16:86, 18:731]

    def decode_bits(self, binary):
        if binary.shape != (HEIGHT, WIDTH):
            raise ValueError('Invalid timestamp geometry')
        text = list(PATTERN)
        errors, margins = [], []
        for i, varying, templates in self.digits:
            scores = np.mean(templates != binary[varying], axis=1)
            order = np.argsort(scores)
            text[i] = str(order[0])
            errors.append(float(scores[order[0]]))
            margins.append(float(scores[order[1]] - scores[order[0]]))
        text = ''.join(text)
        full_error = float(np.mean(binary[self.box] != render(text)[self.box]))
        if max(errors) > .15 or min(margins) < .05 or full_error > .04:
            raise ValueError('Low confidence: {} (error {:.3f}, margin {:.3f}, box {:.3f})'.format(
                text, max(errors), min(margins), full_error))
        return dt.datetime.strptime(text, '%Y-%m-%d %H:%M:%S.%f'), max(errors), min(margins), full_error

def stats(values):
    if not values:
        return None
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                sd=float(np.std(values, ddof=1)) if len(values)>1 else None,
                p95=float(np.percentile(values,95)), p99=float(np.percentile(values,99)),
                min=float(min(values)), max=float(max(values)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('--utc-offset-minutes', type=int, required=True, help='VOXL overlay timezone, JST=540')
    a = p.parse_args()
    root = pathlib.Path(a.run)
    status = json.loads((root/'status.json').read_text())
    if status['status'] != 'complete':
        p.error('Run incomplete')
    rows = [json.loads(line) for line in (root/'frames.jsonl').read_text().splitlines()]
    if len(rows) != status['measured_outputs']:
        p.error('Frame count mismatch')
    tz = dt.timezone(dt.timedelta(minutes=a.utc_offset_minutes))
    epoch = dt.datetime(1970,1,1,tzinfo=dt.timezone.utc)
    decoder = TimestampDecoder()
    source, upstream, local, recording = [], [], [], []
    failed, nonmonotonic = 0, 0
    previous = None
    with (root/'timestamp_bits.bin').open('rb') as bits, (root/'decoded_timestamps.jsonl').open('w') as output:
        for index,row in enumerate(rows):
            if row.get('timestamp_index') != index:
                raise ValueError('Timestamp index mismatch')
            raw = bits.read(RECORD_BYTES)
            if len(raw) != RECORD_BYTES:
                raise ValueError('Truncated timestamp record')
            record = {'frame_id': row['frame_id'], 'timestamp_index':index}
            recording.append(row['timestamp_record_ms'])
            try:
                t,e,m,b = decoder.decode_bits(np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(HEIGHT,WIDTH).astype(bool))
                delta = t.replace(tzinfo=tz)-epoch
                ns = (delta.days*86400+delta.seconds)*10**9+delta.microseconds*1000
                u = (row['receive_wall_ns']-ns)/1e6
                age = (row['result_wall_ns']-ns)/1e6
                if u < 0 or age < u:
                    raise ValueError('Invalid source/receipt/result ordering')
                if previous is not None and ns <= previous:
                    nonmonotonic += 1
                    raise ValueError('Non-increasing source timestamp')
                previous = ns
                source.append(age); upstream.append(u); local.append((row['result_wall_ns']-row['receive_wall_ns'])/1e6)
                record.update(timestamp=t.isoformat(), source_wall_ns=ns, source_to_receipt_ms=u,
                              source_to_result_ms=age, digit_error=e, digit_margin=m, box_error=b)
            except ValueError as exc:
                failed += 1; record['error'] = str(exc)
            output.write(json.dumps(record)+'\n')
        if bits.read(1):
            raise ValueError('Extra timestamp records')
    report = dict(outputs=len(rows), decoded=len(source), rejected=failed, nonmonotonic=nonmonotonic,
                  source_to_result_ms=stats(source), source_to_receipt_ms=stats(upstream),
                  sampled_local_ms=stats(local), timestamp_record_ms=stats(recording))
    (root/'timestamp_summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 1 if failed else 0

if __name__ == '__main__':
    raise SystemExit(main())

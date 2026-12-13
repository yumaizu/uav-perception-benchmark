#!/usr/bin/env python3
"""Offline decoder for the validated fixed VOXL timestamp overlay."""
import argparse
import datetime as dt
import json
import pathlib
import base64
import zlib
import numpy as np

PATTERN = "0000-00-00 00:00:00.0000"
HEIGHT, WIDTH = 90, 740
RECORD_BYTES = HEIGHT * WIDTH // 8

# Fixed FONT_HERSHEY_SIMPLEX templates generated with OpenCV 4.13.0,
# scale 1.5, thickness 2, LINE_AA, threshold >128, baseline (30,60).
# Packed base canvas followed by ten 90x30 glyphs. Validated against
# the 2026-12-14 720p HEVC pilot (599 frames).
_TEMPLATE_DATA = (
    "eNrtWs1u4zYQHkJA2MMivOZgWK+Qow9G9Cr7CDn6YNgq8gD7QguUe+prsNgHKI86qGa/IWdE2ZtimzTZtoYmWEMi"
    "v284HA7/Rku0yCKLLLLIIossssj/T0wksp6oxfNeyppA5Hp52RcMVRjRUDAzllIeSq1ICtSkntyJqJNSkzzZJPVc"
    "mLIihREdY8ZQZSmlHXOtcsFIJxAHckUHahPAY3nmQsawGQUGDdB0TLk5ZQnFpphri1iUtCg5Jm9SUn0D9AXpRMqY"
    "rDLDWOUpY6iylJJSz7XqUOtNbOHNPbXiWRpc34SH8syFe/Y1KQxuhX8H9m9lCcX1Q64VI2lNW9pRNKHxtgyhlJSR"
    "RSFjIAKDyr6wqLLOlDiNlEDR9o1fo5VdxrM+ExxJQyhkDPtPYFBJO8awSmEpZYsi1IpyqdY2qFhYEVVjbUa1UGUJ"
    "5cwsMp4eLX5XZOmRVsXwnsIt/7KgkDHcjMCIAm0YQzSxlLKhW64Vw7doJtIaje8cG1IsdHjayoiYsC2mCIw72/gd"
    "d6ayhAJc5FqZh1ItbYgjZohJY21GtUyWVcrcrNcYbno1/P57hve0uYUPN3gKcFc2HH5e8VhQ9u4tY/CksANqVoxx"
    "fmIp5ZEs14rhUq1tyAhWhGqszdggWmisLKGcmcXd3cJjcUfNl1DCjX93W/EQfh1jcsRmmD+g02vGOD+xlBLJPnkZ"
    "OHZVrtY2ZAQrQjXWZmwQLf1YWUKZm/Uqw+/U8Ibe3HAOr2I4vdDwlFJURJvS6RnDSQ2nFxoOfakXRMMNvaHhWPHT"
    "oIgOL//I8IsYd9CnAcsNhW9jnBeqEuP0nRh/xeQk1TJZ9naT8wWG/7eWw7+/jr/rBvSuO+d7bvkvP6uYXs8q98q6"
    "ef6sUjtS2izhUWyUhrKZuY8FdlAfOi8sM5z1Xic+2YDT4VOkg/Nm6KQzX3DUs3I6RCFj+CxXYDY08ZAxo7LaXilj"
    "23Ptq4+1Bz3WOi8sGP7ssVaVShty1J0hpoOywmxQLaOy2l4pc7OgHDwHgzvYpmddC8+32vqpYGiC3ZEZM6aZWB8n"
    "ypFy7SKLLLLIIossssgii/w7SfJuyGdjzvfurefLht4LcHObXUv1EnuRe5i9zi7fenHkO57cpVgzX0D46qAH9a6/"
    "No82JS3C3wpsuQ0YSff/Eaj5taebdb5eUslQF/Abvt5fm0PteBaiQxMuQpQzCz/lzEJO9VdXyOODPOZcQPaVK27j"
    "W/IMd1GZ0tCmFLuUrixGLd91cb1F50xK3/jg0h0cxCF/zcpfr1qawo5zOOxDV12fXzEFNmuQN3nd2GLAoo1d/mjU"
    "Qo0brm4ZvZkFHzzQkSYAqPNkfsfjZwAima+e3Cc8lsSog7u2ZYV14O5LasdhYI4p/ZZSekqchpj7lp59/Xhtcz5x"
    "VmZAiAbMw5zK3Ui89TnVOq16vwTEFGeFghk5v+X8h+yVJUQvBHHk8C8nvQZ6mDZkuOVO3SJ+zjn7TwOtsmOjOdmA"
    "P9/Ci3tag7nD+hAeQBlqUpjzt5pq5RXaw5tfOZ3WU4cNsL22jZ73BcxQixmKCRvOls9GNqDH6tZdTpbnONxI6D67"
    "YemetKtxe4GXpj5cXYTyRn8cp7kfTdActXxF0FdOi4+cwE3zxG/JPXd8KtDD51+fVLmW/4vB0fA+mFWRJqWvR9Dp"
    "hg+fp5zOdpiuexpM0A8D+WNL+aBj+HPPz5jKCN3oEHo4prOXzWCjGZLnVdilz9TEy6WCo3GFM9ZOBiyioVTmvYs/"
    "rqt/AsCzMdg="
)
_pixels = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(_TEMPLATE_DATA)), np.uint8)).astype(bool)
_BASE = _pixels[:HEIGHT*WIDTH].reshape(HEIGHT,WIDTH)
_GLYPHS = _pixels[HEIGHT*WIDTH:].reshape(10,HEIGHT,30)
_POSITIONS = (30,60,90,120,189,219,288,318,372,402,447,477,522,552,597,627,657,687)
_DIGIT_INDICES = tuple(i for i,c in enumerate(PATTERN) if c=='0')

def render(text):
    image = _BASE.copy()
    for i,x in zip(_DIGIT_INDICES,_POSITIONS):
        image[:,x:x+30] = _GLYPHS[int(text[i])]
    return image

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
    report = dict(template_version='opencv4.13-fixed-v1', outputs=len(rows), decoded=len(source), rejected=failed, nonmonotonic=nonmonotonic,
                  source_to_result_ms=stats(source), source_to_receipt_ms=stats(upstream),
                  sampled_local_ms=stats(local), timestamp_record_ms=stats(recording))
    (root/'timestamp_summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 1 if failed else 0

if __name__ == '__main__':
    raise SystemExit(main())

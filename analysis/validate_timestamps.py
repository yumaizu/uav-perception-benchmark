#!/usr/bin/env python3
"""Compare metadata at the three VOXL pipe boundaries; does not certify exposure time."""
import argparse
import pathlib
import json
from summarize import read_jsonl, stats
p=argparse.ArgumentParser(description=__doc__); p.add_argument('run'); a=p.parse_args(); root=pathlib.Path(a.run)
raw, inp, out=[read_jsonl(root/(n+'.jsonl')) for n in ['hires_color','hires_timestamped','yolo_tflite']]
report={}
for name, source, target in [('raw_to_input',raw,inp),('input_to_output',inp,out)]:
    ids={r['frame_id']:r for r in source}; pairs=[(ids[r['frame_id']],r) for r in target if r['frame_id'] in ids]
    report[name]={'source_records':len(source),'target_records':len(target),'matched_records':len(pairs),'metadata_shift_ms':stats([(b['timestamp_ns']-a['timestamp_ns'])/1e6 for a,b in pairs]),'receipt_delta_ms':stats([(b['receive_ns']-a['receive_ns'])/1e6 for a,b in pairs]),'source_timestamp_to_target_receipt_ms':stats([(b['receive_ns']-a['timestamp_ns'])/1e6 for a,b in pairs])}
print(json.dumps(report,indent=2))

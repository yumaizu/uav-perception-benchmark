#!/usr/bin/env python3
"""Summarize a completed stationary run; retain distinct measurement boundaries."""
import argparse
import json
import pathlib
import re
import numpy as np


def read_jsonl(path):
    rows=[]
    if not path.exists(): return rows
    for line in path.read_text().splitlines():
        try: rows.append(json.loads(line))
        except ValueError: continue
    return rows


def stats(values):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a): return None
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'sd':float(a.std(ddof=1)) if len(a)>1 else None,'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}


def timing(path,start,end):
    # Read only complete cumulative snapshots; frame counter is unreliable in SDK 0.5.1.
    raw=path.read_bytes(); block=raw[max(0,start):end].decode('utf-8','replace')
    pattern=r'Preprocessing Time\s*-> Total:\s*([\d.]+)ms[^\n]*\nInference Time\s*-> Total:\s*([\d.]+)ms[^\n]*\nPostprocessing Time\s*-> Total:\s*([\d.]+)ms'
    rows=np.asarray(re.findall(pattern,block),dtype=float)
    if len(rows)<2:return {}
    delta=np.diff(rows,axis=0); good=(delta[:,0]>=0)&(delta[:,1]>0)&(delta[:,2]>=0)
    delta=delta[good]
    return {'reconstructed_inference_ms':stats(delta[:,1]),'reconstructed_preprocess_ms':stats(delta[:,0]),'reconstructed_combined_ms':stats(delta[:,0]+delta[:,1]),'rejected_increments':int((~good).sum()),'warning':'Cumulative-counter differences are estimates; postprocessing not independently verified.'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run'); p.add_argument('--validated-input-clock',action='store_true',help='Only after confirming source timestamp semantics and frame ID continuity'); a=p.parse_args()
    root=pathlib.Path(a.run); status=json.loads((root/'status.json').read_text())
    if status['status']!='complete':raise SystemExit('Aborted/incomplete run; not eligible for normal summary')
    lo=status['measurement_start_ns']; hi=status['measurement_end_ns']
    def window(rows):return [r for r in rows if lo<=r.get('result_ns',r.get('receive_ns',-1))<=hi]
    resources=window(read_jsonl(root/'resources.jsonl')); report={}
    if resources and 'totals' in resources[0]:
        report.update(cpu_pct=stats([r['totals']['total_util_pct'] for r in resources]),gpu_pct=stats([r['gpu']['util_pct'] for r in resources]),ram_mib=stats([r['memory']['used_kb']/1024 for r in resources]),max_sensor_temp_c=stats([max([c['temp_c'] for c in r['cpus']]+[r['gpu']['temp_c'],r['memory']['temp_c']]) for r in resources]))
    elif resources:
        report.update(cpu_pct=stats([r['cpu_pct'] for r in resources]),ram_mib=stats([r['ram_used_bytes']/2**20 for r in resources]))
        gpu={}
        for r in resources:
            for g in r.get('gpu_samples') or []:
                try: gpu.setdefault(g[0],[]).append([float(g[1]),float(g[2]),float(g[3])])
                except (ValueError,IndexError): pass
        report['gpu_by_index']={k:{'util_pct':stats([v[0] for v in vs]),'vram_mib':stats([v[1] for v in vs]),'temp_c':stats([v[2] for v in vs])} for k,vs in gpu.items()}
    frames=window(read_jsonl(root/'frames.jsonl'))
    if frames:
        report.update(fps=len(frames)/((hi-lo)/1e9),receipt_to_result_ms=stats([r['receipt_to_result_ms'] for r in frames]),predict_wall_ms=stats([r['predict_wall_ms'] for r in frames]),inference_ms=stats([r['speed_ms']['inference'] for r in frames]),output_interval_ms=stats(np.diff([r['result_ns'] for r in frames])/1e6))
    output=window(read_jsonl(root/'yolo_tflite.jsonl'))
    if output:
        report.update(fps=len(output)/((hi-lo)/1e9),output_receipt_interval_ms=stats(np.diff([r['receive_ns'] for r in output])/1e6))
        inputs={r['frame_id']:r for r in read_jsonl(root/'hires_timestamped.jsonl')}
        pairs=[(inputs[r['frame_id']],r) for r in output if r['frame_id'] in inputs]
        report['matched_frames']=len(pairs)
        report['input_to_output_receipt_ms']=stats([(v['receive_ns']-u['receive_ns'])/1e6 for u,v in pairs])
        report['output_minus_input_metadata_ms']=stats([(v['timestamp_ns']-u['timestamp_ns'])/1e6 for u,v in pairs])
        if a.validated_input_clock:
            ages=[(v['receive_ns']-u['timestamp_ns'])/1e6 for u,v in pairs]
            if ages and min(ages)>=0:report['input_timestamp_to_output_receipt_ms']=stats(ages)
            else:report['input_timestamp_warning']='negative or missing frame ages; excluded'
    if (root/'timing.log').exists():report.update(timing(root/'timing.log',status['timing_start_bytes'],status['timing_end_bytes']))
    print(json.dumps(report,indent=2)); (root/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()

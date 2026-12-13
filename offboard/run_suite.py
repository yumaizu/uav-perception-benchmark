#!/usr/bin/env python3
"""Sequential supervised C2/C3 runs. Drone guard must be started separately."""
import argparse
import json
import pathlib
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--c2-model',required=True)
    p.add_argument('--c3-model',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--runs',type=int,default=3)
    p.add_argument('--duration',type=int,default=300)
    p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--confirm-safe-bench',action='store_true')
    a=p.parse_args()
    if not a.confirm_safe_bench or a.runs<1 or a.duration<1 or a.warmup<0:
        p.error('Confirm supervised disarmed bench and valid durations')
    if not all(pathlib.Path(x).is_file() for x in (a.c2_model,a.c3_model)):
        p.error('Both local model files must exist')
    root=pathlib.Path(a.out);root.mkdir(parents=True,exist_ok=False)
    runner=pathlib.Path(__file__).with_name('benchmark.py')
    status={'status':'aborted','completed':[]}
    try:
        # Alternate models by repetition to reduce systematic time/order effects.
        for i in range(1,a.runs+1):
            for name,model in [('C2',a.c2_model),('C3',a.c3_model)]:
                out=root/name/('run_%02d'%i)
                print('Starting {} repetition {}: keep VOXL guard visible'.format(name,i),flush=True)
                cmd=[sys.executable,str(runner),'--source',a.source,'--model',model,'--out',str(out),
                     '--duration',str(a.duration),'--warmup',str(a.warmup),'--device',str(a.device),
                     '--timestamp-record','--confirm-safe-bench']
                subprocess.run(cmd,check=True)
                status['completed'].append(str(out.relative_to(root)))
                (root/'suite_status.json').write_text(json.dumps(status,indent=2))
        status['status']='complete'
    except BaseException as exc:
        status['reason']=str(exc) or type(exc).__name__
        raise
    finally:
        (root/'suite_status.json').write_text(json.dumps(status,indent=2))

if __name__=='__main__':
    main()

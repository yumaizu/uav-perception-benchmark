#!/usr/bin/env python3
"""Reanalyse the paired trial export; raw flight data are not distributed."""
import argparse
import pathlib
import pandas as pd
import statsmodels.api as sm
import numpy as np
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('csv'); p.add_argument('--out', required=True)
a = p.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=False)
df = pd.read_csv(a.csv)
df = df[df.configuration.str.lower().str.startswith('offboard') | df.configuration.astype(str).str.match(r'^\d+ms$')].copy()
df['T'] = df.workbook_total_latency_ms / 1000
df['d'] = df.signed_displacement_cm / 100
df = df.dropna(subset=['T','d'])
if len(df) < 3: raise SystemExit('Insufficient paired offboard data; inspect configuration labels')
fit = sm.OLS(df.d, sm.add_constant(df['T'])).fit()
robust = fit.get_robustcov_results(cov_type='HC3')
summary = {'n':len(df),'intercept_m':fit.params['const'],'slope_m_s':fit.params['T'],'r2':fit.rsquared,'rmse_cm':np.sqrt(np.mean(fit.resid**2))*100,'mae_cm':np.mean(np.abs(fit.resid))*100,'slope_hc3_ci':robust.conf_int()[1].tolist()}
df['delay_s'] = pd.to_numeric(df.configuration.astype(str).str.extract(r'(\d+)\s*ms', expand=False), errors='coerce') / 1000
cal = df.dropna(subset=['delay_s'])
if len(cal)>2 and cal.delay_s.nunique()>1:
    delayfit=sm.OLS(cal['T'],sm.add_constant(cal.delay_s)).fit()
    summary['delay_calibration']={'n':len(cal),'intercept_s':delayfit.params['const'],'coefficient':delayfit.params['delay_s'],'r2':delayfit.rsquared}
    subset=cal[cal.delay_s!=.5]
    sf=sm.OLS(subset.d,sm.add_constant(subset['T'])).fit()
    summary['excluding_500ms']={'n':len(subset),'slope_m_s':sf.params['T'],'r2':sf.rsquared}
import json
(out/'regression.json').write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
fig, ax = plt.subplots(figsize=(4,3))
ax.scatter(df['T'], df.d*100, s=10); x=np.linspace(df['T'].min(),df['T'].max(),100); ax.plot(x,(fit.params['const']+fit.params['T']*x)*100)
ax.set(xlabel='Frame-to-command latency (s)',ylabel='Signed stopping displacement (cm)'); fig.tight_layout(); fig.savefig(out/'regression.pdf'); fig.savefig(out/'regression.png',dpi=600)

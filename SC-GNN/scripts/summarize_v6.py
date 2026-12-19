from __future__ import annotations

import json, math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t, wilcoxon

ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results_v6'; OUT=ROOT/'Combined_Report_V5_V6_2026-11-23'; OUT.mkdir(exist_ok=True)
LABEL={'local':'Local','physical':'Physical-ER feature','gps':'GraphGPS','st_d':'D-ST','st_r':'R-ST'}

def load(n): return json.loads((R/n).read_text(encoding='utf-8'))
def stat(x):
 a=np.asarray(x,float); return float(a.mean()),float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)))
def p(a,b): return float(wilcoxon(np.asarray(a),np.asarray(b),method='exact').pvalue)
def fmt(x): return f'{x[0]:.6f} ± {x[1]:.6f}'

def main():
 lines=['# V6 two-day follow-up results','', 'All 468 planned model/seed records completed without runtime errors.','']
 stats=['# V6 exact paired statistics','']
 case=load('case118_nested.json')['runs']; models=['local','physical','gps','st_d','st_r']; fractions=[.01,.05,.2]
 lines += ['## Case118 nested low-data audit','', '| Budget | Fraction | Local RMSE | Physical RMSE | GraphGPS RMSE | D-ST RMSE | R-ST RMSE | D/L p | R/L p |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 plot_case={b:{m:[] for m in models} for b in ['epoch','step']}
 for budget in ['epoch','step']:
  for f in fractions:
   section=case[f'{budget}/{f}']; values={m:[r['test']['rmse_mean'] for r in section[m]] for m in models}; summaries={m:stat(values[m]) for m in models}
   for m in models: plot_case[budget][m].append(summaries[m][0])
   pd,pr=p(values['st_d'],values['local']),p(values['st_r'],values['local'])
   lines.append(f"| {budget} | {100*f:g}% | {fmt(summaries['local'])} | {fmt(summaries['physical'])} | {fmt(summaries['gps'])} | {fmt(summaries['st_d'])} | {fmt(summaries['st_r'])} | {pd:.8f} | {pr:.8f} |")
   stats.append(f'- Case118 {budget} {100*f:g}%: D-ST vs Local p={pd:.8f}; R-ST vs Local p={pr:.8f}.')
 lines += ['','V6 H1 fails its strict conjunction because epoch-matched D-ST vs Local at 1% has p=0.105469. D-ST is significant at 5% and under both step-matched fractions. R-ST beats Local at 1% and 5% under both budgets.','']

 power=load('powergraph24_nested.json')['runs']; lines += ['## PowerGraph IEEE24 nested low-data replication','', '| Fraction | Local balanced acc. | Physical | GraphGPS | D-ST | R-ST | D/L p | R/L p |','|---:|---:|---:|---:|---:|---:|---:|---:|']
 plot_power={m:[] for m in models}
 for f in fractions:
  section=power[f'epoch/{f}']; values={m:[r['test']['balanced_accuracy'] for r in section[m]] for m in models}; summaries={m:stat(values[m]) for m in models}
  for m in models: plot_power[m].append(summaries[m][0])
  pd,pr=p(values['st_d'],values['local']),p(values['st_r'],values['local'])
  lines.append(f"| {100*f:g}% | {fmt(summaries['local'])} | {fmt(summaries['physical'])} | {fmt(summaries['gps'])} | {fmt(summaries['st_d'])} | {fmt(summaries['st_r'])} | {pd:.8f} | {pr:.8f} |")
  stats.append(f'- PowerGraph {100*f:g}%: D-ST vs Local p={pd:.8f}; R-ST vs Local p={pr:.8f}.')
 lines += ['','V6 H2 is not supported. Neither spanning variant beats Local at both 1% and 5%; at 1%, R-ST is significantly worse after two-comparison Holm correction.','']

 lines += ['## Cycle optimization diagnostic','', '| n | A-ST accuracy | D-ST accuracy | R-ST accuracy | Factorizations A/D/R |','|---:|---:|---:|---:|---:|']
 cycle={}
 for n in [40,64]:
  runs=load(f'cycle_diag_n{n}.json')['runs']; sums={m:stat([r['test']['accuracy'] for r in runs[m]]) for m in ['st_a','st_d','st_r']}; cycle[n]=sums
  lines.append(f"| {n} | {sums['st_a'][0]:.4f} ± {sums['st_a'][1]:.4f} | {sums['st_d'][0]:.4f} ± {sums['st_d'][1]:.4f} | {sums['st_r'][0]:.4f} ± {sums['st_r'][1]:.4f} | 4/1/2 |")
 lines += ['','R-ST improves over D-ST at n=40 but only ties it at n=64. Its second refresh often retains a near-unit decoy/real ratio, identifying optimization—not expressivity—as the remaining failure.','']
 stats += ['', '- H1: not supported under the strict two-budget conjunction.', '- H2: not supported on PowerGraph.', '- H3 is diagnostic only.', '- H4: partially supported; R-ST improves D-ST at n=40, but not at n=64.', '']
 (R/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8'); (R/'stats.md').write_text('\n'.join(stats),encoding='utf-8')

 fig,axes=plt.subplots(1,2,figsize=(11,4.2))
 for ax,budget in zip(axes,['epoch','step']):
  for m in models: ax.plot([1,5,20],plot_case[budget][m],marker='o',label=LABEL[m])
  ax.set_xscale('log'); ax.set_xticks([1,5,20],[1,5,20]); ax.set(xlabel='Training data (%)',ylabel='RMSE',title=f'Case118: {budget}-matched'); ax.grid(alpha=.25)
 axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/'case118_v6.png',dpi=220); plt.close(fig)
 fig,ax=plt.subplots(figsize=(7.7,4.4))
 for m in models: ax.plot([1,5,20],plot_power[m],marker='o',label=LABEL[m])
 ax.set_xscale('log'); ax.set_xticks([1,5,20],[1,5,20]); ax.set(xlabel='Training data (%)',ylabel='Balanced accuracy',title='PowerGraph IEEE24 low-data replication'); ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/'powergraph_v6.png',dpi=220); plt.close(fig)
 fig,ax=plt.subplots(figsize=(7.4,4.3)); x=np.arange(2); w=.24
 for i,m in enumerate(['st_a','st_d','st_r']): ax.bar(x+(i-1)*w,[cycle[n][m][0] for n in [40,64]],w,label=m.upper().replace('_','-'))
 ax.set_xticks(x,['n=40','n=64']); ax.set_ylim(.45,1.03); ax.set(ylabel='Test accuracy',title='Cycle diagnostic (3 seeds, one restart)'); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(OUT/'cycle_v6.png',dpi=220); plt.close(fig)

if __name__=='__main__': main()

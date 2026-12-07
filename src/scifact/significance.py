import json,csv
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

def analyze(path):
 path=Path(path); data=json.loads((path/'query_logs.json').read_text()); q=data['queries']; y=np.array([r['ndcg'] for r in q]); n=len(q); idx=np.arange(n); scores={}
 for name,a in data['actions'].items():
  a=np.asarray(a,dtype=int); scores[name]=y[idx,a] if a.ndim==1 else y[idx[None,:],a].mean(axis=0)
 rng=np.random.default_rng(42); boot=rng.integers(0,n,(10000,n)); rows=[]
 for name in scores:
  if not name.startswith(('adaptive_','uncertainty_')): continue
  refs=['always_rrf','always_rerank']; matched='random_matched_'+name.split('_')[-1]
  if name.startswith('uncertainty_'): refs.append(matched)
  for ref in refs:
   d=scores[name]-scores[ref]; lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975]); nz=np.abs(d)>1e-12
   p=float(wilcoxon(d[nz]).pvalue) if nz.any() else 1.
   rows.append(dict(method=name,baseline=ref,n=n,delta=float(d.mean()),ci_low=float(lo),ci_high=float(hi),p=p,wins=int((d>1e-12).sum()),ties=int((~nz).sum()),losses=int((d< -1e-12).sum())))
 for r in rows:r['p_bonferroni']=min(1.,r['p']*len(rows))
 for filename,records in [('significance.csv',rows),('per_query.csv',[{'query_id':r['id'],**{k:float(v[i]) for k,v in scores.items()}} for i,r in enumerate(q)])]:
  with (path/filename).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print('Saved query logs and statistical comparisons. Random-control comparisons use per-query mean across 100 allocations; intervals condition on these draws.')

"""Train on SciFact train queries, tune on validation, evaluate once on test."""
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from benchmark import tokens, util, GenericDataLoader, SentenceTransformer, CrossEncoder, BM25Okapi
from evaluate import metrics,evaluate

def main():
 p=argparse.ArgumentParser(); p.add_argument('--train-limit',type=int,default=120); p.add_argument('--test-limit',type=int,default=60); p.add_argument('--output',default='uncertainty_results'); a=p.parse_args()
 root=util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip','datasets')
 corpus,tr,tqr=GenericDataLoader(root).load(split='train'); _,te,eqr=GenericDataLoader(root).load(split='test')
 ids=list(corpus); docs=[corpus[d]['title']+' '+corpus[d]['text'] for d in ids]; bm=BM25Okapi([tokens(d) for d in docs]); encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); ce=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); emb=encoder.encode(docs,normalize_embeddings=True,show_progress_bar=True)
 rng=np.random.default_rng(42)
 def collect(qs,qr,limit):
  rows=[]
  for q in rng.permutation(sorted(qr))[:limit or None]:
   q=str(q); text=qs[q]; start=time.perf_counter(); bs=bm.get_scores(tokens(text)); ds=emb@encoder.encode(text,normalize_embeddings=True); b=np.argsort(-bs)[:100]; d=np.argsort(-ds)[:100]; scores={}
   for ranking in (b,d):
    for i,j in enumerate(ranking): scores[j]=scores.get(j,0)+1/(61+i)
   h=sorted(scores,key=scores.get,reverse=True); x=[len(tokens(text)),len(set(tokens(text))),float(bs[b[0]]),float(bs[b[0]]-bs[b[9]]),float(ds[d[0]]),float(ds[d[0]]-ds[d[9]]),len(set(b[:10])&set(d[:10]))/10]; base=time.perf_counter()-start
   runs=[[ids[j] for j in h]]; costs=[base]; start=time.perf_counter(); cand=h[:30]; s=np.asarray(ce.predict([(text,docs[j]) for j in cand],show_progress_bar=False)).reshape(-1); order=np.argsort(-s); runs.append([ids[cand[j]] for j in order]); costs.append(base+time.perf_counter()-start)
   y=[metrics(r,qr[q])['ndcg'] for r in runs]; rows.append((q,x,y,runs,costs))
   if len(rows)%20==0: print('Processed',len(rows),flush=True)
  return rows
 train=collect(tr,tqr,a.train_limit); fit,val=train_test_split(train,test_size=.25,random_state=42); model=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=2); model.fit([r[1] for r in fit],[r[2][1]-r[2][0] for r in fit]); test=collect(te,eqr,a.test_limit)
 def predictions(rows):
  x=np.asarray([r[1] for r in rows]); trees=np.asarray([t.predict(x) for t in model.estimators_]); return trees.mean(axis=0),trees.std(axis=0)
 def policy(rows,threshold,beta=0.):
  mu,sd=predictions(rows); return (mu+beta*sd>threshold).astype(int).tolist()
 # Tune on validation only: maximize NDCG minus penalty per reranked query.
 out={}; recorded={}; qr={r[0]:eqr[r[0]] for r in test}
 def report(actions):
  run={r[0]:r[3][j] for r,j in zip(test,actions)}; return {**evaluate(run,qr),'rerank_fraction':float(np.mean(actions)),'mean_component_seconds':float(np.mean([r[4][j] for r,j in zip(test,actions)]))}
 recorded['always_rrf']=[0]*len(test); recorded['always_rerank']=[1]*len(test)
 out['always_rrf']=report([0]*len(test)); out['always_rerank']=report([1]*len(test))
 for penalty in [0.01,0.05,0.1]:
  def utility(t):
   actions=policy(val,t); return np.mean([r[2][j]-penalty*j for r,j in zip(val,actions)])
  threshold=max([-1.,0.,.01,.025,.05,.1,.2,1.],key=utility); out[f'adaptive_{penalty}']={**report(policy(test,threshold)),'validation_threshold':threshold}
  recorded[f'adaptive_{penalty}']=policy(test,threshold)
 # Tune uncertainty coefficient and threshold exclusively on validation.
 rng_control=np.random.default_rng(43)
 for penalty in [0.01,0.05,0.1]:
  mu,sd=predictions(val)
  def score(pair):
   beta,t=pair; actions=(mu+beta*sd>t).astype(int)
   return np.mean([r[2][j]-penalty*j for r,j in zip(val,actions)])
  beta,t=max([(b,t) for b in [-1.,0.,.5,1.,2.] for t in [-1.,0.,.01,.025,.05,.1,.2,1.]],key=score)
  actions=policy(test,t,beta); out[f'uncertainty_{penalty}']={**report(actions),'beta':beta,'threshold':t}
  # Random allocation at identical reranking count, averaged over 100 draws.
  recorded[f'uncertainty_{penalty}']=actions
  controls=[]; random_actions=[]
  for _ in range(100):
   act=np.zeros(len(test),dtype=int); act[rng_control.permutation(len(test))[:sum(actions)]]=1
   controls.append(report(act)); random_actions.append(act.tolist())
  recorded[f'random_matched_{penalty}']=random_actions
  out[f'random_matched_{penalty}']={k:float(np.mean([r[k] for r in controls])) for k in controls[0]}
 out['protocol']={'fit_queries':len(fit),'validation_queries':len(val),'test_queries':len(test),'seed':42,'cost_note':'component timings exclude router inference; rerank fraction is compute proxy; all methods executed offline'}
 path=Path(a.output); path.mkdir(exist_ok=True); (path/'metrics.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
 (path/'query_logs.json').write_text(json.dumps({'queries':[{'id':r[0],'ndcg':r[2],'rankings':r[3],'seconds':r[4]} for r in test],'actions':recorded,'qrels':qr},indent=2))
 from significance import analyze
 analyze(path)
if __name__=='__main__': main()

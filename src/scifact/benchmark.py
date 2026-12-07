"""Independent text retrieval baseline on BEIR SciFact. No API key needed."""
import argparse,json,time
from pathlib import Path
import numpy as np
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import re
from evaluate import evaluate

def tokens(s): return re.findall(r'\w+',s.lower())
def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=0); p.add_argument('--output',default='results'); a=p.parse_args()
    root=util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip','datasets')
    corpus,queries,qrels=GenericDataLoader(root).load(split='test')
    ids=list(corpus); docs=[corpus[d]['title']+' '+corpus[d]['text'] for d in ids]; qs=list(queries)[:a.limit or None]; qrels={q:qrels[q] for q in qs}
    bm=BM25Okapi([tokens(d) for d in docs]); model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); ce=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    emb=model.encode(docs,normalize_embeddings=True,show_progress_bar=True); qe=model.encode([queries[q] for q in qs],normalize_embeddings=True)
    runs={m:{} for m in ['bm25','dense','dense_rerank','rrf','rrf_rerank']}; timing={m:[] for m in runs}
    for i,q in enumerate(qs):
        t=time.perf_counter(); b=np.argsort(-bm.get_scores(tokens(queries[q])))[:100]; bt=time.perf_counter()-t
        t=time.perf_counter(); d=np.argsort(-(emb@qe[i]))[:100]; dt=time.perf_counter()-t
        runs['bm25'][q]=[ids[j] for j in b]; runs['dense'][q]=[ids[j] for j in d]; timing['bm25'].append(bt); timing['dense'].append(dt)
        t=time.perf_counter(); scores={}
        for ranklist in [b,d]:
            for r,j in enumerate(ranklist): scores[j]=scores.get(j,0)+1/(60+r+1)
        h=sorted(scores,key=scores.get,reverse=True)[:100]; ht=time.perf_counter()-t
        runs['rrf'][q]=[ids[j] for j in h]; timing['rrf'].append(bt+dt+ht)
        for name,candidates,base in [('dense_rerank',d,dt),('rrf_rerank',h,bt+dt+ht)]:
            t=time.perf_counter(); candidates=list(candidates[:30]); s=ce.predict([(queries[q],docs[j]) for j in candidates],show_progress_bar=False); order=np.argsort(-np.asarray(s).reshape(-1)); runs[name][q]=[ids[candidates[j]] for j in order]; timing[name].append(base+time.perf_counter()-t)
    out=Path(a.output); out.mkdir(exist_ok=True); report={m:{**evaluate(run,qrels),'mean_online_seconds_excluding_query_encoding':float(np.mean(timing[m]))} for m,run in runs.items()}; print(json.dumps(report,indent=2))
    for name,obj in [('metrics',report),('runs',runs),('qrels',qrels)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=2))
if __name__=='__main__': main()

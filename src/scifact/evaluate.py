"""Evaluate ranked document IDs against independent graded qrels (JSON)."""
import json, math, argparse
import numpy as np

def metrics(ranking, qrels, k=10):
    ranking=list(dict.fromkeys(map(str,ranking)))[:k]
    relevant={str(d):float(g) for d,g in qrels.items() if float(g)>0}
    grades=[relevant.get(d,0) for d in ranking]
    def dcg(gs): return sum((2**g-1)/math.log2(i+2) for i,g in enumerate(gs))
    ideal=dcg(sorted(relevant.values(),reverse=True)[:k])
    return {'ndcg':dcg(grades)/ideal if ideal else 0., 'recall':sum(g>0 for g in grades)/len(relevant) if relevant else 0., 'mrr':next((1/(i+1) for i,g in enumerate(grades) if g>0),0.)}

def evaluate(run,qrels,k=10):
    if not qrels: raise ValueError('Empty qrels')
    rows=[metrics(run.get(q,[]),r,k) for q,r in qrels.items()]
    return {m:float(np.mean([r[m] for r in rows])) for m in rows[0]}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('qrels'); p.add_argument('--k',type=int,default=10); a=p.parse_args()
    with open(a.run) as f: run=json.load(f)
    with open(a.qrels) as f: qrels=json.load(f)
    print(json.dumps(evaluate(run,qrels,a.k),indent=2))

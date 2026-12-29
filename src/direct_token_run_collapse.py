import json,itertools
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];K=8;N=2000
def collapse(q):return tuple(k for k,g in itertools.groupby(q))
def options(q):
    h=(len(q)+1)//2
    return sorted({a+b for a in set(itertools.permutations(q[:h])) for b in set(itertools.permutations(q[h:])) if all(x!=y for x,y in zip(a+b,(a+b)[1:]))})
def ct(q,n):
    out=np.zeros(K**n,dtype=int)
    for sub in zip(*(q[i:] for i in range(n))):
        idx=0
        for x in sub:idx=K*idx+x
        out[idx]+=1
    return out
def decode(i,n):
    q=[]
    for _ in range(n):q.append(i%K);i//=K
    return ''.join('ABCDEFGH'[k] for k in q[::-1])
def eval_mode(rows,mode):
    q=[collapse(r[mode]) for r in rows];opts=[options(a) for a in q]
    assert all(len(s)>0 for s in opts)
    rng=np.random.default_rng(231223)
    sel=[rng.integers(0,len(s),N) for s in opts]
    result={'calls':len(rows),'total_runs':sum(map(len,q)),'calls_with_multiple_admissible_orders':sum(len(s)>1 for s in opts),'sequence_examples':[{'group':r['nominal_group'],'source':r['source_name'],'sequence':''.join('ABCDEFGH'[k] for k in a),'admissible_orders':len(s)} for r,a,s in zip(rows,q,opts)]}
    for n in (2,3):
        observed=sum((ct(a,n) for a in q),np.zeros(K**n,dtype=int))
        nul=np.zeros((N,K**n),dtype=int)
        for s,idx in zip(opts,sel):
            z=np.array([ct(a,n) for a in s]);nul+=z[idx]
        allv=np.vstack([observed,nul]);mu=allv.mean(0);std=allv.std(0)
        z=np.divide(allv-mu,std,out=np.zeros_like(allv,dtype=float),where=std>0)
        score=(z*z).sum(1);m=np.max(np.abs(z[1:]),axis=1)
        p=(1+(m[:,None]>=np.abs(z[0])).sum(0))/(N+1)
        grp=[set() for _ in range(K**n)]
        for r,a in zip(rows,q):
            for i in np.flatnonzero(ct(a,n)):grp[i].add(r['nominal_group'])
        result[f'orders_{n}']={'total':int(observed.sum()),'global_p':float((1+np.sum(score[1:]>=score[0]))/(N+1)),'global_statistic':float(score[0]),'observed':[{'pattern':decode(i,n),'count':int(observed[i]),'groups':len(grp[i]),'null_mean':float(nul[:,i].mean()),'p_max':float(p[i])} for i in range(K**n) if observed[i]>0 or nul[:,i].mean()>0]}
    return result
if __name__=='__main__':
    rows=[r for r in json.load(open(ROOT/'results/direct-token-results.json'))['rows'] if r['split']=='held']
    print(json.dumps({m:eval_mode(rows,m) for m in ['tokens','smooth_tokens']},indent=2))

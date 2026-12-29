import json
from pathlib import Path
import numpy as np
from direct_token_run_collapse import collapse,options,ct,decode
ROOT=Path(__file__).resolve().parents[1]
K=8;N=2000
def psummary(A):
    # A shape (N+1, K*K), first row observed. Group equal rates.
    mu=A.mean(0);sd=A.std(0)
    Z=np.divide(A-mu,sd,out=np.zeros_like(A),where=sd>0)
    global_stat=(Z**2).sum(1);mx=np.max(np.abs(Z[1:]),axis=1)
    i=K*7+1
    return {'observed_HB_rate':float(A[0,i]),'null_HB_mean_rate':float(A[1:,i].mean()),
        'HB_difference_vs_null':float(A[0,i]-A[1:,i].mean()),
        'HB_p_two_sided':float((1+np.sum(np.abs(Z[1:,i])>=abs(Z[0,i])-1e-12))/(N+1)),
        'global_p':float((1+np.sum(global_stat[1:]>=global_stat[0]-1e-12))/(N+1)),
        'max_corrected_significant_pairs':[{'pair':decode(j,2),'observed':float(A[0,j]),'expected':float(A[1:,j].mean()),'p':float((1+np.sum(mx>=abs(Z[0,j])-1e-12))/(N+1))} for j in range(K*K) if (1+np.sum(mx>=abs(Z[0,j])-1e-12))/(N+1)<.05]}
def collect(rows,mode,groups):
    rng=np.random.default_rng(231223);out={}
    for r in rows:
        g=r['nominal_group'];ctx=r['source_name'][0]
        if g not in groups or ctx not in 'BF':continue
        q=collapse(r[mode]);opts=options(q);assert opts
        z=np.array([ct(a,2) for a in opts]);idx=rng.integers(0,len(opts),N)
        v=np.vstack([ct(q,2),z[idx]])
        if (g,ctx) not in out:out[g,ctx]={'v':np.zeros_like(v),'calls':0,'variable':0}
        out[g,ctx]['v']+=v;out[g,ctx]['calls']+=1;out[g,ctx]['variable']+=int(len(opts)>1)
    return out
def eligible(rows,mode):
    return {g for g in {r['nominal_group'] for r in rows} if all(sum(max(0,len(collapse(r[mode]))-1) for r in rows if r['nominal_group']==g and r['source_name'][0]==c)>0 for c in 'BF')}
def main():
    rows=json.load(open(ROOT/'results/direct-token-cross-results.json'))['rows']
    modes=['tokens','smooth_tokens'];groups=sorted(set.intersection(*(eligible(rows,m) for m in modes)));assert groups
    result={'matched_groups':groups,'excluded_groups':sorted({r['nominal_group'] for r in rows}-set(groups))}
    for m in modes:
        out=collect(rows,m,groups);rates={};info={}
        for c in 'BF':
            sums=[];details=[]
            for g in groups:
                v=out[g,c]['v'];n=int(v[0].sum());assert n and np.all(v.sum(1)==n)
                sums.append(v/n)
                details.append({'cat':g,'calls':out[g,c]['calls'],'variable_calls':out[g,c]['variable'],'HB':int(v[0,K*7+1]),'opportunities':n,'null_HB':float(v[1:,K*7+1].mean())})
            rates[c]=np.mean(sums,axis=0)
            info[c]={'actual_HB_count':sum(d['HB'] for d in details),'opportunities':sum(d['opportunities'] for d in details),'null_HB_mean_count':sum(d['null_HB'] for d in details),'per_cat':details,'inference':psummary(rates[c])}
        result[m]={'contexts':info,'interaction_F_minus_B':psummary(rates['F']-rates['B'])}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()

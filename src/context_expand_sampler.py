"""Exact-uniform conditional sampler without factorial enumeration."""
from functools import lru_cache
from random import Random
import numpy as np
from direct_token_run_collapse import collapse,ct
K=8;N=2000
def sampler(q):
    h=(len(q)+1)//2
    a=tuple(q[:h].count(k) for k in range(K));b=tuple(q[h:].count(k) for k in range(K))
    @lru_cache(None)
    def count(a,b,prev):
        if not any(a) and not any(b):return 1
        first=any(a);v=a if first else b;total=0
        for k,n in enumerate(v):
            if n==0 or k==prev:continue
            w=v[:k]+(n-1,)+v[k+1:]
            total+=count(w,b,k) if first else count(a,w,k)
        return total
    number=count(a,b,-1);assert number>0
    def sample(rng):
        aa,bb,prev=a,b,-1;out=[]
        while any(aa) or any(bb):
            first=any(aa);v=aa if first else bb;choices=[]
            for k,n in enumerate(v):
                if not n or k==prev:continue
                w=v[:k]+(n-1,)+v[k+1:]
                nxt=(w,bb,k) if first else (aa,w,k)
                z=count(*nxt)
                if z:choices.append((z,nxt,k))
            r=rng.randrange(sum(z for z,nxt,k in choices))
            for z,nxt,k in choices:
                if r<z:aa,bb,prev=nxt;out.append(k);break
                r-=z
        return tuple(out)
    return number,sample
def collect(rows,mode,groups):
    rng=Random(231223);out={}
    for r in rows:
        g=r['nominal_group'];ctx=r['source_name'][0]
        if g not in groups or ctx not in 'BF':continue
        q=collapse(r[mode]);number,sample=sampler(q)
        real=ct(q,2)
        if number==1:v=np.repeat(real[None,:],N+1,axis=0)
        else:v=np.vstack([real]+[ct(sample(rng),2) for _ in range(N)])
        if (g,ctx) not in out:out[g,ctx]={'v':np.zeros_like(v),'calls':0,'variable':0}
        out[g,ctx]['v']+=v;out[g,ctx]['calls']+=1;out[g,ctx]['variable']+=int(number>1)
    return out

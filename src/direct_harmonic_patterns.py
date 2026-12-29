"""Direct harmonic dominance gestures, conditioned on measured stable pitch."""
import json,hashlib,math,warnings,collections
from random import Random
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks,resample_poly
from scipy.ndimage import gaussian_filter1d
from direct_token_sequence import ROOT,feats
from context_expand_sampler import sampler
K=4;N=2000;SR=8000
def measure(w):
    w=w-w.mean()
    if np.dot(w,w)<1e-14:return None
    lags=np.arange(7,47)
    ac=np.array([np.dot(w[:-l],w[l:])/max(np.sqrt(np.dot(w[:-l],w[:-l])*np.dot(w[l:],w[l:])),1e-20) for l in lags])
    peaks=find_peaks(ac)[0]
    good=[k for k in peaks if ac[k]>=.65 and ac[k]>=.90*max(ac[peaks])]
    if not good:return None
    k=min(good);a,b,c=ac[k-1:k+2];delta=.5*(a-c)/(a-2*b+c) if a-2*b+c else 0
    f0=SR/(lags[k]+delta)
    if not 180<=f0<=875:return None
    f=np.fft.rfftfreq(4096,1/SR);a=20*np.log10(np.maximum(abs(np.fft.rfft(w*np.hanning(len(w)),4096)),1e-12))
    mag=[];support=[]
    for h in f0*np.arange(1,K+1):
        q=abs(f-h)<=max(20,.12*f0);edge=abs(f-(h+.45*f0))<=max(10,.08*f0)
        if not np.any(q) or not np.any(edge):return None
        peak=float(a[q].max());mag.append(peak);support.append(peak-float(np.median(a[edge]))>=6)
    mag=np.array(mag);support=np.array(support)
    if not (support[::2].any() and support[1::2].any() and support[mag.argmax()]):return None
    return f0,mag-mag.mean()
def states(x1,x2):
    a=x1.argmax(1);b=x2.argmax(1)
    # Dominance margin in both independent analysis windows; sort along harmonics.
    p=np.sort(x1,axis=1);q=np.sort(x2,axis=1)
    return np.where((a==b)&(p[:,-1]-p[:,-2]>=3)&(q[:,-1]-q[:,-2]>=3),a,-1)
def blocks(ok):
    return np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2)
def chain_runs(pitch,x1,x2,ok,smooth=False):
    all_chains=[];runs=[];labels=np.full(len(ok),-2)
    for a,b in blocks(ok):
        f0=pitch[a:b];m=x1[a:b];n=x2[a:b]
        if smooth:
            m=gaussian_filter1d(m,6,axis=0,mode='reflect');n=gaussian_filter1d(n,6,axis=0,mode='reflect')
        q=states(m,n);labels[a:b]=q
        z=[];i=0
        while i<len(q):
            j=i+1
            while j<len(q) and q[j]==q[i]:j+=1
            if q[i]>=0 and j-i>=4:z.append([i,j,int(q[i])])
            i=j
        merged=[]
        for r in z:
            if merged and r[2]==merged[-1][2] and r[0]-merged[-1][1]<=5 and np.all(q[merged[-1][1]:r[0]]==-1) and np.ptp(np.log(f0[merged[-1][0]:r[1]]))<=np.log(1.15):
                merged[-1][1]=r[1]
            else:merged.append(r)
        current=[]
        for r in merged:
            v={'a':int(a+r[0]),'b':int(a+r[1]),'state':r[2],'pitch_hz':float(np.median(f0[r[0]:r[1]]))}
            runs.append(v)
            if current:
                prev=current[-1];pa=prev['a']-a;pb=prev['b']-a
                g=q[pb:r[0]]
                cond=(r[2]!=prev['state'] and r[0]-pb<=5 and np.all(g==-1) and np.ptp(np.log(f0[pa:r[1]]))<=np.log(1.15))
                if not cond:
                    all_chains.append(current);current=[]
            current.append(v)
        if current:all_chains.append(current)
    return {'runs':runs,'chains':all_chains,'labels':labels.tolist()}
def analyze_arrays(x,centers):
    p=np.full(len(centers),np.nan);v=np.full((len(centers),K),np.nan);w=v.copy()
    for j,c in enumerate(centers):
        if c<240 or c+240>len(x):continue
        a=measure(x[c-160:c+160]);b=measure(x[c-240:c+240])
        if a is None or b is None or abs(a[0]-b[0])>.08*(a[0]+b[0])/2:continue
        p[j]=(a[0]+b[0])/2;v[j]=a[1];w[j]=b[1]
    ok=np.isfinite(p)
    return {'frames':len(centers),'measured_frames':int(ok.sum()),'centers_s':(centers/SR).tolist(),
            'pitch_hz':[None if not np.isfinite(a) else float(a) for a in p],
            'amplitude_db':[[None if not np.isfinite(a) else float(a) for a in z] for z in (v+w)/2],
            'actual':chain_runs(p,v,w,ok),'smooth':chain_runs(p,v,w,ok,True)}
def fixture(variable):
    t=np.arange(SR)/SR
    f=np.full(len(t),400.) if variable else np.linspace(350,550,len(t))
    phase=2*np.pi*np.cumsum(f)/SR
    A=np.array([[1,.25,.4,.15],[.25,.3,1,.2],[.25,1,.35,.15]])
    if variable:
        # Piecewise plateaus with 20 ms linear cross fades.
        knots=[0,.31,.33,.64,.66,1.0]
        amps=np.stack([np.interp(t,knots,[A[0,j],A[0,j],A[1,j],A[1,j],A[2,j],A[2,j]]) for j in range(K)])
    else:amps=np.tile(A[0,:,None],(1,len(t)))
    x=np.sum(amps*np.cos(np.arange(1,K+1)[:,None]*phase),axis=0)
    y=analyze_arrays(x,np.arange(240,len(x)-240,80))
    return {'variable_dominance':variable,'measured_frames':y['measured_frames'],'actual_chains':[[r['state']+1 for r in c] for c in y['actual']['chains']],'smooth_chains':[[r['state']+1 for r in c] for c in y['smooth']['chains']]}
def read_record(r):
    file=ROOT/r['file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256']
    keep={k:r[k] for k in ('file','source_name','nominal_group','split','owner_group','context') if k in r}
    b,err=feats(file)
    if err:return keep|{'error':err,'frames':0,'measured_frames':0,'actual':{'runs':[],'chains':[]},'smooth':{'runs':[],'chains':[]}}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',wavfile.WavFileWarning);sr,x=wavfile.read(file)
    g=math.gcd(sr,SR);x=resample_poly(x.astype(float)/32768,SR//g,sr//g)
    a,b=b['used_frame_bounds'];centers=np.arange(a,b)*80+100
    return keep|analyze_arrays(x,centers)
def encode(q,n):
    v=np.zeros(K**n,dtype=int)
    for j in range(len(q)-n+1):
        x=0
        for c in q[j:j+n]:x=x*K+c
        v[x]+=1
    return v
def key(i,n):
    v=[]
    for _ in range(n):v.append(str(i%K+1));i//=K
    return '-'.join(v[::-1])
def getseq(r,mode):
    return [[q['state'] for q in z] for z in r[mode]['chains'] if len(z)>=2]
def permutations(rows,mode):
    rng=Random(231223);out={n:np.zeros((N+1,K**n),dtype=int) for n in (2,3)};variables={2:0,3:0};seen={n:collections.defaultdict(set) for n in (2,3)}
    for r in rows:
        for q in getseq(r,mode):
            number,sample=sampler(q)
            for n in (2,3):
                if len(q)<n:continue
                obs=encode(q,n);out[n][0]+=obs
                for i in np.flatnonzero(obs):seen[n][int(i)].add(r['nominal_group'])
                if number==1:out[n][1:]+=obs
                else:
                    variables[n]+=1
                    # Sample exactly using fixed seed; pair and triple calculations independent.
                    out[n][1:]+=np.stack([encode(sample(rng),n) for _ in range(N)])
    summary={}
    for n,A in out.items():
        obs=A[0];sd=A.std(0);z=np.divide(A-A.mean(0),sd,out=np.zeros_like(A,dtype=float),where=sd>0);mx=np.abs(z[1:]).max(1);v=(z*z).sum(1)
        p=None if not np.any(sd) else float((1+np.sum(v[1:]>=v[0]-1e-12))/(N+1))
        summary[str(n)]={'observations':int(obs.sum()),'variable_chains':variables[n],'global_p':p,'patterns':[{'sequence':key(i,n),'count':int(obs[i]),'nominal_groups':len(seen[n][i]),'expected':float(A[1:,i].mean()),'max_adjusted_p':float((1+np.sum(mx>=abs(z[0,i])-1e-12))/(N+1)) if sd[i] else None} for i in np.flatnonzero(obs)],'all_nominal_pattern_groups':{key(i,n):sorted(groups) for i,groups in seen[n].items()}}
    return summary
def summarize(rows):
    ret={'calls':len(rows),'groups':len({r['nominal_group'] for r in rows}),'frames':sum(r['frames'] for r in rows),'measured_frames':sum(r['measured_frames'] for r in rows)}
    for m in ('actual','smooth'):
        ret[m]={'calls_with_stable_run':sum(bool(r[m]['runs']) for r in rows),'groups_with_stable_run':len({r['nominal_group'] for r in rows if r[m]['runs']}),
               'states_group_coverage':[len({r['nominal_group'] for r in rows if any(x['state']==i for x in r[m]['runs'])}) for i in range(K)],
               'runs':sum(len(r[m]['runs']) for r in rows),'calls_with_transition':sum(bool(getseq(r,m)) for r in rows),'groups_with_transition':len({r['nominal_group'] for r in rows if getseq(r,m)}),'calls_with_triple':sum(any(len(x)>=3 for x in getseq(r,m)) for r in rows),'groups_with_triple':len({r['nominal_group'] for r in rows if any(len(x)>=3 for x in getseq(r,m))})}
        ret[m]['conditional_order']=permutations(rows,m)
    return ret
def main():
    rows=json.load(open(ROOT/'datasets/direct-token-manifest.json'))['rows']
    cm=json.load(open(ROOT/'datasets/direct-token-cross-manifest.json'))+json.load(open(ROOT/'results/context-expand-results.json'))['new_rows']
    cm=[r|{'context':r['source_name'][0],'split':'transfer'} for r in cm]
    assert len(rows)==125 and len(cm)==73
    result=[read_record(r) for r in rows+cm]
    parts={s:[r for r in result if r['split']==s] for s in ['development','held','transfer']}
    summary={s:summarize(rs) for s,rs in parts.items()}
    matched={m:sorted({r['nominal_group'] for r in parts['transfer'] if r['context']=='B' and getseq(r,m)}&{r['nominal_group'] for r in parts['transfer'] if r['context']=='F' and getseq(r,m)}) for m in ('actual','smooth')}
    print(json.dumps({'engineering_fixtures':[fixture(True),fixture(False)],'summary':summary,'matched_context_cats':matched,'recordings':result},indent=2,allow_nan=False))
if __name__=='__main__':main()

"""Direct acoustic tiles -> shared catalogue -> within-call ordering."""
import json,hashlib,math,sys,warnings
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d
from scipy.fft import dct
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
K=8
SEED=231223
def feats(p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",wavfile.WavFileWarning)
        sr,x=wavfile.read(p)
    if x.ndim!=1 or x.dtype!=np.int16:return None,'not mono PCM16'
    g=math.gcd(sr,8000)
    x=resample_poly(x.astype(np.float64)/32768,8000//g,sr//g)
    if len(x)<200:return None,'shorter than frame'
    frames=np.lib.stride_tricks.sliding_window_view(x,200)[::80]
    z=np.abs(np.fft.rfft(frames*np.hanning(200),n=512))**2
    f=np.fft.rfftfreq(512,1/8000);band=(f>=100)&(f<=3500)
    e=z[:,band].sum(axis=1)
    if not np.isfinite(e).all() or e.max()<=1e-12:return None,'silent/nonfinite'
    good=e>=e.max()*10**(-32/10)
    # Bridge at most 2 internal inactive frames.
    i=0
    while i<len(good):
        if good[i]:i+=1;continue
        b=i
        while i<len(good) and not good[i]:i+=1
        if b>0 and i<len(good) and i-b<=2:good[b:i]=True
    runs=[];i=0
    while i<len(good):
        if not good[i]:i+=1;continue
        b=i
        while i<len(good) and good[i]:i+=1
        runs.append((b,i))
    a,b=max(runs,key=lambda r:r[1]-r[0]);original=[a,b]
    if b-a>=24:a+=4;b-=4
    if b-a<8:return None,'under 8 event frames'
    mel=lambda f:2595*np.log10(1+f/700)
    hz=lambda m:700*(10**(m/2595)-1)
    edges=hz(np.linspace(mel(100),mel(3500),26))
    T=np.stack([np.clip(np.minimum((f-l)/(m-l),(h-f)/(h-m)),0,1) for l,m,h in zip(edges[:-2],edges[1:-1],edges[2:])])
    c=dct(np.log(np.maximum(z@T.T,1e-14)),type=2,axis=1,norm='ortho')[:,1:7]
    def tiles(c):
        return np.array([np.r_[c[j:j+4].mean(axis=0),c[j+4:j+8].mean(axis=0)] for j in range(a,b-7,8)])
    return {'x':tiles(c),'smooth':tiles(np.concatenate([c[:a],gaussian_filter1d(c[a:b],6,axis=0,mode='reflect'),c[b:]],axis=0)),
            'event_frame_bounds':original,'used_frame_bounds':[a,b],'starts_s':[round((j*80+100)/8000,4) for j in range(a,b-7,8)]},None
def counts(seqs):
    ct=np.zeros(K*K,dtype=np.int64)
    for q in seqs:
        if len(q)>1:ct+=np.bincount(K*q[:-1]+q[1:],minlength=K*K)
    return ct
def order_test(seqs):
    seqs=[np.asarray(q,dtype=int) for q in seqs if len(q)>1]
    obs=counts(seqs);rng=np.random.default_rng(SEED)
    perm=[]
    for i in range(2000):
        sh=[]
        for q in seqs:
            h=(len(q)+1)//2
            sh.append(np.r_[rng.permutation(q[:h]),rng.permutation(q[h:])])
        perm.append(counts(sh))
    perm=np.array(perm);avg=perm.mean(0);sd=perm.std(0)
    variable=sd>0
    # Exchangeable draws including observed in moment estimate, then score each draw comparably.
    combined=np.vstack([obs,perm]);mu=combined.mean(0);sigma=combined.std(0)
    zz=np.divide(combined-mu,sigma,out=np.zeros_like(combined,dtype=float),where=sigma>0)
    off=np.array([i//K!=i%K for i in range(K*K)])
    maxz=np.max(np.abs(zz[1:]),axis=1)
    p=(1+(maxz[:,None]>=np.abs(zz[0])).sum(0))/2001
    def global_result(mask):
        g=(zz[:,mask]**2).sum(1)
        return {'statistic':float(g[0]),'p':float((1+np.sum(g[1:]>=g[0]))/2001)}
    return {'observed_counts':obs.reshape(K,K).tolist(),'null_mean_counts':avg.reshape(K,K).tolist(),'null_sd_counts':sd.reshape(K,K).tolist(),'pair_p_max':p.reshape(K,K).tolist(),
            'global_all':global_result(np.ones(K*K,dtype=bool)),'global_offdiagonal':global_result(off),
            'calls':len(seqs),'adjacent_pairs':int(obs.sum()),'self_pairs':int(obs[~off].sum()),'null_self_mean':float(avg[~off].sum()),'distinct_pairs':int(obs[off].sum())}
def main():
    manifest=json.load(open(ROOT/'datasets/direct-token-manifest.json'))
    rec=[];reject=[]
    for row in manifest['rows']:
        p=ROOT/row['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        d,err=feats(p)
        if err:reject.append(row|{'reason':err});continue
        rec.append(row|d)
    train=np.vstack([r['x'] for r in rec if r['split']=='development'])
    sc=StandardScaler().fit(train)
    km=KMeans(K,n_init=20,random_state=SEED).fit(sc.transform(train))
    d0=km.transform(sc.transform(train));lab0=d0.argmin(1);near=np.percentile(d0.min(1),90)
    out=[]
    for r in rec:
        d=km.transform(sc.transform(r['x']))
        lab=d.argmin(1); dd=d.min(1)
        smooth=km.predict(sc.transform(r['smooth']))
        assert len(lab)==len(smooth)==len(r['starts_s'])
        keep={k:v for k,v in r.items() if k not in ('x','smooth')}
        out.append(keep|{'tokens':lab.tolist(),'smooth_tokens':smooth.tolist(),'centroid_distances':dd.tolist(),'near_tokens':int((dd<=near).sum())})
    summaries={}
    for split in ('development','held'):
        splitrows=[r for r in out if r['split']==split]
        tok=np.concatenate([r['tokens'] for r in splitrows])
        sums={'clips':len(splitrows),'nominal_groups':len({r['nominal_group'] for r in splitrows}),'tokens':len(tok),'near_tokens':sum(r['near_tokens'] for r in splitrows),'multi_token_clips':sum(len(r['tokens'])>1 for r in splitrows),'per_cluster_tokens':np.bincount(tok,minlength=K).tolist(),'per_cluster_groups':[len({r['nominal_group'] for r in splitrows if k in r['tokens']}) for k in range(K)]}
        if split=='held':
            sums['observed_order']=order_test([r['tokens'] for r in splitrows]);sums['smooth_order']=order_test([r['smooth_tokens'] for r in splitrows])
        summaries[split]=sums
    print(json.dumps({'protocol':'direct-token-protocol.md','seed':SEED,'cluster_ids':list('ABCDEFGH'),'centroids_std':km.cluster_centers_.tolist(),'development_mean':sc.mean_.tolist(),'development_scale':sc.scale_.tolist(),'train_90pct_near_distance':near,'summaries':summaries,'rows':out,'excluded':reject},indent=2,allow_nan=False))
if __name__=='__main__':main()

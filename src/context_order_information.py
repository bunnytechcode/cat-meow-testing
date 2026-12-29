"""Direct test of incremental context information from within-meow order."""
import json,hashlib,math
from collections import Counter
from random import Random
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly,find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from direct_token_sequence import ROOT,feats,K
from direct_token_run_collapse import collapse,ct
from context_expand_sampler import sampler
MASK=np.array([i//K!=i%K for i in range(K*K)])
def continuous(p,d):
    sr,x=wavfile.read(p);g=math.gcd(sr,8000);x=resample_poly(x.astype(float)/32768,8000//g,sr//g)
    a,b=d['used_frame_bounds'];cent=[];pitch=[]
    for j in range(a,b):
        k=j*80+100;w=x[max(0,k-160):min(len(x),k+160)]
        if len(w)<240:continue
        w=w-w.mean();power=abs(np.fft.rfft(w*np.hanning(len(w)),512))**2;f=np.fft.rfftfreq(512,1/8000);band=(f>=100)&(f<=3500)
        cent.append(float(np.dot(power[band],f[band])/max(power[band].sum(),1e-20)))
        r=np.correlate(w,w,mode='full')[len(w)-1:];n=len(w)
        lo=8;hi=min(67,n-2)
        ac=np.array([np.dot(w[:-lag],w[lag:])/max(np.sqrt(np.dot(w[:-lag],w[:-lag])*np.dot(w[lag:],w[lag:])),1e-20) for lag in range(lo,hi+1)])
        peaks=find_peaks(ac)[0]
        if len(peaks):
            best=peaks[np.argmax(ac[peaks])]
            good=[q for q in peaks if ac[q]>=.6 and ac[q]>=.9*ac[best]]
            if good:pitch.append((j,8000/(lo+min(good))))
    def stats(z):
        return [float(np.median(z)),float(np.percentile(z,75)-np.percentile(z,25))] if len(z) else [0.,0.]
    pp=[v for j,v in pitch];mid=(a+b)/2;early=[v for j,v in pitch if j<mid];late=[v for j,v in pitch if j>=mid]
    return np.r_[.01*(b-a),d['x'].mean(axis=0),d['x'].std(axis=0),stats(pp),len(pp)/max(1,len(cent)),(np.median(late)-np.median(early)) if early and late else 0,stats(cent)]
def halves(seq):
    h=(len(seq)+1)//2;return np.r_[np.bincount(seq[:h],minlength=K)/max(1,h),np.bincount(seq[h:],minlength=K)/max(1,len(seq)-h)]
def order(seq,seed):
    q=collapse(seq);num,sample=sampler(q);rng=Random(seed);obs=ct(q,2)[MASK]
    expected=np.mean([ct(sample(rng),2)[MASK] for _ in range(256)],axis=0) if num>1 else obs
    return (obs-expected)/max(1,len(q)-1)
def main():
    old=json.load(open(ROOT/'results/direct-token-cross-results.json'))['rows'];new=json.load(open(ROOT/'results/context-expand-results.json'))['new_rows'];rows=[r for r in old if r['source_name'][0] in 'BF']+new
    owners=sorted({r['owner_group'] for r in rows});assert len(rows)==72 and len(owners)==6
    X=[];actual=[];smooth=[];y=np.array([r['source_name'][0]=='F' for r in rows],int)
    for i,r in enumerate(rows):
        p=ROOT/r['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'];d,e=feats(p);assert e is None
        seq=r['tokens'];q=collapse(seq);X.append([continuous(p,d),halves(seq),np.r_[halves(q),len(q)]]);actual.append(order(seq,231223+i));smooth.append(order(r['smooth_tokens'],231223+i))
    blocks=[np.stack([x[k] for x in X]) for k in range(3)];actual=np.array(actual);smooth=np.array(smooth)
    o=np.array([r['owner_group'] for r in rows]);c=np.array([r['nominal_group'] for r in rows])
    def weights(ix):
        co=Counter(o[ix]);cats={z:len(set(c[ix][o[ix]==z])) for z in co};cc=Counter(zip(o[ix],c[ix],y[ix]))
        w=np.array([1/(len(co)*cats[o[i]]*2*cc[o[i],c[i],y[i]]) for i in ix]);return w/w.sum()
    out=[]
    for hold in owners:
        ti=np.flatnonzero(o!=hold);vi=np.flatnonzero(o==hold);w=weights(ti);vw=weights(vi);scores={}
        for name,bs in [('baseline',blocks),('actual_order',blocks+[actual]),('smooth_order',blocks+[smooth])]:
            transformed=[]
            for z in bs:
                sc=StandardScaler().fit(z[ti],sample_weight=w);transformed.append(sc.transform(z)/np.sqrt(z.shape[1]))
            xx=np.concatenate(transformed,axis=1)
            m=LogisticRegression(C=1,solver='lbfgs',max_iter=3000).fit(xx[ti],y[ti],sample_weight=w*len(ti))
            p=m.predict_proba(xx[vi])[:,1];loss=-np.log(np.clip(np.where(y[vi],p,1-p),1e-15,1))
            scores[name]={'log_loss':float(vw@loss),'balanced_accuracy':float(vw@((p>=.5)==y[vi])),'probability':p.tolist()}
        out.append({'owner':hold,'cats':sorted(set(c[vi])),'n':len(vi),'rows':[rows[i]['source_name'] for i in vi],'labels':y[vi].tolist(),'scores':scores})
    means={m:{k:float(np.mean([r['scores'][m][k] for r in out])) for k in ('log_loss','balanced_accuracy')} for m in out[0]['scores']}
    import itertools
    diffs={}
    for b in ('baseline','smooth_order'):
        d=np.array([r['scores'][b]['log_loss']-r['scores']['actual_order']['log_loss'] for r in out])
        nul=[np.mean(d*np.array(s)) for s in itertools.product([-1,1],repeat=len(d))]
        diffs[b]={'owner_reductions_nats':d.tolist(),'mean_reduction_nats':float(d.mean()),'owners_positive':int(sum(d>0)),'one_sided_exact_sign_flip_diagnostic':float(np.mean(np.array(nul)>=d.mean()-1e-12))}
    print(json.dumps({'owners':len(owners),'cats':len(set(c)),'calls':len(rows),'mean_scores':means,'actual_increment':diffs,'held_owner_results':out},indent=2))
if __name__=='__main__':main()

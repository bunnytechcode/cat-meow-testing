import json,hashlib
import numpy as np
from direct_token_sequence import ROOT,feats,order_test,K
from direct_token_run_collapse import eval_mode
def main():
    prior=json.load(open(ROOT/'results/direct-token-results.json'));mean=np.array(prior['development_mean']);scale=np.array(prior['development_scale']);centers=np.array(prior['centroids_std'])
    near=prior['train_90pct_near_distance']
    rows=[];excluded=[]
    for r in json.load(open(ROOT/'datasets/direct-token-cross-manifest.json')):
        p=ROOT/r['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        try:d,err=feats(p)
        except Exception as e:d,err=None,str(e)
        if err:excluded.append(r|{'reason':err});continue
        def assign(v):
            z=(v-mean)/scale
            dist=np.linalg.norm(z[:,None]-centers[None],axis=2)
            return dist.argmin(1),dist.min(1)
        tok,dd=assign(d['x']);sm,_=assign(d['smooth'])
        rows.append(r|{'tokens':tok.tolist(),'smooth_tokens':sm.tolist(),'near_tokens':int(np.sum(dd<=near)),'distances':dd.tolist(),'starts_s':d['starts_s'],'event_frame_bounds':d['event_frame_bounds'],'used_frame_bounds':d['used_frame_bounds']})
    # Same codebook used without refit.
    out={'eligible':len(rows),'nominal_groups':len({r['nominal_group'] for r in rows}),'owner_groups':len({r['owner_group'] for r in rows}),'tiles':sum(len(r['tokens']) for r in rows),'near_tiles':sum(r['near_tokens'] for r in rows),'per_code_groups':[len({r['nominal_group'] for r in rows if k in r['tokens']}) for k in range(K)],'per_code_tiles':np.bincount(np.concatenate([r['tokens'] for r in rows]),minlength=K).tolist(),'tile_order':{m:order_test([r[m] for r in rows]) for m in ('tokens','smooth_tokens')},'run_order':{m:eval_mode(rows,m) for m in ('tokens','smooth_tokens')},'rows':rows,'excluded':excluded}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()

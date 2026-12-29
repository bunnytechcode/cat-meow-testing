"""Expanded context-conditioned order test; owner-equal matched contrast."""
import json,hashlib
from pathlib import Path
import numpy as np
from direct_token_sequence import ROOT,feats
from direct_token_context_order import eligible,psummary
from context_expand_sampler import collect
K=8
def score(rows,common=True):
    groups=sorted(eligible(rows,'tokens')&eligible(rows,'smooth_tokens') if common else eligible(rows,'tokens'));owners={g:next(r['owner_group'] for r in rows if r['nominal_group']==g) for g in groups}
    ownergroups=sorted(set(owners.values()));assert groups
    results={'rows':len(rows),'matched_nominal_cats':groups,'matched_owners':ownergroups,'excluded_cats':sorted({r['nominal_group'] for r in rows}-set(groups))}
    for m in (('tokens','smooth_tokens') if common else ('tokens',)):
        out=collect(rows,m,groups);rates={};summary={}
        for c in 'BF':
            byowner={o:[] for o in ownergroups};detail=[]
            for g in groups:
                e=out[g,c]; v=e['v'];n=int(v[0].sum());assert n and np.all(v.sum(1)==n)
                byowner[owners[g]].append(v/n)
                detail.append({'cat':g,'owner':owners[g],'calls':e['calls'],'variable_calls':e['variable'],'HB':int(v[0,K*7+1]),'opportunities':n,'null_HB':float(v[1:,K*7+1].mean())})
            rates[c]=np.mean([np.mean(v,axis=0) for v in byowner.values()],axis=0)
            summary[c]={'HB':sum(d['HB'] for d in detail),'opportunities':sum(d['opportunities'] for d in detail),'null_HB_mean':sum(d['null_HB'] for d in detail),'per_cat':detail,'inference':psummary(rates[c])}
        results[m]={'contexts':summary,'interaction_F_minus_B':psummary(rates['F']-rates['B'])}
    return results
def main():
    prior=json.load(open(ROOT/'results/direct-token-results.json'));mean=np.array(prior['development_mean']);scale=np.array(prior['development_scale']);centers=np.array(prior['centroids_std']);near=prior['train_90pct_near_distance']
    old=json.load(open(ROOT/'results/direct-token-cross-results.json'))['rows']
    rows=[];excluded=[];seen=set()
    previous={r['original_sha256'] for r in json.load(open(ROOT/'datasets/day2-discovery-digests.json'))}|{r['original_sha256'] for r in json.load(open(ROOT/'datasets/expanded-real-digests.json')) if r.get('original_sha256')}
    receipt=json.load(open(ROOT/'datasets/context-expand-receipts.json'))
    for x in receipt:
        if x['status']!='ok':excluded.append(x);continue
        p=ROOT/x['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
        if x['sha256'] in seen or x['sha256'] in previous:
            excluded.append(x|{'reason':'raw duplicate of previously analyzed or acquired cut'});continue
        seen.add(x['sha256'])
        try:d,err=feats(p)
        except Exception as e:d,err=None,str(e)
        if err:excluded.append(x|{'reason':err});continue
        def assign(v):
            dist=np.linalg.norm(((v-mean)/scale)[:,None]-centers[None],axis=2);return dist.argmin(1),dist.min(1)
        lab,dd=assign(d['x']);sm,_=assign(d['smooth'])
        rows.append(x|dict(source_name=Path(x['name']).name,nominal_group=x['cat'],owner_group=x['owner'],tokens=lab.tolist(),smooth_tokens=sm.tolist(),near_tokens=int((dd<=near).sum()),distances=dd.tolist(),starts_s=d['starts_s']))
    combo=[r for r in old if r['source_name'][0] in 'BF']+rows
    allcodes=np.concatenate([r['tokens'] for r in combo]);coverage={'clips':len(combo),'nominal_cats':len({r['nominal_group'] for r in combo}),'owners':len({r['owner_group'] for r in combo}),'tiles':len(allcodes),'per_code_cat_coverage':[len({r['nominal_group'] for r in combo if k in r['tokens']}) for k in range(K)],'per_code_tiles':np.bincount(allcodes,minlength=K).tolist()}
    result={'acoustic_code_coverage':coverage,'expanded_real_all_matched':score(combo,common=False),'actual_new_successes':sum(r['status']=='ok' for r in receipt),'eligible_new':len(rows),'new_tiles':sum(len(r['tokens']) for r in rows),'near_new_tiles':sum(r['near_tokens'] for r in rows),'new_rows':rows,'excluded':excluded,'expanded_panel':score(combo),'new_only':score(rows)}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()

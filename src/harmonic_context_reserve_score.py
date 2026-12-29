"""Targeted H2->H1 occurrence in fresh context cuts and prior exploratory panel."""
import json,itertools,collections
from pathlib import Path
import numpy as np
from direct_harmonic_patterns import ROOT,read_record,getseq,blocks
def load(p):return json.load(open(ROOT/p))
def eligible(r):
    if not r.get('frames'):return False
    ok=np.array([x is not None for x in r['pitch_hz']])
    return bool(ok.sum()>=.5*len(ok) and max((b-a for a,b in blocks(ok)),default=0)>=13)
def present(r,m):
    return any(a==1 and b==0 for q in getseq(r,m) for a,b in zip(q[:-1],q[1:]))
def meta(r):
    e=eligible(r)
    return {k:r[k] for k in ('file','source_name','nominal_group','owner_group','context','split') if k in r}|{'frames':r['frames'],'measured_frames':r['measured_frames'],'measurement_eligible':e,
              'H2_to_H1_actual':present(r,'actual') if e else None,'H2_to_H1_smooth':present(r,'smooth') if e else None,
              'median_f0_hz':float(np.median([x for x in r['pitch_hz'] if x is not None])) if e else None}
def summarize(rows):
    paired=[];bycat={};owners={}
    for cat in sorted({r['nominal_group'] for r in rows}):
        owner=next(r['owner_group'] for r in rows if r['nominal_group']==cat);owners[cat]=owner
        v={}
        for c in 'BF':
            a=[r for r in rows if r['nominal_group']==cat and r['context']==c];e=[r for r in a if r['measurement_eligible']]
            v[c]={'records':len(a),'eligible':len(e),'H2_to_H1_actual':sum(r['H2_to_H1_actual'] for r in e),'H2_to_H1_smooth':sum(r['H2_to_H1_smooth'] for r in e),
                  'median_measured_frames':float(np.median([r['measured_frames'] for r in e])) if e else None,'median_f0_hz':float(np.median([r['median_f0_hz'] for r in e])) if e else None}
        bycat[cat]={'owner':owner,**v}
        if all(v[c]['eligible'] for c in 'BF'):paired.append(cat)
    byowner=collections.defaultdict(list)
    for cat in paired:
        z=bycat[cat];byowner[z['owner']].append(z)
    results={}
    for mode in ('actual','smooth'):
        target='H2_to_H1_'+mode;rates={}
        for o,v in sorted(byowner.items()):
            rates[o]={c:float(np.mean([r[c][target]/r[c]['eligible'] for r in v])) for c in 'BF'}
        d=np.array([r['F']-r['B'] for r in rates.values()])
        p=None
        if len(d):
            null=np.array([np.mean(d*np.array(s)) for s in itertools.product((-1,1),repeat=len(d))])
            p=float(np.mean(abs(null)>=abs(d.mean())-1e-12))
        results[mode]={'owner_rates':rates,'mean_F_minus_B_rate':float(d.mean()) if len(d) else None,'owner_sign_flip_two_sided_p':p}
    pos=[r for r in rows if r['H2_to_H1_actual'] and r['context'] in 'BF']
    matched_pos=[r for r in pos if r['nominal_group'] in paired]
    return {'records':len(rows),'eligible':sum(r['measurement_eligible'] for r in rows),'matched_nominal_cats':paired,'matched_owners':sorted(byowner),'positives':len(pos),'positive_owners':sorted({r['owner_group'] for r in pos}),'matched_positives':len(matched_pos),'matched_positive_owners':sorted({r['owner_group'] for r in matched_pos}), 'by_cat':bycat,'results':results,'positives_by_context':{c:sum(r['context']==c for r in pos) for c in 'BF'}}
def main():
    receipt=load('datasets/harmonic-context-reserve-receipts.json')
    old_sha=set()
    for p in ('datasets/day2-discovery-digests.json','datasets/expanded-real-digests.json','datasets/direct-token-cross-manifest.json','datasets/context-expand-receipts.json'):
        for row in load(p):
            for k in ('sha256','original_sha256'):
                if row.get(k):old_sha.add(row[k])
    def hashes(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('sha256','original_sha256','source_sha256') and isinstance(v,str) and len(v)==64:old_sha.add(v)
                elif isinstance(v,(dict,list)):hashes(v)
        elif isinstance(x,list):
            for v in x:hashes(v)
    for p in (ROOT/'datasets').glob('*.json'):
        if p.name.startswith('harmonic-context-reserve'):continue
        hashes(json.loads(p.read_text()))
    r=[];excluded=[];seen=set(old_sha)
    for row in receipt:
        if row['status']!='ok':excluded.append(row);continue
        if row['sha256'] in seen:excluded.append(row|{'reason':'prior or duplicate WAV digest'});continue
        seen.add(row['sha256'])
        r.append(read_record(row|{'source_name':Path(row['name']).name,'nominal_group':row['cat'],'owner_group':row['owner'],'context':row['context'],'split':'fresh_context_reserve'}))
    old=[x for x in load('results/direct-harmonic-patterns.json')['recordings'] if x['split']=='transfer' and x['context'] in 'BF']
    assert len(old)==72
    fresh=[meta(x) for x in r];previous=[meta(x) for x in old];s=summarize(fresh)
    combined=summarize(previous+fresh)
    if len(combined['matched_nominal_cats'])<10:
        for v in combined['results'].values():v['owner_sign_flip_two_sided_p']=None
    print(json.dumps({'new_requested':len(receipt),'new_success':sum(x['status']=='ok' for x in receipt),'new_unique':len(r),'excluded':excluded,
      'new_only':s,'previous':summarize(previous),'combined':combined,'fresh_context_gate':len(s['matched_nominal_cats'])>=10 and s['matched_positives']>=2 and len(s['matched_positive_owners'])>=2,
      'fresh_occurrence_gate':s['matched_positives']>=2 and len(s['matched_positive_owners'])>=2,'fresh_measurements':r,'per_record':previous+fresh},indent=2,allow_nan=False))
if __name__=='__main__':main()

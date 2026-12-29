"""Freeze unused matched-context cuts, metadata-only, never reopen prior requested files."""
import json,hashlib,re,subprocess
from pathlib import Path
from direct_token_sequence import ROOT
def main():
    index=ROOT/'data/catmeows-direct-index.json';rows=json.loads(index.read_text())
    selected_prior=json.load(open(ROOT/'datasets/context-expand-manifest.json'))
    old={Path(r['name']).name for r in selected_prior['selected']}|{r['source_name'] for r in json.load(open(ROOT/'datasets/direct-token-cross-manifest.json'))}
    # All previously documented exact source names, regardless of acquisition status. Do not inspect sealed bytes.
    rx=re.compile(r'[BFI]_[A-Z]{3}[0-9]{2}_(?:MC|EU)_[FM][IN]_[A-Z]{3}[0-9]{2}_[123][0-9]{2}\.wav')
    for p in list((ROOT/'datasets').glob('*.json'))+list((ROOT/'datasets').glob('*.md'))+list((ROOT/'results').glob('*.json'))+list((ROOT/'results').glob('*.md')):
        old.update(rx.findall(p.read_text(errors='replace')))
    groups=set(map(tuple,selected_prior['eligible_groups']));end={a['name']:b['offset']-1 for a,b in zip(sorted(rows,key=lambda x:x['offset']),sorted(rows,key=lambda x:x['offset'])[1:])}
    out=[]
    for r in rows:
        fname=Path(r['name']).name;p=fname.split('_')
        if len(p)!=6 or p[0] not in ('B','F') or p[4] in {'FER01','GIA01','GIO01','SIM10'} or (p[1],p[4]) not in groups or not rx.fullmatch(fname) or fname in old or r['name'] not in end:continue
        out.append(r|{'end':end[r['name']],'cat':p[1],'owner':p[4],'context':p[0],'session':p[5][0]})
    # Interleave cat/context by rank within condition, so interruption doesn't exhaust one group first.
    pools={}
    for r in out:pools.setdefault((r['cat'],r['context']),[]).append(r)
    for p in pools.values():p.sort(key=lambda r:hashlib.sha256(('harmonic-context-231223'+r['name']).encode()).hexdigest())
    order=[]
    for i in range(max(map(len,pools.values()))):
        order.extend(p[i] for k,p in sorted(pools.items()) if i<len(p))
    for i,r in enumerate(order):
        r['id']=f'HC{i+1:03}';r['reserve_bytes']=r['end']-r['offset']+1
        assert 0<r['reserve_bytes']<=100000
    cap=sum(r['reserve_bytes'] for r in order);assert cap<2*1024*1024
    print(json.dumps({'source_revision':selected_prior['source_revision'],'index_sha256':hashlib.sha256(index.read_bytes()).hexdigest(),'excluded_count_documented_names':len(old),'eligible_groups':sorted(groups),'excluded_owners':sorted(['FER01','GIA01','GIO01','SIM10']),'selected':order,'cap_bytes':cap},indent=2))
if __name__=='__main__':main()

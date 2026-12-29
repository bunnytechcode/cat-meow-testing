"""Export audit-friendly table of all observed physical pair/triple events."""
import json,csv
from direct_token_sequence import ROOT
def main():
    q=json.load(open(ROOT/'results/direct-harmonic-recurrence-summary.json'))
    rows={}
    for f in ('direct-harmonic-patterns.json','direct-harmonic-meow10k.json'):
        for r in json.load(open(ROOT/'results'/f))['recordings']: rows[r['source_name']]=r
    table=[]
    for x in q['all_transition_records']:
        r=rows[x['source']];a,b=x['start_frame'],x['end_frame'];p=r['pitch_hz'][a:b]
        name={'development':'Feline-age development','held':'Feline-age held','transfer':'CatMeows','direct':'Meow-10K pilot','expanded':'Meow-10K expansion'}[x['split']]
        table.append({'dataset_panel':name,'pattern':'-'.join(map(str,x['sequence'])),'sequence_length':len(x['sequence']),'source_record':x['source'],'nominal_group_or_file':x['group'],'suspected_source_component':x['component'],
                      'assigned_context_only_CatMeows':{'B':'brushing','F':'waiting for food','I':'isolation'}.get(r.get('context'),''),
                      'source_event_start_s':r['centers_s'][a],'source_event_last_frame_s':r['centers_s'][b-1],
                      'first_transition_phase':x['phase_of_first_transition'],'duration_s':x['duration_s'],'pitch_min_hz':min(p),'pitch_max_hz':max(p)})
    with open(ROOT/'results/harmonic-transition-catalogue.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
if __name__=='__main__':main()

"""Post hoc descriptive transition-level source grouping and position audit."""
import json,collections
from scipy.io import wavfile
from scipy.signal import butter,sosfiltfilt
from direct_token_sequence import ROOT
from meow10k_direct_events import pair_score
def load(p):return json.load(open(ROOT/'results'/p))
def main():
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    links=load('meow10k-label-copy-audit.json')['cross_file_links']
    for l in links:
        a,b=find(l['file_a']),find(l['file_b'])
        if a!=b:parent[max(a,b)]=min(a,b)
    records=[]
    for fn in ('direct-harmonic-patterns.json','direct-harmonic-meow10k.json'):
        for r in load(fn)['recordings']:
            for c in r['actual']['chains']:
                q=[z['state']+1 for z in c]
                for n in (2,3):
                    for i in range(len(q)-n+1):
                        a,b=c[i],c[i+n-1]
                        center=(a['b']+c[i+1]['a'])/2
                        records.append({'sequence':q[i:i+n],'source':r['source_name'],'group':r['nominal_group'],'split':r['split'],
                            'component':find(r['nominal_group']) if fn.endswith('meow10k.json') else r['nominal_group'],
                            'start_frame':a['a'],'end_frame':b['b'],'phase_of_first_transition':center/r['frames'],
                            'duration_s':(b['b']-a['a'])*.01})
    triples=[r for r in records if r['sequence']==[1,2,3]]
    ps=[]
    for eid in ('Z005-E02','Z042-E02'):
        p=ROOT/'data/meow10k-expanded-events'/(eid+'.wav');sr,w=wavfile.read(p)
        assert sr==16000
        ps.append(sosfiltfilt(butter(4,[200,3500],fs=sr,btype='bandpass',output='sos'),w.astype(float)/32768))
    corr,sec=pair_score(*ps)
    example=next(x for x in links if {x['file_a'],x['file_b']}=={'Z005','Z042'})
    print(json.dumps({'all_transition_records':records,'H2_to_H1':[r for r in records if r['sequence']==[2,1]],'H1_H2_H3':triples,
                      'triple_123_distinct_meow10k_linked_source_components':len({r['component'] for r in triples}),
                      'triple_123_candidate_events_pair_score':{'correlation':corr,'length_s':sec,'pass_copy_threshold':corr>=.97},'other_event_source_link':example},indent=2))
if __name__=='__main__':main()

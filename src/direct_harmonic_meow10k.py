"""Transfer unchanged direct harmonic measure onto prior retained waveform events."""
import json,hashlib
from scipy.io import wavfile
from direct_harmonic_patterns import ROOT,read_record,summarize
def main():
    rows=[]
    for panel,fn in [('direct','meow10k-direct-events.json'),('expanded','meow10k-expanded-results.json')]:
        d=json.load(open(ROOT/'results'/fn))
        group=[]
        for r in d['per_event']:
            p=ROOT/'data'/f'meow10k-{panel}-events'/(r['event']+'.wav')
            sr,w=wavfile.read(p);assert sr==16000
            assert hashlib.sha256(w.astype('<i2').tobytes()).hexdigest()==r['event_pcm_sha256']
            q={'file':str(p.relative_to(ROOT)),'source_name':r['event'],'nominal_group':r['recording'],'split':panel,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            group.append(read_record(q))
        rows.extend(group)
    assert len(rows)==144
    out={p:summarize([r for r in rows if p=='combined' or r['split']==p]) for p in ('direct','expanded','combined')}
    print(json.dumps({'group_unit':'source file (not identified cat)','summary':out,'recordings':rows},indent=2,allow_nan=False))
if __name__=='__main__':main()

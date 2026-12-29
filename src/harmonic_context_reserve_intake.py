import json,os,struct,zlib,hashlib,re
from pathlib import Path
from urllib.request import Request,urlopen
from day1_qc import CAT,ROOT
M=ROOT/'datasets/harmonic-context-reserve-manifest.json'
OUT=ROOT/'data/harmonic-context-reserve'
def main():
    j=json.load(open(M));OUT.mkdir(exist_ok=False)
    ledger=OUT/'ledger.jsonl';used=0;results=[]
    def log(r):
        with open(ledger,'a') as f:f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno())
    for x in j['selected']:
        i=x['id'];start=x['offset'];end=x['end'];n=x['reserve_bytes'];used+=n;assert used<=j['cap_bytes']
        log({'event':'reserve','id':i,'range':[start,end],'bytes':n,'reserved_total':used})
        body=0
        try:
            rq=Request(CAT+f"dataset.zip?r={start}-{end}",headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urlopen(rq,timeout=12) as resp:
                m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",resp.headers.get('Content-Range',''))
                if resp.status!=206 or not m or tuple(map(int,m.groups()))!=(start,end,8861099):raise IOError('range mismatch')
                payload=resp.read(n+1);body=len(payload)
            if len(payload)!=n:raise IOError('body size mismatch')
            sig,ver,flag,method,t,d,crc,cs,us,nl,el=struct.unpack_from('<IHHHHHIIIHH',payload)
            if sig!=0x04034b50 or flag&1:raise IOError('invalid/encrypted local entry')
            member=payload[30:30+nl].decode();assert member==x['name']
            a=30+nl+el;b=a+x['compressed'];assert b<=len(payload)
            comp=payload[a:b];raw=zlib.decompress(comp,-15) if method==8 else comp if method==0 else None
            assert raw is not None and len(raw)==x['size'] and zlib.crc32(raw)&0xffffffff==x['crc32']
            path=OUT/f'{i}.wav';path.write_bytes(raw)
            r=x|{'status':'ok','body_read':body,'sha256':hashlib.sha256(raw).hexdigest(),'file':str(path.relative_to(ROOT))}
        except Exception as e:r=x|{'status':'failed','body_read':body,'error':f'{type(e).__name__}: {str(e)[:180]}'}
        results.append(r);log({'event':'result',**r});print(i,r['status'],body,flush=True)
    (ROOT/'datasets/harmonic-context-reserve-receipts.json').write_text(json.dumps(results,indent=2))
    print('complete',sum(r['status']=='ok' for r in results),'of',len(results),flush=True)
if __name__=='__main__':main()

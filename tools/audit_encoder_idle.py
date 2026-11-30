"""Audit the combined Viewer timeline, retaining stage offsets and concurrent hardware evidence."""
import argparse
import csv
import gzip
import json
import shutil
from itertools import groupby
from pathlib import Path

import numpy as np
from lpu32_idle_cycles import UNITS, mark, resource, spans

CATEGORIES = ('unattributed','mem','mxm_load_or_dequant','vxm_bypass','sxm','c2c',
              'imem_reload','page_wait','outside_invocation','output_readback')


def bucket(name, detail):
    if name in UNITS:
        return resource(name,detail)
    if name=='Session.Invocation':
        return 'session'
    if name=='ICU.PageReadyWait':
        return 'page_wait'
    if name in ('ICU.ImemLoadWait','ICU.Reload'):
        return 'imem_reload'
    if name.startswith('SXM.'):
        return 'sxm'
    if name.startswith('MEM.'):
        return 'mem'
    if name.startswith(('SR.','C2C.')) and name!='C2C.HostOutput':
        return 'c2c'
    if name.startswith('MXM.') and name.endswith(('.Load','.Dequant')):
        return 'mxm_load_or_dequant'
    if name.startswith(('VXM.','MXM.')):
        raise ValueError(f'Unexpected compute unit {name}')


def audit(folder, output):
    summary=json.loads((folder/'summary.json').read_bytes())
    usage=json.loads((folder/'fu_utilization.json').read_bytes())
    assert summary['status']=='passed'
    length=summary['timing']['trace_end_exclusive']
    masks={name:np.zeros(length,np.uint8) for name in [*UNITS,'session',*CATEGORIES[1:8]]}
    source=folder/'runtime.pipeline.csv'
    horizon=0
    with source.open(newline='',encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            a,b,n,step,outer,pitch,skip=(int(row[k]) for k in
                ('start','end','inner_count','inner_interval','outer_count','outer_interval','skip_first'))
            horizon=max(horizon,b+(n-1)*step+(outer-1)*pitch)
            k=bucket(row['resource'],row['detail'])
            if k:
                mark(masks[k],a,b,n,step,outer,pitch,skip)
    assert horizon==length
    busy=np.bitwise_or.reduce([masks[k] for k in UNITS],axis=0)
    primary=np.zeros(length,np.uint8)
    bits=np.zeros(length,np.uint16)
    for i,name in enumerate(CATEGORIES[1:8],1):
        bits|=masks[name].astype(np.uint16)<<(i-1)
        primary[masks[name]!=0]=i
    primary[masks['session']==0]=8
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    with gzip.open(output/'idle_intervals.csv.gz','wt',newline='',compresslevel=1) as compressed, (output/'longest.csv').open('w',newline='') as longest:
        detail=csv.writer(compressed)
        detail.writerow(['stage','gap_start','gap_end_exclusive','start','end_exclusive','cycles','primary_evidence','concurrent_evidence_bits'])
        top=csv.writer(longest)
        top.writerow(['stage','start','end_exclusive','cycles','primary_evidence'])
        stop=0
        for name,(start,end) in summary.get('stage_intervals',{'program':(0,length)}).items():
            assert start==stop
            stats=usage['stages'][name] if 'stage_intervals' in summary else usage
            ready=start+stats['period_cycles']
            assert start<ready<=end and not busy[ready:end].any()
            for k in UNITS:
                assert int(masks[k][start:ready].sum())==stats['active'][k],(source,name,k)
            primary[ready:end]=9
            idle=busy[start:ready]==0
            counts=np.bincount(primary[start:ready][idle],minlength=len(CATEGORIES))
            evidence=(bits[start:end].astype(np.uint32)<<4)|primary[start:end]
            ranked=[]
            for lo,hi in ((start,ready),(ready,end)):
                if lo==hi:continue
                for x,y in spans(busy[lo:hi]):
                    a,b=lo+int(x),lo+int(y)
                    if busy[a]:continue
                    if lo==start:
                        ranked.append((b-a,a,b,CATEGORIES[np.bincount(primary[a:b]).argmax()]))
                    for x1,y1 in spans(evidence[a-start:b-start]):
                        i,j=a+int(x1),a+int(y1)
                        detail.writerow([name,a,b,i,j,j-i,CATEGORIES[primary[i]],bits[i]])
            for n,a,b,label in sorted(ranked,reverse=True)[:20]:
                top.writerow([name,a,b,n,label])
            records.append(dict(stage=name,start=start,output_ready=ready,end=end,cold=ready-start,
                busy=int((~idle).sum()),idle=int(idle.sum()),gaps=len(ranked),readback=end-ready,
                mxm=stats['mxm'],vxm=stats['vxm'],by_evidence=dict(zip(CATEGORIES,map(int,counts)))))
            stop=end
    assert stop==length
    (output/'audit.json').write_text(json.dumps(dict(source=str(source.resolve()),interval='[start,end)',
        evidence_bits=CATEGORIES[1:8],mxm_compute_units=2,vxm_chain_slots=8,stages=records),indent=2))


def annotate(folder, output):
    """Retain the real hardware events; append one derived viewer bar per idle interval."""
    report=json.loads((folder/'audit.json').read_bytes())
    source=Path(report['source'])
    if output.resolve()==source.resolve():
        raise ValueError('Choose a separate CSV for the derived viewer lanes')
    stages={stage['stage']:stage for stage in report['stages']}
    shutil.copyfile(source,output)
    with gzip.open(folder/'idle_intervals.csv.gz','rt',newline='') as intervals, output.open('a',newline='') as dest:
        writer=csv.writer(dest)
        key=lambda row:(row['stage'],int(row['gap_start']),int(row['gap_end_exclusive']))
        for (name,start,end),events in groupby(csv.DictReader(intervals),key):
            counts={}
            for event in events:
                label=event['primary_evidence']
                counts[label]=counts.get(label,0)+int(event['cycles'])
            if sum(counts.values())!=end-start:
                raise ValueError(f'Incomplete idle interval at cycle {start}')
            lane='Audit.DiagnosticReadback' if start>=stages[name]['output_ready'] else 'Audit.BothIdle'
            detail=' '.join(f'{label}={n}' for label,n in counts.items())
            writer.writerow([start,end,lane,f'{name} {detail}','single',1,0,0,1,0,0,0,'none',0])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--viewer-overlay',action='store_true',help='append two derived lanes to a copy of the hardware trace')
    args=cli.parse_args()
    if args.viewer_overlay:
        annotate(args.folder,args.output)
    else:
        audit(args.folder,args.output)

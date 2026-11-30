"""Index actual interval-labelled C2C and compute images by physical ICU.

The native exporter decodes the images. Equal CSVs and associated physical
iMEM bytes share a directory across loads; the index retains every load.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def export_series(root, exporter, *, complete=True):
    root=Path(root).resolve()
    exporter=Path(exporter).resolve()
    images=root/'images'
    output=root/'runtime_icu_programs'
    output.mkdir(exist_ok=True)
    with (images/'index.csv').open(newline='') as stream:
        groups=[(name,list(entries)) for name,entries in
                itertools.groupby(csv.DictReader(stream),key=lambda item:item['stage'])]
    cache_file=output/'image_index.json'
    catalog=json.loads(cache_file.read_text()) if cache_file.exists() else {}
    tool_hash=hashlib.sha256(exporter.read_bytes()).hexdigest()
    records=[]
    with tempfile.TemporaryDirectory(prefix='icu-export-',dir=output) as temp:
        work=Path(temp)
        ingress=work/'pre_execution'
        ingress.mkdir()
        decoded=work/'queues'
        for name,items in groups:
            if len(items)!=2:
                if not complete and len(items)==1 and name==groups[-1][0]:
                    break
                raise ValueError(f'Incomplete ingress/compute image pair for {name}')
            dma,compute=items
            if dma['image']!=name+'.dma.ftlpu' or compute['image']!=name+'.ftlpu' or dma['end']!=compute['start']:
                raise ValueError(f'Invalid exposure interval for {name}')
            data=(images/dma['image']).read_bytes()
            program=images/compute['image']
            hashes=[tool_hash,hashlib.sha256(data).hexdigest(),hashlib.sha256(program.read_bytes()).hexdigest()]
            previous=catalog.get(name,{})
            if previous.get('hashes')==hashes and all((output/r['file']).is_file() for r in previous['queues']):
                rows=previous['queues']
            else:
                (ingress/'pre_execution_0.ftlpu').write_bytes(data)
                subprocess.run([exporter,program,decoded,'--pre-execution-dir',ingress],
                               stdout=subprocess.DEVNULL,check=True)
                rows=[]
                with (decoded/'index.csv').open(newline='') as stream:
                    for row in csv.DictReader(stream):
                        if row['active']!='1':
                            continue
                        filename=row['file']
                        # The CSV may reference its accompanying packed iMEM images.
                        files=sorted(decoded.glob(filename+'*'))
                        identity=hashlib.sha256()
                        for file in files:
                            identity.update(file.name.encode()+b'\0')
                            identity.update(hashlib.sha256(file.read_bytes()).digest())
                        fingerprint=identity.hexdigest()
                        version=output/'q'/fingerprint[:24]
                        version.mkdir(parents=True,exist_ok=True)
                        marker=version/'sha256'
                        if marker.exists() and marker.read_text()!=fingerprint:
                            raise ValueError('Conflicting ICU queue directory')
                        marker.write_text(fingerprint)
                        for file in files:
                            if not (version/file.name).exists():
                                shutil.copyfile(file,version/file.name)
                        row['file']=(version/filename).relative_to(output).as_posix()
                        rows.append(row)
                catalog[name]={'hashes':hashes,'queues':rows}
            for row in rows:
                records.append({'stage':name,'ingress_start':dma['start'],'compute_image_start':compute['start'],
                                'physical_end_exclusive':compute['end'],**row})
    if not records:
        raise ValueError('No completed device images to export')
    with (output/'index.new.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output/'index.new.csv').replace(output/'index.csv')
    cache_file.with_suffix('.new.json').write_text(json.dumps(catalog,separators=(',',':')))
    cache_file.with_suffix('.new.json').replace(cache_file)
    return len(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result',type=Path)
    p.add_argument('exporter',type=Path)
    p.add_argument('--partial',action='store_true',help='Export completed stages while the device is still running')
    a=p.parse_args()
    print('Indexed active physical ICU loads:',export_series(a.result,a.exporter,complete=not a.partial))

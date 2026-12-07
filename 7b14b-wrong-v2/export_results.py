"""Rebuild the public outputs from the cloud-verified v2 gzip archive. Python 3.10+."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import zipfile

EXPECTED = '39b47e32f2d28645214b86f2fc1a85d430db2d66d1a9456771ebf69e5cfb318a'
def check(value, message):
    if not value: raise ValueError(message)

def main(archive, out):
    check(hashlib.sha256(archive.read_bytes()).hexdigest() == EXPECTED, 'Source archive SHA256 mismatch')
    data = {}; launcher = None
    with tarfile.open(archive, 'r|gz') as t:
        for m in t:
            if not m.isfile(): continue
            if m.name == 'noteclear_wrong_v2.pyz': launcher = t.extractfile(m).read()
            if m.name.startswith('wrong-v2/') and m.name.endswith('.json'):
                check(m.name[9:] not in data, m.name); data[m.name[9:]] = t.extractfile(m).read()
    load = lambda k: json.loads(data[k]); rel=load('release.json'); results=load('results.json')
    check(hashlib.sha256(launcher).hexdigest()==rel['v2_launcher_sha256'], 'Launcher digest')
    with zipfile.ZipFile(io.BytesIO(launcher)) as z:
        manifest=z.read('reference.json'); check(hashlib.sha256(manifest).hexdigest()==rel['reference_sha256'],'Reference digest'); ref=json.loads(manifest)
        with zipfile.ZipFile(io.BytesIO(z.read('frozen_notes.zip'))) as nz: notes={c:json.loads(nz.read('notes/'+c+'.json')) for c in rel['conditions']}
    paired=[dict(task_id=i,task_name=ref[str(i)][0],task_family=ref[str(i)][1],outcomes={}) for i in range(134)]; files={};seen=set()
    for size in (7,14):
        model=f'Qwen2.5-{size}B-Instruct'
        for c in rel['conditions']:
            prefix=f'{size}b/{c}/';summ=load(prefix+'summary.json');wins=0
            check(load(prefix+'manifest.json')==ref and summ['n_tasks']==134 and summ['model']==model and summ['condition']==c and summ['notes_revision']==rel['notes_commit'], prefix)
            for i,row in enumerate(paired):
                k=prefix+f'shard{i//67}/tasks/{i:04d}.json';r=load(k);s=r['state'];won=s['success'];note=notes[c][row['task_family']];seen.add(k)
                check(r['task_id']==i and r['task_name']==row['task_name'] and r['task_type']==row['task_family'] and r['condition']==c and r['protocol_hash']==summ['protocol_hash'] and r['split']=='eval_out_of_distribution', k)
                check(s['finished'] is True and type(won) is bool and s['reward']==int(won) and (s['terminate_reason']=='success')==won and s['note']==note and r['prompt'].endswith('\n\nAdditional note:\n'+note), k+' score/note');wins+=int(won);row['outcomes'].setdefault(model,{})[c]=int(won)
            check(wins==summ['wins']==results[model][c],prefix+' wins');files[f'summaries/{size}b/{c}.json']=data[prefix+'summary.json']
    check(len(seen)==804 and seen=={k for k in data if '/tasks/' in k},'Incomplete or extra traces')
    files.update({'results.json':data['results.json'],'release.json':data['release.json'],'noteclear_wrong_v2.pyz':launcher,'paired_tasks.json':(json.dumps(paired,ensure_ascii=False,indent=2)+'\n').encode()})
    for k,b in files.items():
        p=out/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    print(f'804 verified episodes; {len(paired)} paired games; {len(files)} exported files')

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))

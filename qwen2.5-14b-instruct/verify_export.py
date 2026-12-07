"""Rebuild 14B results and 7B -> 14B matched comparisons from the two private archives.
Python 3.10+, standard library; no archive code is executed and no tar paths extracted.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import zipfile
from collections import Counter
from itertools import combinations
from math import isclose
from pathlib import Path, PurePosixPath

C = ['no-note'] + [f'{s}-{v}' for s in ('ambiguous','operational','over-specific') for v in ('correct','wrong')]
F = {'pick_and_place','look_at_obj','pick_heat_then_place','pick_cool_then_place','pick_clean_then_place','pick_two_obj'}
BASE = 'ec7416174a0052cde9afb7df5d68a5907f916fb5'
PYZ = '5be49186710c7fbfa8f832fc22b35de756c6c0a7401d2708a81736e7cdf73038'
CFG = 'configs/alfworld_qwen2.5_7b.yaml'
SPLIT = 'eval_out_of_distribution'

def req(test, message):
    if not test: raise ValueError(message)

def sha(b): return hashlib.sha256(b).hexdigest()

def load(path, size):
    prefix = f'memorynote-runs/formal-{size}b-v1/'
    seen, meta, side, games, infra = set(), {}, {}, {}, []
    with tarfile.open(path,'r|*') as archive:
        for m in archive:
            n = m.name
            req(n not in seen, 'duplicate: '+n); seen.add(n)
            if not m.isfile(): continue
            if n.startswith(prefix):
                k=n[len(prefix):]
                if '/infra_errors/' in k: infra.append(k); continue
                if not k.endswith('.json'): continue
                req(m.size < 2_000_000,n); b=archive.extractfile(m).read()
                if '/tasks/' not in k: meta[k]=b; continue
                r=json.loads(b); st=r['state']; h=st['history']; y=st['success']; steps=st['steps']; i=r['task_id']; c=r['condition']; f=r['task_type']; reason=st['terminate_reason']
                req(type(i) is int and 0<=i<134 and c in C and f in F and k==f'{c}/shard{i//67}/tasks/{i:04}.json' and (c,i) not in games,k)
                req(type(y) is bool and st['finished'] is True and st['reward']==int(y) and (reason=='success')==y and reason in ('success','max_steps','max_bad_steps','env_terminated') and r['split']==SPLIT,k+' score')
                req(type(steps) is int and 1<=steps<=30 and (reason!='max_steps' or steps==30) and len(st['actions'])+st['parse_errors']==steps and 0<=st['invalid_actions']<=len(st['actions']),k+' accounting')
                req(len(h)==1+2*steps and h[0]['content']==r['prompt'] and all(e['role']==('assistant' if j%2 else 'user') for j,e in enumerate(h)),k+' history')
                games[c,i]=(r['task_name'],f,int(y),steps,st['parse_errors'],st['invalid_actions'],reason,r['protocol_hash'],r['prompt'],st['note'])
            elif size==14:
                target=('base.pyz' if n=='noteclear_formal_v1.pyz' else 'run_14b.py' if re.fullmatch(r'noteclear-14b-runner\.[^/]+/harness/run_14b\.py',n) else CFG if re.fullmatch(r'noteclear-14b-runner\.[^/]+/harness/configs/alfworld_qwen2\.5_7b\.yaml',n) else None)
                if target:
                    req(target not in side and m.size<2_000_000,n); side[target]=archive.extractfile(m).read()
    req(len(games)==938, 'trace count');return meta,side,games,len(infra)

def coverage(meta, games, size, side, assets):
    get=lambda k:json.loads(meta[k]); rel=get('release.json'); model=f'Qwen2.5-{size}B-Instruct'; man=get('no-note/manifest.json'); digest=hashlib.sha256()
    req(rel['base']==BASE and set(man)=={str(i) for i in range(134)} and len({v[0] for v in man.values()})==134,'release or manifest')
    ordered=[('run_14b.py',side['run_14b.py'])] if size==14 else [('formal_run.py', assets['formal_run.py'])]
    for folder in ('alfworld_eval','configs','prompts','notes'):
        for k in sorted(k for k in assets if str(PurePosixPath(k).parent)==folder): ordered.append((PurePosixPath(k).name,side[CFG] if size==14 and k==CFG else assets[k]))
    for name,b in ordered: digest.update(name.encode()+b'\0'+hashlib.sha256(b).digest())
    req(digest.hexdigest()==rel['bundle'],'release fingerprint mismatch '+model)
    codes={PurePosixPath(k).name:sha(b) for k,b in assets.items() if k.startswith('alfworld_eval/') and k.endswith('.py')}; inst=assets['prompts/alfworld_inst.txt'].decode().replace('\r\n','\n'); examples=json.loads(assets['prompts/alfworld_icl.json']); sums=[]; fams=[]; sigs=set()
    def stats(rs):
        return dict(n=len(rs),wins=sum(r[2] for r in rs),steps=sum(r[3] for r in rs),parse_errors=sum(r[4] for r in rs),invalid_actions=sum(r[5] for r in rs))
    def verify_summary(s,rs):
        a=stats(rs); n=a['n']; req(s['model']==model and s['split']=='test' and s['alfworld_split']==SPLIT and s['n_tasks']==n and isclose(s['success_rate'],a['wins']/n) and isclose(s['avg_reward'],a['wins']/n) and isclose(s['avg_steps'],a['steps']/n) and s['terminate_reasons']==dict(Counter(r[6] for r in rs)),'summary mismatch '+model)
        for f in {r[1] for r in rs}:
            b=stats([r for r in rs if r[1]==f]); orig=s['by_task_type'][f]; req(all(orig[k]==b[src] for k,src in [('n','n'),('success','wins'),('parse_errors','parse_errors'),('invalid_actions','invalid_actions')]) and isclose(orig['success_rate'],b['wins']/b['n']),'family counts '+f)
    for c in C:
        s=get(c+'/summary.json'); sig=s['protocol_hash']; sigs.add(sig); notes={} if c=='no-note' else json.loads(assets['notes/'+c+'.json']); req((c=='no-note' or set(notes)==F) and get(c+'/manifest.json')==man and s['condition']==c and s['upstream']==BASE,'manifest/condition '+c)
        for sh in (0,1):
            p=f'{c}/shard{sh}/'; ss=get(p+f'summary_shard{sh}.json'); cfg=ss['config']; m=cfg['model']; run=cfg['run']; env=cfg['env']; prompt=cfg['prompt']; mode='none' if not notes else 'query'
            req(s['protocol_configs'][sh]==cfg and get(p+'protocol.json')==dict(protocol_hash=sig,num_shards=2,shard_index=sh),'shard protocol '+p)
            req(m['name']==model and m['api_base']==f'http://127.0.0.1:{8014 if size==14 else 8000+sh}/v1' and (m['temperature'],m['seed'],m['max_tokens'],env['split'],env['max_steps'],prompt['icl_num'],prompt['parser'])==(0,0,512,'test',30,1,'lenient') and (run['note_mode'],run['num_shards'],run['shard_index'],run['save_history'],run['limit'],run['limit_per_type'])==(mode,2,sh,True,None,None),'configuration '+p)
            protocol=dict(schema='won-v1',code=codes,model={k:v for k,v in m.items() if k!='api_base'},env=env,prompt=prompt,note_mode=mode,notes=notes,history=True,instruction=inst,examples=examples)
            req(sha(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode())==sig,'independent protocol hash '+p)
            rr=[]
            for i in range(67*sh,67*(sh+1)):
                r=games[c,i]; rr.append(r); note=notes.get(r[1]); base=games['no-note',i][8]
                req(list(r[:2])==man[str(i)] and r[7]==sig and r[9]==note and r[8]==base+('' if note is None else '\n\nAdditional note:\n'+note),'task identity / injection '+p+str(i))
            verify_summary(ss,rr)
        rs=[games[c,i] for i in range(134)]; a=stats(rs); verify_summary(s,rs);req(s['wins']==a['wins'] and set(s['by_task_type'])==F,'wins '+c); sums.append(dict(condition=c,**a,success_rate=a['wins']/134,mean_steps=a['steps']/134))
        for f in sorted(F):
            b=stats([r for r in rs if r[1]==f]); fams.append(dict(condition=c,task_family=f,**b,success_rate=b['wins']/b['n']))
    req(len(sigs)==7,'distinct protocols');return sums,fams,rel,man

def flips(pairs):
    t=Counter(pairs);return dict(n=sum(t.values()),both_fail=t[0,0],gain=t[0,1],loss=t[1,0],both_win=t[1,1],net_wins=t[0,1]-t[1,0])

def savejson(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def build(a14,a7,out,material=None):
    m14,side,y,err14=load(a14,14);m7,_,x,err7=load(a7,7)
    req(sha(side['base.pyz'])==PYZ,'base pyz sha256');z=zipfile.ZipFile(io.BytesIO(side['base.pyz']));assets={n[8:]:z.read(n) for n in z.namelist() if n.startswith('harness/') and not n.endswith('/')}
    summary,families,release,manifest=coverage(m14,y,14,side,assets);_,_,release7,man7=coverage(m7,x,7,side,assets);req(manifest==man7,'cross-model manifest');req(all(y[k][8]==x[k][8] for k in y),'cross-model prompt difference')
    paired=[dict(task_id=i,task_name=manifest[str(i)][0],task_family=manifest[str(i)][1],**{c:y[c,i][2] for c in C}) for i in range(134)]
    within=[dict(reference=a,comparison=b,**flips((y[a,i][2],y[b,i][2]) for i in range(134))) for a,b in combinations(C,2)]
    detail=[dict(condition=c,task_id=i,task_name=x[c,i][0],task_family=x[c,i][1],win_7b=x[c,i][2],win_14b=y[c,i][2],delta=y[c,i][2]-x[c,i][2]) for c in C for i in range(134)]
    def cross(c,rows):
        return dict(condition=c,wins_7b=sum(r['win_7b'] for r in rows),wins_14b=sum(r['win_14b'] for r in rows),**flips((r['win_7b'],r['win_14b']) for r in rows))
    comp=[cross(c,[r for r in detail if r['condition']==c]) for c in C]; byfam=[dict(task_family=f,**cross(c,[r for r in detail if r['condition']==c and r['task_family']==f])) for c in C for f in sorted(F)]
    audit=dict(archive_sha256=sha(a14.read_bytes()),reference_7b_archive_sha256=sha(a7.read_bytes()),base_pyz_sha256=PYZ,run_14b_py_sha256=sha(side['run_14b.py']),config_sha256=sha(side[CFG]),release=release,release_7b=release7,n_conditions=7,n_distinct_games=134,n_scored_traces=938,n_distinct_families=6,n_shards_per_condition=2,n_tasks_per_shard=67,archived_infra_error_records=err14,reference_7b_archived_infra_error_records=err7,verified_note_injections=804,reference_7b_scored_traces=938,verified_identical_cross_model_initial_prompts=938,recomputed_shard_protocol_hashes_per_model=14,release_fingerprints_recomputed=True,note_following='not annotated')
    out.mkdir(parents=True,exist_ok=True); (out/'summaries').mkdir(exist_ok=True); (out/'runner'/'configs').mkdir(parents=True,exist_ok=True)
    for c in C:(out/'summaries'/(c+'.json')).write_bytes(m14[c+'/summary.json'])
    for name,rows in [('paired_tasks',paired),('condition_summary',summary),('family_summary',families),('paired_flips',within),('cross_model_tasks',detail),('cross_model_flips',comp),('cross_model_family_flips',byfam)]:
        with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
    for k in ('run_14b.py',CFG):(out/'runner'/k).write_bytes(side[k])
    (out/'runner'/'noteclear_formal_v1.pyz').write_bytes(side['base.pyz']);(out/'runner'/'reference_7b_manifest.json').write_bytes(m7['no-note/manifest.json']);savejson(out/'audit.json',audit)
    if material: savejson(material,dict(summary=summary,paired=paired,families=families,flips=within,cross=comp,cross_family=byfam,detail=detail,audit=audit))
    return comp,byfam

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive14',type=Path);p.add_argument('archive7',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--material',type=Path);a=p.parse_args();comp,byfam=build(a.archive14,a.archive7,a.out,a.material);print(json.dumps({'cross_model':comp,'over_specific_wrong_by_family':[r for r in byfam if r['condition']=='over-specific-wrong']},indent=2))

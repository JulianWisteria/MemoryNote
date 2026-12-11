"""Audit an original NoteClarity tar.gz and rebuild the public CSV/JSON artifacts.
Python 3.10+, standard library. Never unpacks tar paths. No network or GPU.
Usage: python verify_export.py noteclear-7b-results.tar.gz --runner noteclear_formal_v1.pyz --out new_directory
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import isclose
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile

CONDS = ['no-note'] + [f'{k}-{v}' for k in ['ambiguous','operational','over-specific'] for v in ['correct','wrong']]
PREFIX = 'memorynote-runs/formal-7b-v1/'

def need(value, msg):
    if not value: raise ValueError(msg)

def dump_json(p,v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def write_csv(p, fields, rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def audit(archive,runner,out):
    raw={}; errors=[]; seen=set()
    with tarfile.open(archive,'r|gz') as tar:
        for m in tar:
            need(m.name not in seen,'Duplicate archive member: '+m.name);seen.add(m.name)
            if not m.isfile() or not m.name.startswith(PREFIX):continue
            name=m.name[len(PREFIX):]
            if '/infra_errors/' in name:errors.append(name)
            if not name.endswith('.json') or '/infra_errors/' in name:continue
            need(m.size<3_000_000,'Oversized JSON: '+name);raw[name]=tar.extractfile(m).read()
    get=lambda n:json.loads(raw[n]); release=get('release.json')
    with zipfile.ZipFile(runner) as z:
        files=[PurePosixPath(x) for x in z.namelist()]; freeze=sha256()
        for p in [PurePosixPath('harness/formal_run.py')]+[q for folder in ('alfworld_eval','configs','prompts','notes') for q in sorted(files) if q.parent==PurePosixPath('harness')/folder]:
            freeze.update(p.name.encode()+b'\0'+sha256(z.read(str(p))).digest())
        need(freeze.hexdigest()==release['bundle'],'Local executable does not match archived release')
        notes={c:json.loads(z.read('harness/notes/'+c+'.json')) for c in CONDS[1:]}
    manifests={c:get(c+'/manifest.json') for c in CONDS}; ids=set(range(134)); manifest=manifests['no-note']
    need(all(m==manifest for m in manifests.values()) and set(map(int,manifest))==ids and len({v[0] for v in manifest.values()})==134,'Unpaired task manifests')
    games=defaultdict(dict); summary_rows=[]; families=[]; modelconfigs=[]; shas=set()
    numbers=Counter(); prompts={}; group_ids={c:set() for c in CONDS}
    totals=Counter(); alltasks=[x for x in raw if '/tasks/' in x];need(len(alltasks)==938,'Expected 938 traces')
    for c in CONDS:
        s=get(c+'/summary.json');sig=s['protocol_hash'];shas.add(sig);stage=Counter(); fam=defaultdict(Counter); term=Counter()
        need(s['upstream']==release['base'] and s['condition']==c and s['model']=='Qwen2.5-7B-Instruct' and s['alfworld_split']=='eval_out_of_distribution','Bad condition metadata '+c)
        for shard in (0,1):
            folder=f'{c}/shard{shard}'; sh=get(folder+f'/summary_shard{shard}.json'); meta=get(folder+'/protocol.json'); cfg=sh['config']; subset=[]
            need(cfg==s['protocol_configs'][shard] and meta=={'protocol_hash':sig,'num_shards':2,'shard_index':shard},'Shard mismatch '+folder)
            need(cfg['model']['name']==s['model'] and cfg['model']['temperature']==0 and cfg['env']['max_steps']==30 and cfg['env']['split']=='test' and cfg['prompt']['icl_num']==1 and cfg['run']['note_mode']==('none' if c=='no-note' else 'query') and cfg['run']['num_shards']==2 and cfg['run']['shard_index']==shard,'Unexpected protocol '+folder)
            modelconfigs.append((cfg['model']['seed'],cfg['model']['max_tokens'],cfg['prompt']['parser'],cfg['env']['action_syntax']))
            for i in range(shard*67,(shard+1)*67):
                name=f'{folder}/tasks/{i:04d}.json';r=get(name);st=r['state'];f=r['task_type']; msg=f'{c}/{i}'; y=st['success'];k=st['steps']
                need(r['task_id']==i and r['condition']==c and r['split']==s['alfworld_split'] and [r['task_name'],f]==manifest[str(i)] and r['protocol_hash']==sig,'Trace mismatch '+msg)
                need(st['finished'] is True and type(y) is bool and st['reward']==int(y) and (st['terminate_reason']=='success')==y and st['terminate_reason'] in ('success','max_steps','max_bad_steps','env_terminated') and 1<=k<=30,'Invalid score '+msg)
                hist=st['history']; need(len(hist)==1+2*k and hist[0]['role']=='user' and hist[0]['content']==r['prompt'] and all(m['role']==('assistant' if n%2 else 'user') for n,m in enumerate(hist)),'Invalid history '+msg)
                need(len(st['actions'])+st['parse_errors']==k,'Invalid action/parse accounting '+msg)
                if c=='no-note':need(st['note'] is None,'Unexpected baseline note '+msg);prompts[i]=r['prompt']
                else:
                    note=notes[c][f]; need(st['note']==note and r['prompt']==prompts[i]+'\n\nAdditional note:\n'+note,'Note or paired base prompt mismatch '+msg)
                games[i][c]=int(y);group_ids[c].add(i);subset.append(int(y));term[st['terminate_reason']]+=1
                for group in (stage,fam[f]):
                    group.update({'n':1,'wins':int(y),'steps':k,'parse_errors':st['parse_errors'],'invalid_actions':st['invalid_actions']})
            need(sh['n_tasks']==67 and isclose(sh['success_rate'],sum(subset)/67) and isclose(sh['avg_reward'],sum(subset)/67),'Shard score mismatch '+folder)
        need(group_ids[c]==ids and s['n_tasks']==stage['n']==134 and s['wins']==stage['wins'] and isclose(s['success_rate'],s['wins']/134) and isclose(s['avg_reward'],s['success_rate']) and isclose(s['avg_steps'],stage['steps']/134) and s['terminate_reasons']==dict(term),'Summary mismatch '+c)
        need(set(fam)==set(s['by_task_type']) and len(fam)==6,'Family mismatch '+c)
        for f,stats in sorted(fam.items()):
            orig=s['by_task_type'][f];need((orig['n'],orig['success'],orig['parse_errors'],orig['invalid_actions'])==(stats['n'],stats['wins'],stats['parse_errors'],stats['invalid_actions']) and isclose(orig['success_rate'],stats['wins']/stats['n']),'Family totals '+c+'/'+f)
            families.append(dict(condition=c,task_family=f,**stats,success_rate=stats['wins']/stats['n']))
        summary_rows.append(dict(condition=c,**stage,success_rate=stage['wins']/134,mean_steps=stage['steps']/134));totals[c]=stage['wins']
    need(len(shas)==7 and len(set(modelconfigs))==1,'Unexpected version/parameter drift')
    pairs=[]
    for a,b in combinations(CONDS,2):
        ab=Counter((g[a],g[b]) for g in games.values());pairs.append(dict(reference=a,comparison=b,n=134,both_fail=ab[0,0],gain=ab[0,1],loss=ab[1,0],both_win=ab[1,1],net_wins=ab[0,1]-ab[1,0])); need(ab[0,1]-ab[1,0]==totals[b]-totals[a],'Net flip mismatch')
    paired=[dict(task_id=i,task_name=manifest[str(i)][0],task_family=manifest[str(i)][1],**games[i]) for i in sorted(ids)]
    audit_data={'archive_sha256':sha256(archive.read_bytes()).hexdigest(),'runner_pyz_sha256':sha256(runner.read_bytes()).hexdigest(),'release':release,'n_conditions':7,'n_distinct_games':134,'n_scored_traces':938,'n_distinct_families':6,'n_shards_per_condition':2,'n_tasks_per_shard':67,'archived_infra_error_records':len(errors),'verified_note_injections':804,'all_non_note_prompt_content_matches_same_game_baseline':True,'protocol_hash_from_runner_matches_release':True,'note_following':'not annotated','settings_verified':[list(t) for t in sorted(set(modelconfigs))],'settings_fields':['model_seed','max_tokens','action_parser','action_syntax']}
    out.mkdir(parents=True,exist_ok=True); (out/'summaries').mkdir(exist_ok=True)
    for c in CONDS: (out/'summaries'/(c+'.json')).write_bytes(raw[c+'/summary.json'])
    for filename,rows in [('paired_tasks',paired),('condition_summary',summary_rows),('family_summary',families),('paired_flips',pairs)]:write_csv(out/(filename+'.csv'),list(rows[0]),rows)
    dump_json(out/'audit.json',audit_data)
    print(json.dumps({'scores':dict(totals),'baseline_pairs':pairs[:6],'operational_correct_vs_wrong':next(p for p in pairs if p['reference']=='operational-correct' and p['comparison']=='operational-wrong'),'infra_errors_in_archive':len(errors)},indent=2))
    return {'summary':summary_rows,'paired':paired,'families':families,'flips':pairs,'audit':audit_data}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--runner',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();audit(args.archive,args.runner,args.out)

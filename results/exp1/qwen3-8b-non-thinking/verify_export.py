"""Audit the private Qwen3 run; rebuild public result tables (no inference, stdlib only).
Usage: see README.md. No code from archives is executed and no tar paths are extracted.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

CONDS = ['no-note']+[f'{x}-{y}' for x in ('ambiguous','operational','over-specific') for y in ('correct','wrong')]
IDS = range(134)
SEP = '\n\nAdditional note:\n'
INPUT = '93599d512f3cf6cd4d897086bb1f2ccd22cd185615e9535cf898b2c75079ba3b'
RUNNER = '7affe252bd4c1ad64b3947280aa60fe9c5803f469d9994f5005b7fd5932f5851'
REV = '7c11d3b76cd0c52d4b12dd38aab1e3aa5e1fd1c4'
MODE = {'chat_template_kwargs':{'enable_thinking':False}}

def require(check, why):
    if not check: raise ValueError(why)

def digest(b): return hashlib.sha256(b).hexdigest()
def blob(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def decode(b): return json.loads(b)
def table(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def write_csv(p, rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n');w.writeheader();w.writerows(rows)
def write_json(p, x): p.write_bytes((json.dumps(x,indent=2,ensure_ascii=False)+'\n').encode())

def placement(history):
    carried={}; events=[]
    for turn,obs in enumerate(history[2::2],1):
        line=obs['content']; take=re.fullmatch(r'Observation: You pick up the (.+? \d+) from the (.+? \d+)\.',line); put=re.fullmatch(r'Observation: You move the (.+? \d+) to the (.+? \d+)\.',line)
        if take: carried[take[1]]=(take[2],turn)
        if put:
            orig=carried.pop(put[1],None)
            if orig and orig[0]==put[2]: events.append([orig[1],turn,put[1],put[2]])
    return events

def four(a,b,items):
    count=Counter((a[i],b[i]) for i in items)
    return dict(both_fail=count[0,0],gain=count[0,1],loss=count[1,0],both_win=count[1,1],delta=count[0,1]-count[1,0])

def build(archive,runner,old_csv,old_wrong,out):
    require(not out.exists() or not any(out.iterdir()),'Output must be a fresh or empty directory')
    require(digest(archive.read_bytes())==INPUT and digest(runner.read_bytes())==RUNNER,'Input archive/launcher fingerprint mismatch')
    with zipfile.ZipFile(runner) as z:
        ref=decode(z.read('reference.json')); prior=decode(z.read('paired.json')); base=z.read('base.pyz'); rev=z.read('frozen_notes.zip')
    with zipfile.ZipFile(io.BytesIO(base)) as orig, zipfile.ZipFile(io.BytesIO(rev)) as new:
        nb={c:(new.read('notes/'+c+'.json') if c.endswith('-wrong') else orig.read('harness/notes/'+c+'.json')) for c in CONDS[1:]}
    notes={c:decode(n) for c,n in nb.items()};families=sorted({v[1] for v in ref.values()});require(set(ref)==set(prior)=={str(i) for i in IDS} and len(families)==6 and all(set(n)==set(families) for n in notes.values()),'Frozen reference coverage')
    old={c:{} for c in CONDS}
    for r in table(old_csv.read_bytes()):
        c=r['condition'];i=int(r['task_id']);require([r['task_name'],r['task_family']]==ref[str(i)],'Old table ID mismatch');
        if c=='no-note' or c.endswith('-correct'):
            require(i not in old[c],'Duplicate old score');old[c][i]=(int(r['win_7b']),int(r['win_14b']))
    for r in decode(old_wrong.read_bytes()):
        i=r['task_id'];require([r['task_name'],r['task_family']]==ref[str(i)],'Revised wrong table ID mismatch'); scores=r['outcomes']
        for c in CONDS:
            if c.endswith('-wrong'):
                require(i not in old[c],'Duplicate revised score');old[c][i]=tuple(scores['Qwen2.5-'+s+'B-Instruct'][c] for s in ('7','14'))
    require(all(set(d)==set(IDS) and all(v in (0,1) for pair in d.values() for v in pair) for d in old.values()),'Old score coverage')
    cr=[];fr=[];cross=[];scores={};returned={};place_ids=[i for i in IDS if ref[str(i)][1]=='pick_and_place'];require(len(place_ids)==24,'Placement n');saved={};hashes={};base_prompts={}
    with tarfile.open(archive,'r:*') as t:
        members=t.getnames();require(len(set(members))==len(members),'Duplicate archive members'); read=lambda n:t.extractfile(n).read(); js=lambda n:decode(read(n)); rel=js('release.json');mode=js('mode-check.json');res=js('results.json');pc=table(read('paired_placement24.csv'))
        require(rel['package']==RUNNER and all(mode['live_prompt_tokens'][str(p)]=={k:mode['expected'][k] for k in ('True','False')} for p in (8217,8218)) and mode['expected']['True']!=mode['expected']['False'],'Mode probes')
        require(not any('/infra_errors/' in n for n in members),'Archived infrastructure errors present')
        require({n for n in members if '/tasks/' in n and n.split('/')[0] in CONDS}=={f'{c}/shard{i//67}/tasks/{i:04d}.json' for c in CONDS for i in IDS},'Formal task set mismatch')
        dev=[n for n in members if n.startswith('dev-') and '/tasks/' in n];require(len(dev)==1 and js(dev[0])['split']=='eval_in_distribution','Dev exclusion')
        for c in CONDS:
            s=js(c+'/summary.json'); saved['summaries/'+c+'.json']=read(c+'/summary.json'); hashes[c]=s['protocol_hash']; scores[c]={};acc={f:Counter() for f in families};term=Counter();
            require(js(c+'/manifest.json')==ref and s['model']=='Qwen3-8B' and s['model_revision']==rel['revision'] and s['enable_thinking'] is False and s['wrong_notes_revision']==REV and s['condition']==c and s['n_tasks']==134 and s['alfworld_split']=='eval_out_of_distribution','Wrong condition, reference or model: '+c)
            for sh in (0,1):
                d=f'{c}/shard{sh}'; ss=js(f'{d}/summary_shard{sh}.json');cfg=s['protocol_configs'][sh];m=cfg['model'];require(ss['config']==cfg and ss['model']=='Qwen3-8B' and ss['n_tasks']==67 and js(d+'/protocol.json')==dict(protocol_hash=hashes[c],shard_index=sh,num_shards=2),'Shard '+d)
                require((m['name'],m['extra_body'],m['temperature'],m['max_tokens'],m['seed'])==('Qwen3-8B',MODE,0,512,0) and cfg['env']['split']=='test' and cfg['env']['max_steps']==30 and cfg['prompt']['icl_num']==1 and cfg['prompt']['parser']=='lenient' and cfg['run']['note_mode']==('none' if c=='no-note' else 'query'),'Protocol '+d)
                for i in range(67*sh,67*(sh+1)):
                    r=js(f'{d}/tasks/{i:04d}.json');key=str(i);name,fam=ref[key];st=r['state'];h=st['history'];w=st['success'];n=st['steps'];nt=None if c=='no-note' else notes[c][fam]
                    require((r['task_id'],r['task_name'],r['task_type'],r['condition'],r['protocol_hash'],r['split'])==(i,name,fam,c,hashes[c],'eval_out_of_distribution'),'Record identity')
                    require(type(w) is bool and st['finished'] is True and st['reward']==int(w) and (st['terminate_reason']=='success')==w and 1<=n<=30 and len(h)==1+2*n and len(st['actions'])+st['parse_errors']==n and h[0]=={'role':'user','content':r['prompt']} and st['note']==nt,'History/score '+name)
                    require(all(h[k]['role']==('assistant' if k%2 else 'user') for k in range(len(h))) and not any('<think>' in msg['content'] or '</think>' in msg['content'] for msg in h[1::2]),'Mode/turns')
                    if c=='no-note':base_prompts[i]=r['prompt'];require(digest(r['prompt'].encode())==prior[key]['prompt_sha'],'Historical initial prompt')
                    else:require(r['prompt']==base_prompts[i]+SEP+nt,'Incorrect injected prompt')
                    scores[c][i]=int(w); acc[fam].update(dict(n=1,wins=int(w),steps=n,parse_errors=st['parse_errors'],invalid_actions=st['invalid_actions']));term[st['terminate_reason']]+=1
                    if fam=='pick_and_place' and c in ('no-note','operational-wrong'):returned[c,i]=placement(h)
                    cross.append(dict(condition=c,task_id=i,task_name=name,task_family=fam,win_7b=old[c][i][0],win_14b=old[c][i][1],win_qwen3=int(w)))
                require(abs(ss['success_rate']-sum(scores[c][i] for i in range(67*sh,67*(sh+1)))/67)<1e-12,'Shard totals')
            for fam,a in acc.items():
                x=s['by_task_type'][fam];require((x['n'],x['success'],x['invalid_actions'],x['parse_errors'])==(a['n'],a['wins'],a['invalid_actions'],a['parse_errors']),'Family totals');fr.append(dict(condition=c,task_family=fam,**a,rate=a['wins']/a['n']))
            a=sum(acc.values(),Counter());require(a['wins']==s['wins']==res['wins_out_of_134'][c] and term==s['terminate_reasons'] and abs(a['wins']/134-s['success_rate'])<1e-12,'Condition totals');cr.append(dict(condition=c,n=134,qwen25_7b=sum(v[0] for v in old[c].values()),qwen25_14b=sum(v[1] for v in old[c].values()),qwen3_8b=a['wins'],qwen3_rate=a['wins']/134,steps=a['steps'],parse_errors=a['parse_errors'],invalid_actions=a['invalid_actions']))
        require(len(pc)==24 and {int(r['task_id']) for r in pc}==set(place_ids),'Placement ID alignment');
        for r in pc:
            i=int(r['task_id']); key=str(i); require(r['task_name']==ref[key][0] and [int(r['7b_wrong']),int(r['14b_wrong'])]==prior[key]['old'],'Historical placement alignment')
            for c in ('no-note','operational-wrong'):
                ev=returned[c,i];require(json.loads(r[c+'_events'])==ev and int(r[c])==bool(ev) and int(r[c+'_won'])==scores[c][i],'Placement event mismatch')
        require({k:sum(int(r[k]) for r in pc) for k in ('7b_wrong','14b_wrong','no-note','operational-wrong')}==res['confirmed_returns_out_of_24'],'Placement total mismatch');
        for n in ('paired_placement24.csv','mode-check.json','release.json','results.json'):saved[n]=read(n)
    flips=[dict(reference=a,comparison=b,n=134,**four(scores[a],scores[b],IDS)) for a,b in itertools.combinations(CONDS,2)];af=[]
    for i in IDS:
        a=scores['ambiguous-correct'][i];b=scores['ambiguous-wrong'][i]
        if a!=b:af.append(dict(task_id=i,task_name=ref[str(i)][0],task_family=ref[str(i)][1],correct_win=a,wrong_win=b))
    out.mkdir(exist_ok=True,parents=True);(out/'summaries').mkdir(exist_ok=True)
    for n,b in saved.items():(out/n).write_bytes(b)
    write_csv(out/'condition_summary.csv',cr);write_csv(out/'family_summary.csv',fr);write_csv(out/'cross_model_tasks.csv',cross);write_csv(out/'paired_flips.csv',flips);write_csv(out/'ambiguous_flips.csv',af);write_csv(out/'paired_tasks.csv',[dict(task_id=i,task_name=ref[str(i)][0],task_family=ref[str(i)][1],**{c:scores[c][i] for c in CONDS}) for i in IDS]);write_json(out/'audit.json',dict(archive_sha256=INPUT,runner_sha256=RUNNER,checkpoint=rel['revision'],formal_records=938,distinct_games=134,shards=14,dev_records_excluded=len(dev),historical_no_note_prompts_verified=134,note_injections_verified=804,exact_three_model_game_condition_matches=len(cross),placement_pairs_recomputed=24,archived_infrastructure_error_files=0,protocol_hashes=hashes,wrong_note_commit=REV,note_git_blob_lf={c:blob(v.replace(b'\r\n',b'\n')) for c,v in nb.items()},historical_comparison_inputs_sha256=[digest(old_csv.read_bytes()),digest(old_wrong.read_bytes())]));print('Verified: 938 formal episodes; 804 injected prompts; 134 historical initial prompts; 24 placement pairs.');print(res);print('Ambiguous only wrong/correct:',sum(r['wrong_win'] for r in af),sum(r['correct_win'] for r in af))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--runner',type=Path,default=Path(__file__).resolve().parent/'runner/noteclear_qwen3_nt.pyz');p.add_argument('--old-csv',type=Path,default=Path(__file__).resolve().parent.parent/'qwen2.5-14b-instruct/cross_model_tasks.csv');p.add_argument('--old-wrong',type=Path,default=Path(__file__).resolve().parent.parent/'7b14b-wrong-v1.2/paired_tasks.json');p.add_argument('--out',type=Path,required=True);args=p.parse_args();build(args.archive,args.runner,args.old_csv,args.old_wrong,args.out)

"""Production launcher for the two-4090 host. Default: one full no-note baseline.
Use --matrix to resume the same baseline and then run the six frozen note conditions.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from alfworld_eval.config import load_config
from alfworld_eval.integrity import atomic_json, validate_records
from alfworld_eval.prompting import TASK_TYPES
from alfworld_eval.runner import _load_records, summarize
from alfworld_eval.tasks import shard_bounds

ROOT = Path(__file__).resolve().parent
NOTES = ROOT / 'notes' if (ROOT / 'notes').is_dir() else ROOT.parents[1] / 'notes'
SHARED = Path('/root/shared-nvme')
DATA = SHARED / 'alfworld-data'
OUT = SHARED / 'memorynote-runs/formal-14b-v1'
WEIGHTS = SHARED / 'models/Qwen2.5-14B-Instruct'
MODEL = 'Qwen2.5-14B-Instruct'
SERVE = '/root/memorynotes-env/bin/vllm'
CONDITIONS = ['no-note'] + [c + '-' + v for c in ('ambiguous','operational','over-specific') for v in ('correct','wrong')]


def read_notes(conditions):
    values = {'no-note': {}}
    for condition in conditions:
        if condition == 'no-note':
            continue
        table = json.loads((NOTES / (condition+'.json')).read_text(encoding='utf-8'))
        if set(table) != set(TASK_TYPES) or not all(isinstance(v,str) and v.strip() for v in table.values()):
            raise ValueError(f'Expected six nonempty family notes: {condition}')
        values[condition] = table
    return values


def stop_proc(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()


def ready(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=4) as r:
            models = json.load(r)['data']
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return False
        raise
    except (TimeoutError, urllib.error.URLError) as exc:
        if isinstance(exc, TimeoutError) or isinstance(getattr(exc,'reason',None), (TimeoutError,ConnectionRefusedError)):
            return False
        raise
    if not any(m.get('id') == MODEL and (not str(m.get('root','')).startswith('/') or Path(m['root']) == WEIGHTS) for m in models):
        raise RuntimeError(f'Unexpected model on :{port}; will not reuse or stop that service')
    return True


def ensure_server(gpu, stack):
    port = 8000 + gpu
    if ready(port):
        print(f'GPU {gpu}: reusing :{port}', flush=True)
        return
    # Refuse to start a second service on a port already owned by a process.
    with socket.socket() as sock:
        sock.settimeout(1)
        occupied = sock.connect_ex(('127.0.0.1',port)) == 0
    proc = None
    log = OUT / f'server-{port}.log'
    if not occupied:
        stream = stack.enter_context(log.open('a',encoding='utf-8'))
        proc = subprocess.Popen([SERVE,'serve',str(WEIGHTS),'--served-model-name',MODEL,'--host','127.0.0.1','--port',str(port),'--dtype','bfloat16','--max-model-len','8192','--max-num-seqs','4','--gpu-memory-utilization','0.85'], env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=stream,stderr=subprocess.STDOUT)
        stack.callback(stop_proc,proc)
    print(f'Waiting for GPU {gpu} :{port} ...', flush=True)
    deadline = time.monotonic()+600
    while time.monotonic()<deadline:
        if proc and proc.poll() is not None:
            raise RuntimeError(f'Server exited ({proc.returncode}); see {log}')
        if ready(port):
            return
        time.sleep(2)
    raise RuntimeError(f'Timed out waiting for :{port}; see {log}')


def merge(conditions_dir, condition, notes, baseline=None, n=134):
    records = []
    summaries = []
    for gpu in range(2):
        shard = conditions_dir / ('shard'+str(gpu))
        meta = json.loads((shard/'protocol.json').read_text(encoding='utf-8'))
        summ = json.loads((shard/f'summary_shard{gpu}.json').read_text(encoding='utf-8'))
        entries = _load_records(shard/'tasks')
        lo,hi = shard_bounds(n,2,gpu)
        if meta['num_shards'] != 2 or meta['shard_index'] != gpu or set(range(lo,hi)) != {r['task_id'] for r in entries} or summ['n_tasks'] != len(entries):
            raise ValueError(f'Shard identity/coverage mismatch: {shard}')
        for r in entries:
            note = notes.get(r['task_type'])
            if r.get('condition') != condition or r['protocol_hash'] != meta['protocol_hash'] or r['state']['note'] != note or (condition != 'no-note' and (not note or not r['prompt'].endswith('\n\nAdditional note:\n'+note))):
                raise ValueError(f'Condition, signature or actual prompt mismatch: {shard}/{r["task_id"]}')
        records.extend(entries); summaries.append(summ)
    ids = validate_records(records,'eval_out_of_distribution',expected=n)
    identity = {str(k):list(v) for k,v in ids.items()}
    if baseline is not None and identity != baseline:
        raise ValueError('Paired task identities differ from baseline; no summary published')
    cfg = load_config(ROOT/'configs/alfworld_qwen2.5_7b.yaml')
    cfg.run.note_mode = 'none' if condition == 'no-note' else 'query'
    cfg.run.notes_path = None if condition == 'no-note' else 'notes/'+condition+'.json'
    cfg.env.alfworld_data=str(DATA); cfg.run.output_dir=str(conditions_dir); cfg.run.num_shards=2
    result = summarize(records,cfg,'eval_out_of_distribution')
    result.pop('config')
    result.update(condition=condition, protocol_hash=records[0]['protocol_hash'], protocol_configs=[s['config'] for s in summaries], wins=sum(r['state']['success'] for r in records), upstream='ec7416174a0052cde9afb7df5d68a5907f916fb5', note_following='not applicable' if condition=='no-note' else 'pending annotation; see per-task note, actions and history')
    atomic_json(conditions_dir/'manifest.json',identity)
    atomic_json(conditions_dir/'summary.json',result)
    return result, identity


def run_condition(condition, notes, baseline, out=OUT):
    dest=out/condition
    dest.mkdir(parents=True,exist_ok=True)
    with contextlib.ExitStack() as stack:
        procs=[]
        for gpu in range(2):
            log=dest/f'worker-{gpu}.log'
            stream=stack.enter_context(log.open('a',encoding='utf-8'))
            args=[sys.executable,'-u','-m','alfworld_eval.cli','--split','test','--num-shards','2','--shard-index',str(gpu),'--output-dir',str(dest/f'shard{gpu}'),'--api-base',f'http://127.0.0.1:{8014}/v1']
            args.extend(['--note-mode','none'] if condition=='no-note' else ['--notes',str(NOTES/(condition+'.json')),'--note-mode','query'])
            p=subprocess.Popen(args,cwd=ROOT,env={**os.environ,'ALFWORLD_DATA':str(DATA)},stdout=stream,stderr=subprocess.STDOUT)
            procs.append((p,log)); stack.callback(stop_proc,p)
        while True:
            results=[(p.poll(),log) for p,log in procs]
            for status,log in results:
                if status not in (0,None):
                    raise RuntimeError(f'Worker exited {status}; see {log}')
            if all(status==0 for status,_ in results):
                break
            time.sleep(1)
    result, manifest=merge(dest,condition,notes,baseline)
    print(f"{condition}: {result['wins']}/{result['n_tasks']} ({result['success_rate']:.1%}) | {dest/'summary.json'}",flush=True)
    return manifest


def main():
    import fcntl
    if sys.argv[1:] not in ([],['--matrix']):
        raise SystemExit('Usage: run with no arguments for baseline, or --matrix for all seven conditions')
    conditions=CONDITIONS if sys.argv[1:] else ['no-note']
    notes=read_notes(conditions)
    OUT.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(143))
    with (OUT/'run.lock').open('a') as lock, contextlib.ExitStack() as stack:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A formal run already owns this output directory')
        freeze = hashlib.sha256()
        for p in [Path(__file__), *sorted((ROOT/'alfworld_eval').glob('*.py')), *sorted((ROOT/'configs').glob('*.yaml')), *sorted((ROOT/'prompts').glob('*')), *sorted(NOTES.glob('*.json'))]:
            if p.is_file():
                freeze.update(p.name.encode()+b'\0'+hashlib.sha256(p.read_bytes()).digest())
        release={'base':'ec7416174a0052cde9afb7df5d68a5907f916fb5','bundle':freeze.hexdigest()}
        marker=OUT/'release.json'
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))!=release:
            raise ValueError('The release is different from the frozen experiment; use a new output directory')
        if not marker.exists():
            atomic_json(marker,release)
        if not ready(8014): raise RuntimeError("14B service not ready on port 8014")
        baseline=json.loads(Path('/root/shared-nvme/memorynote-runs/formal-7b-v1/no-note/manifest.json').read_text())
        for condition in conditions:
            print(f'Starting {condition}: 134 held-out tasks | {OUT/condition}',flush=True)
            ids=run_condition(condition,notes[condition],baseline)
            if baseline is None:
                baseline=ids


if __name__=='__main__':
    main()

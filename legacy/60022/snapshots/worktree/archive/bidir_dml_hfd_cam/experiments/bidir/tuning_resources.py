"""Cross-controller dispatch: ten single-thread workers, at most three per GPU."""
import atexit
import fcntl
import json
import os
from pathlib import Path

from experiments.bidir.queue_dcm_loso import gpu_processes
from experiments.storage import RESULTS_ROOT

MAX_WORKERS=10
MODULES={'experiments.bidir.tune_fewshot_worker','experiments.bidir.launch_tuning_100'}
LOCK_PATH=RESULTS_ROOT/'bidir/tuning_resource_dispatch.lock'
REGISTRY_PATH=RESULTS_ROOT/'bidir/tuning_resource_controllers.json'
_held=None


def release():
    global _held
    if _held is not None:
        fcntl.flock(_held,fcntl.LOCK_UN);_held.close();_held=None


def acquire():
    global _held
    release();LOCK_PATH.parent.mkdir(parents=True,exist_ok=True)
    _held=LOCK_PATH.open('a');fcntl.flock(_held,fcntl.LOCK_EX)


def start_identity(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError,ProcessLookupError):return None


def registry():
    records=json.loads(REGISTRY_PATH.read_text()) if REGISTRY_PATH.exists() else {}
    return {pid:r for pid,r in records.items() if start_identity(int(pid))==r['start']}


def save_registry(records):
    tmp=REGISTRY_PATH.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(records,sort_keys=True));tmp.replace(REGISTRY_PATH)


def active_workers():
    # Read process command lines directly; include workers before CUDA registration.
    active={}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:parts=path.read_bytes().decode().split('\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError):continue
        if not MODULES.intersection(parts) or '--gpu' not in parts or '--folder' not in parts:continue
        active[int(path.parent.name)]={'gpu':int(parts[parts.index('--gpu')+1]),'folder':parts[parts.index('--folder')+1]}
    return active


def choose_gpu(devices,active,limit=3):
    counts={gpu:len(pids)+sum(w['gpu']==gpu and pid not in pids for pid,w in active.items()) for gpu,pids in devices.items()}
    eligible=[gpu for gpu,count in counts.items() if count<limit]
    return min(eligible,key=lambda gpu:(counts[gpu],gpu)) if eligible else None


def install(queue,cfg):
    acquire()
    try:
        records=registry();records[str(os.getpid())]={'root':cfg['output_root'],'start':start_identity(os.getpid())}
        save_registry(records)
    finally:release()
    original=queue.spawn

    def slots(run_cfg):
        acquire()
        try:
            active=active_workers();records=registry();save_registry(records)
            # Reserve some capacity for each live controller, then use ten slots
            # once the other experiment has finished. Each individual job is one CPU thread.
            local=sum(w['folder'].startswith(run_cfg['output_root']+'/') for w in active.values())
            local_limit=6 if len({r['root'] for r in records.values()})>1 else MAX_WORKERS
            if len(active)>=MAX_WORKERS or local>=local_limit:
                release();return []
            gpu=choose_gpu(gpu_processes(),active,run_cfg['gpu_process_limit'])
            if gpu is None:release();return []
            # Keep the shared lock until Popen completed, so two controllers
            # cannot claim the same unregistered process or global worker slot.
            return [gpu]
        except Exception:
            release();raise

    def spawn(folder,gpu,stop=None):
        try:return original(folder,gpu,stop)
        finally:release()

    queue.free_slots=slots;queue.spawn=spawn


atexit.register(release)

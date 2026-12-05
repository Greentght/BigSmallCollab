"""Preserve frozen training/report code and disclose the idle-reservation race."""
from experiments.bidir import queue_direct_fc_kd as queue  # Thread limits first.
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from experiments.bidir import direct_fc_kd_protocol as p
from experiments.bidir import report_direct_fc_kd as reporting
from experiments.storage import require_report_output

_original_audit=reporting.resource_audit
_original_markdown=reporting.write_markdown


def contention_audit():
    release=p.read(p.ROOT/'persistent_contention_release.json')
    snapshot=p.read(p.ROOT/'persistent_contention_snapshot.json')
    policy=p.read(p.ROOT/'persistent_resource_policy.json')
    launches=[json.loads(line) for line in (p.ROOT/'persistent_launches.jsonl').read_text().splitlines()]
    events=[json.loads(line) for line in (p.ROOT/'dispatch_events.jsonl').read_text().splitlines()]
    historical_code=subprocess.check_output(['git','show',release['resource_adapter_source_commit']+
        ':experiments/bidir/direct_fc_kd_persistent_resource.py'],cwd=p.f.ROOT)
    if (hashlib.sha256(historical_code).hexdigest()!=policy['code_sha256']
            or release['persistent_jobs_dispatched']!=0 or any(e.get('continuation',False) for e in events)
            or release['owned_workers_allowed_to_finish'] or release['unrelated_processes_modified']
            or {e['pid'] for e in launches}!=set(release['released_owned_idle_workers'])
            or release['peak_observed_registered_compute_pids']!=snapshot['shared_workers']):
        raise ValueError('Idle reservation release evidence differs')
    for launch in launches:
        path=p.ROOT/'workers'/(Path(launch['command'][-1]).stem+'_state.json')
        if path.exists():
            raise ValueError('Retired reservation claimed a training job')
    return dict(release=release,snapshot=snapshot,attempted_process_launches=len(launches),
        owned_training_jobs=0,auditor_sha256=p.f.sha(__file__),
        interpretation='Every actual job dispatch satisfies its observed four-worker gate. A separate idle-initialization race briefly exposed five registered compute PIDs; two owned idle reservations were released. Continuous external pending-worker counts were not observable.')


def resource_audit(frozen):
    result=_original_audit(frozen)
    result['idle_reservation_contention']=contention_audit()
    return result


def write_markdown(summary):
    _original_markdown(summary)
    note=summary['resources']['idle_reservation_contention']
    path=require_report_output(p.REPORT/'report.md')
    with path.open('a') as stream:
        stream.write('\nResource observation and correction: '+note['interpretation']+' '
            'No training job used the retired reservations, no baseline was rerun, '
            'and no unrelated process was read or changed beyond NVIDIA resource metadata. '
            'The registered-PID overlap is disclosed separately from actual job-dispatch compliance.\n')


def install():
    reporting.resource_audit=resource_audit
    reporting.write_markdown=write_markdown


if __name__=='__main__':
    install()
    if len(sys.argv)>1 and sys.argv[1]=='queue':
        sys.argv.pop(1)
        queue.main()
    else:
        reporting.report()

"""Add effective-priority provenance without changing frozen numerical identities."""
from experiments.bidir import queue_wcc_no_cam_temp as queue  # Sets thread limits first.
import json
import sys
from experiments.bidir import report_wcc_no_cam_temp as reporting
from experiments.bidir import wcc_no_cam_temp_protocol as p

_original_audit = reporting.resource_audit
_original_markdown = reporting.write_markdown


def resource_audit(specs):
    result = _original_audit(specs)
    correction = p.read(p.ROOT / 'priority_correction.json')
    policy = p.read(p.ROOT / 'priority_audit_policy.json')
    if policy['code_sha256'] != p.f.sha(__file__):
        raise ValueError('Effective-priority audit implementation changed')
    events = [json.loads(line) for line in (p.ROOT / 'dispatch_events.jsonl').read_text().splitlines()]
    early = correction['initial_dispatches']
    if events[:len(early)] != early or len(events) != 54:
        raise ValueError('Priority correction dispatch evidence differs')
    if correction['corrected_controller_nice'] != 0 or correction['initial_controller_nice'] != 10:
        raise ValueError('Controller priority correction differs')
    result['nice'] = None
    result['requested_worker_nice_offset'] = 10
    result['effective_worker_nice_counts'] = {'19':len(early), '10':54-len(early)}
    result['priority_correction'] = correction
    result['priority_audit_policy'] = policy
    return result


def write_markdown(summary):
    _original_markdown(summary)
    path = p.REPORT / 'report.md'
    text = path.read_text().replace('DataLoader workers=0, nice=10;',
        'DataLoader workers=0, requested worker nice offset=10;')
    counts = summary['resources']['effective_worker_nice_counts']
    text += ('\nEffective-priority deviation: the initial controller was itself launched at nice=10; '
        f'its first {counts["19"]} workers therefore ran at effective nice=19. '
        'Only that owned controller was paused/replaced; its workers completed naturally. '
        f'The remaining {counts["10"]} workers inherited controller nice=0 and ran at effective nice=10. '
        'No completed experiment was rerun, and no unrelated process was changed. '
        'The first jobs had lower CPU priority than requested; all thread, concurrency, GPU and storage limits were maintained. '
        'This resource-only audit leaves the frozen numerical runner, parameters and training identities unchanged.\n')
    path.write_text(text)


def install():
    reporting.resource_audit = resource_audit
    reporting.write_markdown = write_markdown


if __name__ == '__main__':
    install()
    if len(sys.argv) > 1 and sys.argv[1] == 'queue':
        sys.argv.pop(1)
        queue.main()
    else:
        reporting.report()

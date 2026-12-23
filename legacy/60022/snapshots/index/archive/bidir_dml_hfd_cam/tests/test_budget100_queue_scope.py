"""A completed replay must not silently start an exhaustive extra search."""
import json
import sys

import pytest

from experiments.bidir import queue_budget100 as queue


@pytest.mark.parametrize('flags,expected', [
    ([],False),(['--skip-tuning'],False),(['--run-tuning'],True),
])
def test_exhaustive_search_requires_explicit_opt_in(tmp_path,monkeypatch,flags,expected):
    report=tmp_path/'reports';report.mkdir()
    (report/'manifest.json').write_text(json.dumps({'jobs':[],'family_counts':{}}))
    monkeypatch.setattr(queue,'REPORT',report)
    monkeypatch.setattr(queue,'ARTIFACT',tmp_path/'artifacts')
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    monkeypatch.setattr(queue,'runtime_fingerprint',lambda:('frozen',{}))
    monkeypatch.setattr(queue,'validated_root',lambda:tmp_path/'shared')
    monkeypatch.setattr(queue,'QueueStore',lambda _:object())
    monkeypatch.setattr(sys,'argv',['queue_budget100',*flags])
    calls=[]
    monkeypatch.setattr(queue.subprocess,'run',lambda *args,**kwargs:None)
    def call(command,**kwargs):
        calls.append(command)
        return 0
    monkeypatch.setattr(queue.subprocess,'call',call)
    assert queue.main()==0
    assert bool(calls)==expected
    if calls:assert calls[0][-1]=='experiments.bidir.budget100_tuning_queue'
    state=json.loads((report/'controller.json').read_text())
    assert state['stage']=='completed' and state['tuning_after_primary']==expected

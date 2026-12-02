"""Publish validation-locked repair recipes only after all matched final runs finish."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments.bidir import repair_eight_protocol as p


def accepted():
    c=p.settings();root,report=p.roots(c);path=report/'accepted_recipes.json'
    if not path.exists():return {}
    d=json.loads(path.read_text());manifest=json.loads((root/'final_manifest.json').read_text())
    if p.sha(root/'final_manifest.json')!=d['final_manifest_sha256'] or any(not p.complete(root,s) for s in manifest['jobs']):
        raise ValueError('Accepted repair results are incomplete or changed')
    result={}
    if len(d['entries'])!=len(c['cases']):raise ValueError('Accepted publication must cover all five requested pairs')
    for key,entry in d['entries'].items():
        pair,dataset=key.split(':');case=next(x for x in c['cases'] if x['pair']==pair and x['dataset']==dataset)
        sources={}
        for method in ('dml_ds','dml_ds_at'):
            values={}
            for address,ref in entry[method+'_sources'].items():
                u,z=map(int,address.split(':'));path=Path(ref['path'])
                if p.sha(path)!=ref['sha256'] or p.sha(path.with_name('predictions.npz'))!=ref['predictions_sha256']:
                    raise ValueError('Accepted predictions changed')
                doc=json.loads(path.read_text())
                identity=doc['identity'];address_record=doc.get('job',identity)
                from experiments.bidir.budget100 import epoch_count
                if (doc.get('epochs',epoch_count(doc))!=100 or doc.get('evaluation_scope','test')!='test' or
                    address_record['dataset']!=dataset or address_record.get('pair',pair)!=pair or
                    int(address_record['subject'])!=u or int(address_record['seed'])!=z or
                    doc.get('method',identity.get('condition',identity.get('kind')))!=method):
                    raise ValueError('Accepted source has a different cohort, budget, method or evaluation scope')
                from experiments.bidir.locked_dml_results import check_recipe
                check_recipe(identity,entry[method])
                if doc.get('method')==method and 'repair_parameters' in doc['identity']:
                    if doc['identity']['repair_parameters']!=entry[method]:raise ValueError('Accepted parameters differ from actual resolved training')
                values[u,z]=dict(path=str(path),sha256=ref['sha256'])
            if set(values)!={(u,z) for u in range(case['subjects']) for z in c['seeds']}:
                raise ValueError('Accepted recipe misses a subject/seed')
            sources[method]=values
        result[pair,dataset]=dict(parameters=entry['dml_ds'],at_parameters=entry['dml_ds_at'],
            sources=sources['dml_ds'],at_sources=sources['dml_ds_at'],origin='repair_eight_completed',profile=entry['selection'])
    return result


def publish_git(config,baseline_sha,report):
    """Stage only the completed final parameter file without touching the shared index."""
    name=str(config.relative_to(p.ROOT))
    with tempfile.TemporaryDirectory(prefix='dml-repair-publication-',dir='/tmp') as temp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(temp)/'index'))
        def git(*args,input=None):
            return subprocess.run(['git',*args],cwd=p.ROOT,env=env,input=input,text=True,
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=60).stdout
        git('fetch','origin','refs/heads/master:refs/remotes/origin/master');parent=git('rev-parse','origin/master').strip()
        remote=git('show',parent+':'+name)
        current=config.read_text()
        if remote==current:
            p.write_json(report/'parameter_git_publication.json',dict(commit=parent,pushed=True,already_published=True));return
        if hashlib.sha256(remote.encode()).hexdigest()!=baseline_sha:
            raise ValueError('Remote final parameters changed independently; preserve them and reconcile before publishing')
        git('read-tree',parent);git('add','--',name)
        if git('diff','--cached','--name-only',parent).splitlines()!=[name]:raise ValueError('Unrelated staged files in parameter publication')
        git('diff','--cached','--check',parent)
        tree=git('write-tree').strip();commit=git('commit-tree',tree,'-p',parent,input='Publish validation-selected DML-DS and AT repair recipes\n').strip()
        p.write_json(report/'parameter_git_publication.json',dict(commit=commit,pushed=False))
        git('push','origin',commit+':refs/heads/master')
        if git('ls-remote','origin','refs/heads/master').split()[0]!=commit:raise ValueError('Remote parameter commit verification failed')
        p.write_json(report/'parameter_git_publication.json',dict(commit=commit,pushed=True))


def publish(c,f,jobs,d,b):
    root,report=p.roots(c)
    if len(jobs)!=237 or any(not p.complete(root,s) for s in jobs):raise ValueError('All final matched methods must complete before publication')
    for stage,selection in [('D',d),('B',b)]:
        search=json.loads((report/f'manifest_{stage}.json').read_text())['jobs']
        if p.select(c,root,search,stage)!=selection:raise ValueError('Selection differs from the complete validation-only rule')
    entries={}
    for case in c['cases']:
        key=case['pair']+':'+case['dataset'];entry={}
        for method in ('dml_ds','dml_ds_at'):
            cohort=[s for s in jobs if (s['pair'],s['dataset'],s['method'])==(case['pair'],case['dataset'],method)]
            if cohort:
                entry[method]=cohort[0]['parameters'];sources={}
                for s in cohort:
                    path=p.folder(root,s)/'evaluation.json';sources[f"{s['subject']}:{s['seed']}"]=dict(path=str(path),sha256=p.sha(path),predictions_sha256=p.sha(path.with_name('predictions.npz')))
            else:
                if method!='dml_ds' or 'D' in case['stages']:raise ValueError('Unexpected missing final cohort')
                entry[method]=copy.deepcopy(f['recipes'][key][method]);sources={}
                for u in range(case['subjects']):
                    for z in c['seeds']:
                        ref=f['references'][f'{key}:{u}:{z}']['baseline'];sources[f'{u}:{z}']=dict(path=ref['evaluation'],sha256=ref['evaluation_sha256'],predictions_sha256=ref['predictions_sha256'])
            entry[method+'_sources']=sources
        entry['selection']=d['selected'].get(key,dict(profile='preserved'))['profile']+'/'+b['selected'].get(key,dict(profile='B0_consistency'))['profile']
        entries[key]=entry
    p.write_json(report/'accepted_recipes.json',dict(entries=entries,final_manifest_sha256=p.sha(root/'final_manifest.json'),
        validation_selection_D_sha256=p.digest(d),validation_selection_B_sha256=p.digest(b),new_ce_or_ds_only_jobs=0))
    accepted()
    from experiments.bidir import final_dml_config as official
    official.publish();official.prepare()
    subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_dml_at_inventory'],cwd=p.ROOT,check=True)
    publish_git(official.CONFIG,f['source_parameter_yaml_sha256'],report)

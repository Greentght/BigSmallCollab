import json,os
from pathlib import Path
from experiments.records import identity,archive_sources,write
from experiments.registry import Registry
X=Path(os.environ['X'])
O=Path(os.environ['O'])
db=json.loads((X/'manifest.json').read_text())
r=Registry()
for j in db['jobs']:
    assert r.resolve(j['method'],j['dataset'],j['key'])['config_sha256']==j['sha']
code=identity()
archive_sources(code)
db['origin_archive']=db['archive']
db['archive']=code['archive_sha256']
write(O/'manifest.json',db)
print('verified 2538 plans',code['archive_sha256'])


from experiments.records import archive_sources,identity,write
from experiments.registry import Registry
from pathlib import Path
import os,json
x=Path(os.environ["X"])
r=Registry()
c=identity()
archive_sources(c)
write(x/'old_identity.json',c)
write(x/'old_plans.json',[r.resolve(*k) for k in sorted(r.sources) if k[0].startswith("wcc")])
print(c["archive_sha256"])

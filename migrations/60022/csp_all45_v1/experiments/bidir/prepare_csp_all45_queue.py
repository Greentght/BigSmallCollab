from pathlib import Path
p=Path("experiments/bidir/queue_mi001_csp_single.py")
s=p.read_text().replace('mi001_csp_single_train','csp_all45_train').replace('queue_mi001_csp_single','queue_csp_all45').replace('mi001_csp_single_43_101_v1','csp_all45_v1')
i=s.index('def jobs():');j=s.index('def write(',i)
s=s[:i]+'''def key(j): return json.dumps(j,sort_keys=True,separators=(",",":"))
def pilot(j):
    return j["s"]==0 and j["z"]==666 and (j["arm"]=="B" or (j.get("big")==BIG[0] and j.get("small")==SMALL[0]))
def deps(j):
    if j["arm"] in ("X","Y","C"):
        return [key(dict(ds=j["ds"],s=j["s"],z=j["z"],arm="B",model=j["big"]))]
    return []
'''+s[j:]
s=s.replace('p.run_job(job,device)','p.run(job,device)').replace('mi001_csp_single','csp_all45')
s=s.replace('(job["seed"])','(job["z"])')
s=s.replace('p.parity_jobs())+list(p.jobs())','p.parity_jobs())+list(p.jobs())')
s=s.replace('job["seed"]','job["z"]')
s=s.replace('(gate or key(j) in pilotkeys) and (paritykeys<=completed or key(j) in paritykeys) and (j["arm"]=="A" or set(deps(j))<=completed)','set(deps(j))<=completed')
# pilot validation separate from global gate to avoid dependence deadlock
s=s.replace('set(deps(j))<=completed]', '(gate or key(j) in pilotkeys) and set(deps(j))<=completed]')
s=s.replace('p.valid(job)','p.valid(job)').replace('p.valid(j)','p.valid(j)')
Path("experiments/bidir/queue_csp_all45.py").write_text(s)


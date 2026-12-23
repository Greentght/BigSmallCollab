from dispatch import *
from prep import B
while True:
    with RESOURCE_LOCK.open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        opts=[a for a in snapshot() if a['free_mb']>=8192]
        if opts:
            item=max(opts,key=lambda a:(a['free_mb'],-a['utilization_percent']))
            print('PILOT memory first',item,flush=True)
            cmd=[*py,str(B/'teacher.py'),'cbramod','BNCI2014001','0','666','--gpu',str(item['gpu'])]
            pr=subprocess.Popen(cmd)
            break
    time.sleep(25)
rc=pr.wait()
print('PILOT TEACHER EXIT',rc,flush=True)
if not rc:
    while not (B/'go').is_file():time.sleep(10)
    os.execv(sys.executable,[*py,str(B/'run.py')])

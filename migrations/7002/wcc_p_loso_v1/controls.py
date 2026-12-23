from dispatch import *
from prep import B
while True:
    with RESOURCE_LOCK.open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        opts=[a for a in snapshot() if a['free_mb']>=8192 and a['gpu']!=6]
        if opts:
            item=max(opts,key=lambda a:(a['free_mb'],-a['utilization_percent']))
            print('PILOT memory first',item,flush=True)
            cmd=[*py,str(B/'jobs.py'),'cbramod','BNCI2014001','0','666','controls','--gpu',str(item['gpu'])]
            pr=subprocess.Popen(cmd)
            break
    time.sleep(25)
rc=pr.wait()
print('CONTROLS EXIT',rc,flush=True)

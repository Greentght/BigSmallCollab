import json,hashlib
from pathlib import Path
p=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_final_all45_v1/frozen.json")
f=json.loads(p.read_text())["references"]
for s in ("ifnet","eegnet","adfcnn"):
    for t in ("cbramod","mirepnet","neurogpt"):
        r=f[f"{t}_{s}:BNCI2014001:0:666"]["ce"][s]
        print(s,t,r["path"],"randomness",r["parameters"]["randomness"]["implementation"],
              "pair",r["identity"].get("pair"),"initial",str(r["identity"].get("initial_hashes",{}).get(s))[:12],
              "parameters",hashlib.sha256(json.dumps(r["parameters"],sort_keys=True).encode()).hexdigest()[:12],flush=True)

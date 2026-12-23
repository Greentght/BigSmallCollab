"""Audit the complete held-out subject pilot before expanding LOSO."""
import json
import numpy as np
from experiments.bidir.queue_wcc_loso_p001 import jobs,base,done,OUT,CACHE,T,S

def read(path):return json.loads(path.read_text())
def data(job):
    b=base(job)
    assert done(job),job
    with np.load(b.with_suffix(".npz"),allow_pickle=False) as a:
        arrays={k:a[k] for k in a.files}
    meta=read(b.with_suffix(".json"))
    assert meta["status"]=="PASS" and len(arrays["y"])==144
    assert len(set(arrays["uids"]))==144 and arrays["logits"].shape==(144,2)
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind in "fi")
    return arrays,meta

def main():
    assert all(done(j) for j in jobs(True))
    teachers={}
    for t in T:
        a,m=data(("teacher",t,None,0,666));teachers[t]=(a,m)
        with np.load(CACHE/t/"s0_seed666.npz",allow_pickle=False) as z:
            assert z["maps"].shape==(100,1152,2,4)
            assert np.isfinite(z["maps"]).all()
            assert np.array_equal(z["uids"],a["uids"])
            assert np.array_equal(z["logits"],a["logits"])
    for s in S:
        ce,cm=data(("ce",None,s,0,666))
        for t in T:
            a,m=data(("p",t,s,0,666))
            ta,tm=teachers[t]
            assert np.array_equal(a["uids"],ce["uids"]) and np.array_equal(a["y"],ce["y"])
            assert np.array_equal(a["uids"],ta["uids"])
            assert np.array_equal(a["teacher_logits"],ta["logits"])
            for k in ("student_init_sha256","student_rng_initial_sha256","orders_sha256","train_uid_sha256","test_uid_sha256","preprocessing"):
                assert cm["identity"][k]==m["identity"][k],(s,t,k)
            assert m["identity"]["teacher_init_sha256"]==tm["teacher_init_sha256"]
            assert a["aux_logits"].shape==a["folded_logits"].shape==(144,2)
            z=.5*(a["logits"]+a["aux_logits"])
            if s=="adfcnn":
                z=z-z.max(1,keepdims=True)
                z=z-np.log(np.exp(z).sum(1,keepdims=True))
            np.testing.assert_allclose(z,a["folded_logits"],atol=1e-5,rtol=1e-5)
            assert m["folded_max_abs_error"]<1e-4
    (OUT/"pilot_audit.json").write_text(json.dumps(dict(status="PASS",teacher=3,ce=3,p=9,
        subject=0,seed=666,checks=["UID and label identity","teacher trajectory shape and finite",
        "matched student initialization, RNG and orders","native auxiliary folding"]),indent=2)+"\n")
    print("PILOT_AUDIT_PASS",flush=True)
if __name__=="__main__":main()

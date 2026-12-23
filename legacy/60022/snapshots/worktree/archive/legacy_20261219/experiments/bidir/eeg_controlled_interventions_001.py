"""Paired EEG perturbations for a calibration-only feasibility check."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"
import csv
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path("/data1/llx/BigSmallcollab/results/bidir")
SOURCE = Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
WHITELIST = ROOT / "mi_disagreement_eeg_001_3seed_v1/stable/calibration_whitelist.csv"
PREVIOUS = ROOT / "mi_disagreement_eeg_001_3seed_v1/trials.csv"
FEATURES = ROOT / "mi_discriminative_complementarity_001_3seed_v1/features/BNCI2014001"
CHANNELS = ("Fz","FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6","CP3","CP1","CPz","CP2","CP4","P1","Pz","P2","POz")
EPS = 1e-12

def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()

def select_trials():
    """Choose pure seed-666 training UIDs using only whitelist and UID arrays."""
    with WHITELIST.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 828:
        raise ValueError("Unexpected whitelist count")
    all_val = set()
    train666 = {}
    for subject in range(1,10):
        for seed in (666,667,668):
            p = FEATURES / ("s%d_seed%d" % (subject, seed)) / "cbramod.npz"
            with np.load(p, allow_pickle=False) as z:
                val = set(map(str, z["val_uids"]))
                all_val.update(val)
                if seed == 666:
                    train666[subject] = set(map(str, z["train_uids"]))
    if len(all_val) != 324:
        raise ValueError("Expected 324 unique validation UIDs")
    selected = []
    for subject in range(1,10):
        eligible = sorted((r for r in rows if int(r["subject"]) == subject
                          and r["uid"] not in all_val and r["uid"] in train666[subject]),
                         key=lambda r:r["uid"])
        if len(eligible) < 3:
            raise ValueError("Insufficient pure training UIDs")
        selected.extend(eligible[:3])
    if len({r["uid"] for r in selected}) != 27:
        raise ValueError("Duplicate selection")
    return selected

def open_source():
    a = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    if a.shape[1:] != (22,1001) or a.dtype != np.float64:
        raise ValueError("Unexpected source array")
    return a

def load_trial(a, row):
    # The original hash covers 1001 points. The last point is only read for verification.
    raw = np.array(a[int(row["array_row"]),:,:1001], copy=True)
    if not np.isfinite(raw).all() or array_sha(raw) != row["waveform_sha256"]:
        raise ValueError("Waveform verification failed")
    return raw[:,:1000].copy()

def norm(a):
    return float(np.linalg.norm(a))

def fade(n, edge=5):
    w = np.ones(n, dtype=np.float64)
    e = min(edge,n//2)
    if e:
        ramp = (1-np.cos(np.pi*np.arange(e)/e))/2
        w[:e] = ramp
        w[-e:] = ramp[::-1]
    return w

def band_mask(lo, hi, f):
    w = ((f >= lo) & (f < hi)).astype(float)
    a = (f >= lo) & (f < lo+.5)
    b = (f >= hi-.5) & (f < hi)
    w[a] = (1-np.cos(np.pi*(f[a]-lo)/.5))/2
    w[b] = (1-np.cos(np.pi*(hi-f[b])/.5))/2
    return w

def rng_for(uid, variant, salt):
    digest = hashlib.sha256((str(uid)+"|"+str(variant//2)+"|"+salt).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8],"little"))

def _time_deltas(u, uid, variant):
    # Five 200-ms segments per second, with identical 20-ms boundary tapers.
    da = np.zeros_like(u)
    db = np.zeros_like(u)
    rng = rng_for(uid,variant,"T")
    n = 5
    identity = np.arange(n)
    cyclic = [np.roll(identity,k) for k in range(1,n)]
    for sec in range(4):
        start = sec*250
        while True:
            perm = rng.permutation(n)
            if np.all(perm != identity) and not any(np.array_equal(perm,c) for c in cyclic):
                break
        control = cyclic[variant]
        for dest in range(n):
            sl = slice(start+dest*50,start+(dest+1)*50)
            sa = slice(start+perm[dest]*50,start+(perm[dest]+1)*50)
            sb = slice(start+control[dest]*50,start+(control[dest]+1)*50)
            w = fade(50)
            da[:,sl] = (u[:,sa]-u[:,sl])*w
            db[:,sl] = (u[:,sb]-u[:,sl])*w
    return da, db

def _window_deltas(u, variant):
    da = np.zeros_like(u)
    db = np.zeros_like(u)
    start = variant*250
    da[:,start:start+250] = -u[:,start:start+250]*fade(250)
    for sec,L in enumerate((62,63,62,63)):
        offset = int(np.floor(variant*(250-L)/3))
        start = sec*250+offset
        db[:,start:start+L] = -u[:,start:start+L]*fade(L)
    return da,db

def _spatial_delta(u, names):
    ids = [CHANNELS.index(c) for c in names]
    rest = [i for i in range(22) if i not in ids]
    d = np.zeros_like(u)
    d[ids] = u[rest].mean(axis=0,keepdims=True)-u[ids]
    return d

def _phase_pair(u, uid, variant, dose, unorm):
    f = np.fft.rfftfreq(1000,1/250)
    mask = band_mask(8,30,f)
    U = np.fft.rfft(u,axis=-1)
    rng = rng_for(uid,variant,"P")
    signs = rng.choice((-1.,1.),size=len(f))
    direction = 1 if variant%2 == 0 else -1
    signs = signs*direction
    common = np.full_like(f,direction,dtype=float)
    def delta(a, sign):
        return np.fft.irfft(U*np.exp(1j*a*mask*sign),n=1000,axis=-1)-u
    if unorm <= EPS:
        return np.zeros_like(u),np.zeros_like(u),0.0,0.0
    max_r = min(norm(delta(np.pi/2,signs)),norm(delta(np.pi/2,common)))/unorm
    target = min(dose,max_r)
    lo,hi = 0.,np.pi/2
    for _ in range(55):
        mid = (lo+hi)/2
        if norm(delta(mid,signs))/unorm < target:
            lo = mid
        else:
            hi = mid
    angle = (lo+hi)/2
    return delta(angle,signs),delta(angle,common),target,angle

def make_pair(x, operator, uid, variant, dose):
    """Return paired outputs and scalar QC metadata; x is [22,1000] in microvolts.

    F/S use variant 0. P/T/W use variants 0..3. Dose is a maximum relative
    L2 perturbation. P rotates phases directly to preserve cross spectra.
    """
    x = np.asarray(x,dtype=np.float64)
    if x.shape != (22,1000) or not np.isfinite(x).all():
        raise ValueError("Expected finite [22,1000] input")
    if operator not in ("F","P","T","W","S") or dose < 0 or dose > 0.1:
        raise ValueError("Invalid operator or dose")
    if variant not in (range(4) if operator in ("P","T","W") else (0,)):
        raise ValueError("Invalid variant")
    u = x-x.mean(axis=1,keepdims=True)
    unorm = norm(u)
    if dose == 0 or unorm <= EPS:
        return x.copy(),x.copy(),dict(r=0.,ratio_a=0.,ratio_b=0.,scale_a=0.,scale_b=0.,angle=0.)
    angle = 0.
    if operator == "P":
        da,db,r,angle = _phase_pair(u,uid,variant,dose,unorm)
        sa = sb = 1.
    else:
        if operator == "F":
            f = np.fft.rfftfreq(1000,1/250)
            U = np.fft.rfft(u,axis=-1)
            da = np.fft.irfft(-.5*U*band_mask(8,13,f),n=1000,axis=-1)
            db = np.fft.irfft(-.5*U*band_mask(13,30,f),n=1000,axis=-1)
        elif operator == "T":
            da,db = _time_deltas(u,uid,variant)
        elif operator == "W":
            da,db = _window_deltas(u,variant)
        else:
            da,db = _spatial_delta(u,("C3","C4")),_spatial_delta(u,("P1","P2"))
        ra,rb = norm(da)/unorm,norm(db)/unorm
        r = min(dose,ra,rb)
        sa = r/ra if ra > EPS else 0.
        sb = r/rb if rb > EPS else 0.
        da,db = sa*da,sb*db
    return x+da,x+db,dict(r=float(r),ratio_a=norm(da)/unorm,ratio_b=norm(db)/unorm,
                          scale_a=float(sa),scale_b=float(sb),angle=float(angle))

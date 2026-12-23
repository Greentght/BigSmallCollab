"""Resource policy for the CPU-only dataset reproduction entry points.

Call configure() before importing any numerical library (including data).
"""
import os
from pathlib import Path


def configure():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
                "LOKY_MAX_CPU_COUNT", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    cache = Path("/data1/llx/BigSmallcollab/cache/p300_ssvep_repro_v1")
    cache.mkdir(parents=True, exist_ok=True)
    for key, relative in (("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"),
                          ("JOBLIB_TEMP_FOLDER", "joblib"), ("NUMBA_CACHE_DIR", "numba"),
                          ("_MNE_FAKE_HOME_DIR", "mne_home")):
        directory = cache / relative
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    # nice is also required on the invocation; enforce it for direct invocations.
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))


def configure_torch():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def resource_record():
    import torch
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    if any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError(f"Numerical thread budget exceeded: {pools}")
    return {"device": "cpu", "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "num_workers": 0, "n_workers": 1, "n_jobs": 1,
            "nice": os.getpriority(os.PRIO_PROCESS, 0), "threadpools": pools}

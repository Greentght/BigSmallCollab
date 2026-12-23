from pathlib import Path
import hashlib
import json
import os
import sys

base = Path("/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_xcheck_v1")
src = base / "source"
storage = src / "experiments/storage.py"
runner = src / "experiments/bidir/run_wcc_csp_im_v1.py"
s = storage.read_text()
if "SHARED_DATA_ROOT = Path('/data1/llx')" in s:
    new_storage = s.replace(
        "SHARED_DATA_ROOT = Path('/data1/llx')",
        "SHARED_DATA_ROOT = Path(os.environ.get('BIGSMALLCOLLAB_SHARED_ROOT', '/data1/llx'))",
        1,
    )
else:
    assert "BIGSMALLCOLLAB_SHARED_ROOT" in s
    new_storage = s
needle = "    value = Path(path).expanduser()\n    if value.is_absolute():\n"
if needle in new_storage:
    new_storage = new_storage.replace(
        needle,
        "    value = Path(path).expanduser()\n"
        "    if value.is_absolute() and SHARED_DATA_ROOT != Path('/data1/llx'):\n"
        "        try:\n"
        "            legacy_relative = value.relative_to(Path('/data1/llx'))\n"
        "        except ValueError:\n"
        "            pass\n"
        "        else:\n"
        "            value = SHARED_DATA_ROOT / legacy_relative\n"
        "    if value.is_absolute():\n",
        1,
    )
else:
    assert "legacy_relative = value.relative_to(Path('/data1/llx'))" in new_storage
storage.write_text(new_storage)
s = runner.read_text()
needle = 'csp_identity=dict(path=str(path),sha256=f.sha(path),metadata_sha256=f.sha(path.with_suffix(".json")),raw_sha256=meta["raw_sha256"])'
if needle in s:
    runner.write_text(s.replace(
        needle,
        'csp_identity=dict(path=str(path).replace("/data/llx/", "/data1/llx/"),sha256=f.sha(path),metadata_sha256=f.sha(path.with_suffix(".json")),raw_sha256=meta["raw_sha256"])',
        1,
    ))
else:
    assert 'csp_identity=dict(path=str(path).replace("/data/llx/", "/data1/llx/")' in s
needle = 'ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_csp_im_v1")'
if needle in s:
    s = s.replace(needle, 'ROOT=require_external_output(Path(os.environ.get("WCC_CSP_IM_ROOT", str(RESULTS_ROOT/"bidir/wcc_csp_im_v1"))))', 1)
else:
    assert 'os.environ.get("WCC_CSP_IM_ROOT"' in s
runner.write_text(s)
alex_loader = src / "experiments/finetune/labram_alexmi_broadband.py"
s = alex_loader.read_text()
needle = "SOURCE_ROOT = Path('/data1/llx/AlexMI/wide_fre_band')"
if needle in s:
    s = s.replace(
        "import hashlib\n",
        "import hashlib\nimport os\n",
        1,
    )
    s = s.replace(
        needle,
        "SOURCE_ROOT = Path(os.environ.get('BIGSMALLCOLLAB_ALEXMI_ROOT', '/data1/llx/AlexMI/wide_fre_band'))",
        1,
    )
else:
    assert "BIGSMALLCOLLAB_ALEXMI_ROOT" in s
alex_loader.write_text(s)
protocol = src / "experiments/bidir/all45_nocam_vs_kd_protocol.py"
s = protocol.read_text()
imp = "from experiments.bidir import fixed_fewshot as f\n"
if "from experiments.storage import resolve_local_file" not in s:
    assert imp in s
    s = s.replace(imp, imp + "from experiments.storage import resolve_local_file\n", 1)
needle = "def prediction(path, name):\n    with np.load(Path(path).with_name('predictions.npz'), allow_pickle=False) as z:\n"
if needle in s:
    s = s.replace(
        needle,
        "def prediction(path, name):\n"
        "    prediction_path = resolve_local_file(Path(path).with_name('predictions.npz'))\n"
        "    with np.load(prediction_path, allow_pickle=False) as z:\n",
        1,
    )
else:
    assert "prediction_path = resolve_local_file(" in s
needle = "def read(path):\n    return json.loads(Path(path).read_text())\n"
if needle in s:
    s = s.replace(
        needle,
        "def read(path):\n    return json.loads(resolve_local_file(Path(path)).read_text())\n",
        1,
    )
else:
    assert "def read(path):\n    return json.loads(resolve_local_file(Path(path)).read_text())\n" in s
protocol.write_text(s)
fixed = src / "experiments/bidir/fixed_fewshot.py"
s = fixed.read_text()
imp = "import yaml\n"
if "from experiments.storage import resolve_local_file" not in s:
    assert imp in s
    s = s.replace(imp, imp + "\nfrom experiments.storage import resolve_local_file\n", 1)
needle = "def sha(path):\n    return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
if needle in s:
    s = s.replace(
        needle,
        "def sha(path):\n    return hashlib.sha256(resolve_local_file(Path(path)).read_bytes()).hexdigest()\n",
        1,
    )
else:
    assert "def sha(path):\n    return hashlib.sha256(resolve_local_file(Path(path)).read_bytes()).hexdigest()\n" in s
fixed.write_text(s)
(src / "SOURCE_COMMIT.txt").write_text("de675582de438a0ea588e4d4f6926c610db41d50\n")
prov = {
    "source_commit": "de675582de438a0ea588e4d4f6926c610db41d50",
    "archive_sha256": "7f444acd7f960861da87dddcd9fdaae3fdea25c77e10ce4db62a7c114fe47fc9",
    "platform_mapping": {"canonical_root": "/data1/llx", "local_root": "/data/llx"},
    "patches": [
        "experiments/storage.py accepts BIGSMALLCOLLAB_SHARED_ROOT, default unchanged",
        "experiments/storage.py maps historical absolute /data1/llx paths to /data/llx only when root override is set",
        "experiments/finetune/labram_alexmi_broadband.py accepts BIGSMALLCOLLAB_ALEXMI_ROOT, default unchanged",
        "experiments/bidir/all45_nocam_vs_kd_protocol.py resolves historical predictions.npz using experiments.storage",
        "experiments/bidir/all45_nocam_vs_kd_protocol.py routes old absolute evaluation reads through resolve_local_file",
        "experiments/bidir/fixed_fewshot.py routes historical reference SHA checks through resolve_local_file",
        "experiments/bidir/run_wcc_csp_im_v1.py stores canonical /data1/llx CSP identity after reading mapped /data/llx bytes",
        "experiments/bidir/run_wcc_csp_im_v1.py allows an external output-root override for the excluded cross-check only",
    ],
    "csp_files": {
        "npz_sha256": "d8056df9f5b03f864a27afe0fa601addf0e0bb41fc6aa88ef1cf575e1fbd6c3e",
        "json_sha256": "b476d86d45ac23281ab2a376c035733d3135e093f9c7ec8b6312817bdbecea2f",
    },
}
(base / "path_mapping_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
os.environ["BIGSMALLCOLLAB_SHARED_ROOT"] = "/data/llx"
sys.path.insert(0, str(src))
from experiments import storage

assert storage.SHARED_DATA_ROOT == Path("/data/llx")
assert storage.external_path(
    "/data1/llx/BigSmallcollab/results/bidir/dml_ds_fewshot_pairs_v1/runs/AlexMI/neurogpt_ifnet/none/subject_0/seed_666/evaluation.json"
) == Path(
    "/data/llx/BigSmallcollab/results/bidir/dml_ds_fewshot_pairs_v1/runs/AlexMI/neurogpt_ifnet/none/subject_0/seed_666/evaluation.json"
)
assert storage.external_path(
    "/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/csp/AlexMI/s0_z666.npz"
).is_file()
assert hashlib.sha256(
    (storage.PRETRAINED_WEIGHTS_ROOT / "neurogpt/pytorch_model.bin").read_bytes()
).hexdigest() == "2ea7d931a812baf107cdfb41bf0f7b5568043ae2758e30b4b1b0e9fae3ff3f1a"
print("path mapping validated")

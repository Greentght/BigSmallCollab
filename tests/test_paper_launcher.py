import json
import os
import stat
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "paper"


def _stub_python(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "keys = (\n"
        "    'BSC_PYTHON', 'BSC_DATA_ROOT', 'BSC_ARTIFACT_ROOT',\n"
        "    'BSC_PRETRAINED_WEIGHTS', 'BSC_GIT_EXECUTABLE',\n"
        "    'MIREPNET_PYTHON', 'BSC_DATA_ROOT_CANDIDATES'\n"
        ")\n"
        "print(json.dumps({'cwd': os.getcwd(), 'args': sys.argv[1:],\n"
        "    'env': {key: os.environ.get(key) for key in keys}}, sort_keys=True))\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _clean_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(home)
    for name in (
        "BSC_PYTHON",
        "PYTHON",
        "MIREPNET_PYTHON",
        "BSC_GIT_EXECUTABLE",
        "BSC_DATA_ROOT",
        "BSC_ARTIFACT_ROOT",
        "BSC_PRETRAINED_WEIGHTS",
        "BSC_DATA_ROOT_CANDIDATES",
    ):
        env.pop(name, None)
    return env


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(LAUNCHER), *args],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_no_arguments_only_requests_help_from_checkout_python(tmp_path):
    home = tmp_path / "home"
    python = _stub_python(home / "anaconda3/envs/labram/bin/python")
    _stub_python(home / "anaconda3/envs/mirepnet/bin/python")
    _stub_python(home / "anaconda3/envs/gittools/bin/git")
    env = _clean_env(home)
    env["BSC_DATA_ROOT_CANDIDATES"] = f"{tmp_path}/missing-a:{tmp_path}/missing-b"

    result = _run([], env)

    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["cwd"] == str(ROOT)
    assert observed["args"] == ["-m", "experiments.paper", "--help"]
    assert observed["env"]["BSC_DATA_ROOT"] is None
    assert observed["env"]["BSC_ARTIFACT_ROOT"] is None
    assert python.exists()


def test_explicit_python_git_mirepnet_and_bsc_overrides_are_preserved(tmp_path):
    python = _stub_python(tmp_path / "custom-python")
    env = _clean_env(tmp_path / "home")
    env.update(
        BSC_PYTHON=str(python),
        PYTHON="ignored-by-BSC_PYTHON",
        MIREPNET_PYTHON="/custom/mirepnet/python",
        BSC_GIT_EXECUTABLE="/custom/git",
        BSC_DATA_ROOT="/custom/data",
        BSC_ARTIFACT_ROOT="/custom/artifacts",
        BSC_PRETRAINED_WEIGHTS="/custom/weights",
    )

    result = _run(["plan", "--dataset", "BNCI2014001"], env)

    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["cwd"] == str(ROOT)
    assert observed["args"] == ["-m", "experiments.paper", "plan", "--dataset", "BNCI2014001"]
    assert observed["env"]["BSC_PYTHON"] == str(python)
    assert observed["env"]["MIREPNET_PYTHON"] == "/custom/mirepnet/python"
    assert observed["env"]["BSC_GIT_EXECUTABLE"] == "/custom/git"
    assert observed["env"]["BSC_DATA_ROOT"] == "/custom/data"
    assert observed["env"]["BSC_ARTIFACT_ROOT"] == "/custom/artifacts"
    assert observed["env"]["BSC_PRETRAINED_WEIGHTS"] == "/custom/weights"


def test_unique_data_root_sets_only_unset_path_defaults(tmp_path):
    home = tmp_path / "home"
    python = _stub_python(tmp_path / "custom-python")
    root = tmp_path / "data-root"
    (root / "BigSmallcollab").mkdir(parents=True)
    (root / "pre_weight").mkdir()
    env = _clean_env(home)
    env["BSC_PYTHON"] = str(python)
    env["BSC_DATA_ROOT_CANDIDATES"] = str(root)
    env["BSC_ARTIFACT_ROOT"] = "/preserve/artifacts"

    result = _run(["plan"], env)

    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["env"]["BSC_DATA_ROOT"] == str(root)
    assert observed["env"]["BSC_ARTIFACT_ROOT"] == "/preserve/artifacts"
    assert observed["env"]["BSC_PRETRAINED_WEIGHTS"] == str(root / "pre_weight")


def test_ambiguous_data_roots_fail_before_invoking_python(tmp_path):
    home = tmp_path / "home"
    python = _stub_python(tmp_path / "custom-python")
    roots = [tmp_path / "root-a", tmp_path / "root-b"]
    for root in roots:
        (root / "BigSmallcollab").mkdir(parents=True)
        (root / "pre_weight").mkdir()
    env = _clean_env(home)
    env["BSC_PYTHON"] = str(python)
    env["BSC_DATA_ROOT_CANDIDATES"] = ":".join(str(root) for root in roots)

    result = _run(["plan"], env)

    assert result.returncode == 2
    assert "ambiguous data roots" in result.stderr
    assert all(str(root) in result.stderr for root in roots)
    assert result.stdout == ""


def test_empty_data_root_search_list_fails_clearly(tmp_path):
    python = _stub_python(tmp_path / "custom-python")
    env = _clean_env(tmp_path / "home")
    env["BSC_PYTHON"] = str(python)
    env["BSC_DATA_ROOT_CANDIDATES"] = ""

    result = _run(["plan"], env)

    assert result.returncode == 2
    assert "could not find a data root" in result.stderr
    assert result.stdout == ""

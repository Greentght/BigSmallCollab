"""Portable paths for user data, pretrained weights, caches, and run outputs."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_DATA_ROOT = Path(
    os.environ.get("BSC_DATA_ROOT", PROJECT_ROOT / "data")
).expanduser().resolve(strict=False)
PROJECT_DATA_ROOT = Path(
    os.environ.get("BSC_ARTIFACT_ROOT", Path.home() / ".cache/bigsmallcollab/artifacts")
).expanduser().resolve(strict=False)
DATA_CACHE_ROOT = PROJECT_DATA_ROOT / "cache"
RESULTS_ROOT = PROJECT_DATA_ROOT / "results"
REPORTS_ROOT = PROJECT_ROOT / "results"
WEIGHTS_ROOT = PROJECT_DATA_ROOT / "weights"
PRETRAINED_WEIGHTS_ROOT = Path(
    os.environ.get("BSC_PRETRAINED_WEIGHTS", SHARED_DATA_ROOT / "pre_weight")
).expanduser().resolve(strict=False)
LFS_ROOT = PROJECT_DATA_ROOT / "git_lfs"

_ROOTS = {
    "data_cache": DATA_CACHE_ROOT,
    "results": RESULTS_ROOT,
    "weights": WEIGHTS_ROOT,
    "git_lfs": LFS_ROOT,
}
_REPORT_SUFFIXES = {".xlsx", ".csv", ".json", ".md", ".html", ".pdf", ".png", ".svg", ".zip"}
_LFS_VERSION = b"version https://git-lfs.github.com/spec/v1"
_VERIFIED_BLOBS: set[tuple[str, int, int, int, str]] = set()


def external_path(path: str | os.PathLike[str]) -> Path:
    """Resolve project-relative artifacts under BSC_ARTIFACT_ROOT."""
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    if value.parts and value.parts[0] in _ROOTS:
        return _ROOTS[value.parts[0]].joinpath(*value.parts[1:])
    return PROJECT_ROOT / value


def _verified_blob(path: Path, oid: str, size: int) -> bool:
    if not path.is_file():
        return False
    stat = path.stat()
    if stat.st_size != size:
        return False
    identity = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino, oid)
    if identity in _VERIFIED_BLOBS:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != oid:
        return False
    _VERIFIED_BLOBS.add(identity)
    return True


def resolve_local_file(path: str | os.PathLike[str]) -> Path:
    """Resolve a local file and verify Git LFS objects when given a pointer."""
    value = external_path(path)
    with value.open("rb") as handle:
        header = handle.read(4096)
    if not header.startswith(_LFS_VERSION):
        return value
    try:
        pointer = header.decode("ascii")
    except UnicodeDecodeError as error:
        raise RuntimeError(f"Invalid Git LFS pointer: {value}") from error
    lines = pointer.splitlines()
    if not lines or lines[0] != _LFS_VERSION.decode("ascii"):
        raise RuntimeError(f"Invalid Git LFS pointer version: {value}")
    oid_lines = [line for line in lines if line.startswith("oid ")]
    size_lines = [line for line in lines if line.startswith("size ")]
    if len(oid_lines) != 1 or len(size_lines) != 1:
        raise RuntimeError(f"Git LFS pointer must have one oid and size: {value}")
    oid_match = re.fullmatch(r"oid sha256:([0-9a-f]{64})", oid_lines[0])
    size_match = re.fullmatch(r"size (0|[1-9][0-9]*)", size_lines[0])
    if oid_match is None or size_match is None:
        raise RuntimeError(f"Invalid Git LFS oid or size: {value}")
    oid, size = oid_match.group(1), int(size_match.group(1))
    relative = Path("objects") / oid[:2] / oid[2:4] / oid
    candidates = (LFS_ROOT / relative, PROJECT_ROOT / ".git/lfs" / relative)
    for candidate in candidates:
        if _verified_blob(candidate, oid, size):
            return candidate
    locations = ", ".join(str(candidate) for candidate in candidates)
    raise RuntimeError(
        f"Git LFS object missing or invalid for {value}: sha256={oid}, size={size}; "
        f"searched {locations}"
    )


def require_external_output(path: str | os.PathLike[str]) -> Path:
    """Require generated data and run artifacts to stay outside the checkout."""
    destination = external_path(path).resolve(strict=False)
    project = PROJECT_ROOT.resolve(strict=False)
    artifact_root = PROJECT_DATA_ROOT.resolve(strict=False)
    if destination == project or project in destination.parents:
        raise ValueError(
            f"Refusing to write data or run artifacts inside the checkout: {destination}. "
            "Set BSC_ARTIFACT_ROOT to an external directory."
        )
    if destination != artifact_root and artifact_root not in destination.parents:
        raise ValueError(
            f"Run artifacts must stay under BSC_ARTIFACT_ROOT ({artifact_root}): {destination}"
        )
    return destination


def require_report_output(path: str | os.PathLike[str]) -> Path:
    """Resolve relative report names under the checkout's real results directory."""
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = (
            PROJECT_ROOT / value
            if value.parts and value.parts[0] == "results"
            else REPORTS_ROOT / value
        )
    destination = value.resolve(strict=False)
    project = PROJECT_ROOT.resolve(strict=False)
    report_root = REPORTS_ROOT.resolve(strict=False)
    if REPORTS_ROOT.is_symlink() or report_root != project / "results":
        raise ValueError("The checkout results directory must be a real directory, not a link")
    if destination == report_root or report_root not in destination.parents:
        raise ValueError(f"Reports must stay under {report_root}: {destination}")
    if destination.suffix.lower() not in _REPORT_SUFFIXES:
        raise ValueError(f"Expected a report file extension for {destination}")
    return destination

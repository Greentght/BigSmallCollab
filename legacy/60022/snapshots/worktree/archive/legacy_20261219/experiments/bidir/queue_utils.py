"""Process and lock helpers shared by active resource dispatchers."""
from __future__ import annotations

from pathlib import Path

from experiments.storage import RESULTS_ROOT

MARKER = 'experiments.bidir.tune_fewshot_worker'
RESOURCE_LOCK = RESULTS_ROOT / 'bidir/tuning_resource_dispatch.lock'


def pid_start(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def workers():
    found = {}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().decode().split('\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError):
            continue
        if '--folder' not in args or '--gpu' not in args:
            continue
        target = args[args.index('--folder') + 1]
        if not target.startswith(str(RESULTS_ROOT / 'bidir') + '/'):
            continue
        pid = int(path.parent.name)
        found[pid] = {'folder': target, 'gpu': int(args[args.index('--gpu') + 1]),
                      'start': pid_start(pid)}
    return found

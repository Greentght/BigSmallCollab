"""Read completion records only after their worker has released its write lock."""
import fcntl

from experiments.bidir import repair_eight_protocol as protocol


def complete(root, spec):
    out=protocol.folder(root,spec)
    if not (out/'completion.json').exists():return False
    with (out/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return protocol.complete(root,spec)

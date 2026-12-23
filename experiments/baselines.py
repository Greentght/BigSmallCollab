"""Native supervised controls and the shared logit-KD divergence."""
from torch.nn import functional as F

from .native_core import Native


def kl(student, teacher, temperature):
    return (
        F.kl_div(
            (student / temperature).log_softmax(1),
            (teacher.detach() / temperature).softmax(1),
            reduction="none",
        ).sum(1)
        * temperature**2
    )


def run(task):
    results = {}
    for name in task.names:
        native = Native(task, name)
        for epoch in range(1, native.epochs + 1):
            native.epoch(epoch, None)
        results[name] = native.scores(native.test)[0]
    return results

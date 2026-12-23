"""Optional true-label trial weights for distillation losses."""


def trial_weights(sample_weight, reference):
    if sample_weight is None:
        return None
    if sample_weight.ndim != 1 or sample_weight.shape[0] != reference.shape[0]:
        raise ValueError("sample_weight must have shape [batch]")
    return sample_weight.detach().to(device=reference.device, dtype=reference.dtype)


def weighted_mean(values, weights):
    return (values * weights).sum() / (weights.sum() + 1e-8)

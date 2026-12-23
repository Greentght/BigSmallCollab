"""The fixed temporal-distillation ramp and student loss combination."""


def effective_kd_weight(epoch, kd_weight=0.5, warmup_epochs=10, ramp_epochs=10):
    ramp = (
        float(epoch > warmup_epochs)
        if ramp_epochs <= 0
        else min(1.0, max(0.0, (epoch - warmup_epochs) / float(ramp_epochs)))
    )
    return kd_weight * ramp


def student_objective(main_ce, kd, effective_weight):
    return main_ce if effective_weight == 0 else main_ce + effective_weight * kd

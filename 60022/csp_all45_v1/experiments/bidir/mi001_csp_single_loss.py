"""One-way CSP or category transfer, with unchanged native supervision."""
from experiments.bidir.mi001_csp_mutual import *
from torch.nn import functional as F

def single_losses(group, *, big_logits,small_logits,big_csp,small_csp,target,labels,
                  big_snapshot=None,small_snapshot=None,epoch=1,ce_big=None,ce_small=None):
    if group not in ("X","Y"): raise ValueError(group)
    if ce_small is None: ce_small=F.cross_entropy(small_logits,labels)
    target=target.detach()
    ls=ce_small+CSP_WEIGHT*F.mse_loss(small_csp,target)
    if group=="X":
        term=CSP_WEIGHT*F.mse_loss(small_csp,big_snapshot[1].detach())
    else:
        term=F.kl_div(F.log_softmax(small_logits/TEMPERATURE,dim=1),
            F.softmax(big_snapshot[0].detach()/TEMPERATURE,dim=1),reduction="batchmean")*TEMPERATURE**2
    return None,ls+alpha(epoch)*term,{}

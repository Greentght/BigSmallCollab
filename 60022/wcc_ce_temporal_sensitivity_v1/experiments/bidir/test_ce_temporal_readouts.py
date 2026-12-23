"""Synthetic tests for native and shared CE temporal readouts."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
import numpy as np
import torch
from torch.nn import functional as F
from models.ifnet.ifnet import IFNet
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.adfcnn.adfcnn import ADFCNN_Net
from collab.all45_nocam_vs_kd import classifier
from experiments.bidir.run_wcc_final import receiver
from experiments.bidir.ce_temporal_readouts import (
    native_contributions, shared_features, fit_shared_projection,
    shared_projection, check_native)

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.manual_seed(666)
    for arch,make in (("ifnet",IFNet),("eegnet",ResidualEEGNet),("adfcnn",ADFCNN_Net)):
        model=make(in_channels=22,samples=1000,num_classes=2).eval()
        head=receiver(model,arch,"cam",2,920003,input_samples=1000,target_steps=4).eval()
        captured={}
        layer=classifier(model,arch)
        h1=layer.register_forward_pre_hook(lambda m,inputs: captured.update(h=inputs[0].detach()))
        h2=layer.register_forward_hook(lambda m,inputs,out: captured.update(z=out.detach()))
        x=torch.randn(8,22,1000)
        out=model(x)
        _,maps=head.take(len(x))
        native=native_contributions(arch,model,captured["h"])
        err=check_native(native,captured["z"])
        margin=native.sum(-1)[:,0]-native.sum(-1)[:,1]
        torch.testing.assert_close(margin,out[:,0]-out[:,1],atol=1e-4,rtol=1e-5)
        groups=shared_features(arch,model,captured["h"])
        linear=head.readout
        expected=torch.einsum("bdg,kd->bkg",groups,linear.weight[:,:,0])+linear.bias[None,:,None]
        torch.testing.assert_close(expected,F.adaptive_avg_pool1d(maps,4),atol=1e-5,rtol=1e-5)
        fitted=fit_shared_projection(groups,np.arange(8)%2)
        scores=shared_projection(fitted,groups)
        scaler,probe=fitted
        decision=probe.decision_function(scaler.transform(groups.double().mean(-1).numpy()))
        np.testing.assert_allclose((scores[:,0]-scores[:,1]).mean(-1).numpy(),-decision,atol=1e-5,rtol=1e-5)
        assert native.shape==scores.shape==(8,2,4)
        h1.remove();h2.remove();head.close()
        print("PASS",arch,"native margin max error",err,"P geometry exact; probe affine parity",flush=True)

if __name__=="__main__": main()

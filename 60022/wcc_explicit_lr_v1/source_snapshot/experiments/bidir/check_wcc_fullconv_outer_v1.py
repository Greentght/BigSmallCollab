"""CPU-only synthetic forward and gradient checks for full convolution."""
import torch
from torch.nn import functional as F
from experiments.bidir import wcc_fullconv_outer_v1 as p
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import run_p300_ssvep_wcc_v4 as cross
def main():
    torch.set_num_threads(1)
    cfg=p.grid.read(p.b.erp.ROOT/'frozen.json')['parameters']
    for d in ('BNCI2014001','BNCI2014008','Nakanishi2015'):
        for name in ('neurogpt','eegnet'):
            if d in p.b.mi.DATASETS:
                c,k,t=22,2,1000
                adapter,net,_,_=fixed.build_model(name,d,c,k,666,torch.device('cpu'),fixed.load_protocol())
                forward=lambda m,x: adapter.forward(m,x)[1]
            else:
                c,k,t=(cfg['datasets'][d][q] for q in ('channels','classes','samples_250'))
                net,forward=cross.build(name,d,666,torch.device('cpu'),cfg)
            net.eval()
            x=torch.randn(2,c,t)
            head=p.FullHead(net,name,k,123,forward,x,torch.device('cpu'))
            native=forward(net,x)
            features=head.features(2)
            out=head.readout(features).squeeze(-1)
            ref=F.linear(features.flatten(1),head.readout.weight.flatten(1),head.readout.bias)
            torch.testing.assert_close(out,ref,rtol=1e-5,atol=1e-6)
            (native.square().mean()+out.square().mean()).backward()
            assert head.readout.weight.grad is not None
            assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
            print(d,name,'input',tuple(x.shape),'features',tuple(features.shape),'kernel',tuple(head.readout.weight.shape),
                  'output',tuple(out.shape),'parameters',sum(v.numel() for v in head.parameters()),
                  'max_error',float((out-ref).abs().max().detach()),flush=True)
            head.close()
    print('PASS',flush=True)
if __name__=='__main__': main()


from common import *
def plain(fr,pair,ds,s,z,name,cfg,split,k,dev,orders,out,kd=None,params=None):
    if (out/'done.json').exists():
        prev=p.read(out/'done.json')
        check(prev['config']==cfg and prev['scores']==f.sha(out/'scores.npz'),'baseline mismatch')
        with np.load(out/'scores.npz',allow_pickle=False) as data:return torch.as_tensor(data['train'],device=dev)
    r=ref(fr,pair,ds,s,z,name,cfg)
    ad,model,stream,trace=build_ce_replay(name,ds,split,k,z,dev,r,fr['protocol'])
    x,xt,prep=prepare_input(name,ds,split,ad)
    y=torch.tensor(split['y_cal'],device=dev,dtype=torch.long)
    cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[cfg['optimizer_type']]
    opt=cls(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],eps=cfg['optimizer_eps'],betas=tuple(cfg['optimizer_betas']))
    opt.param_groups[0]['base_lr']=cfg['lr']
    bs=cfg['batch_size']
    epochs=cfg['epochs']
    history=[]
    for ep in range(epochs):
        model.train()
        total=0.
        for rows in orders[ep].split(bs):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                logits=ad.forward(model,x[rows].to(dev))[1]
            loss=F.cross_entropy(logits,y[rows],label_smoothing=cfg['label_smoothing'])
            if kd is not None:
                temp=params['temperature']
                kl=F.kl_div(F.log_softmax(logits/temp,dim=1),F.softmax(kd[rows]/temp,dim=1),reduction='batchmean')
                loss=loss+params['lam_kd']*temp**2*kl
            check(torch.isfinite(loss),'loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad_norm'],error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(rows)
        apply_cosine_lr(opt,ep+1,epochs)
        history.append(total/len(y))
        if (ep+1)%10==0:print(name,'epoch',ep+1,flush=True)
    model.eval()
    with torch.no_grad():
        def pred(a):
            return torch.cat([ad.forward(model,b.to(dev))[1] for b in a.split(bs)])
        train,test=pred(x),pred(xt)
    check(torch.isfinite(train).all() and torch.isfinite(test).all(),'logits')
    out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'scores.npz',train=train.cpu().numpy(),test=test.cpu().numpy(),uid_train=split['train'],uid_test=split['val'],y=split['y_test'])
    f.write_json(out/'done.json',dict(config=cfg,kd=params,history=history,scores=f.sha(out/'scores.npz'),trace=trace,
        prep=prep,acc=100*float(np.mean(test.argmax(1).cpu().numpy()==split['y_test'])),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
        runner=f.sha(__file__),orders=f.array_sha(torch.stack(orders[:epochs]).numpy()),dataset=ds,s=s,z=z))
    print('PASS',out,flush=True)
    return train


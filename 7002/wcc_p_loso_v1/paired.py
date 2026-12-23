from common import *
def fit(frozen,spec,device,split,classes,orders,epoch_maps_series,csp,cal_uids,out,tau,lam,ident,arm):
    guard.stats.clear()
    guard.stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
    win_perm=torch.arange(4,device=device).expand(len(cal_uids),4)
    trial_perm=None
    started = time.monotonic()
    module = p.expected_module(frozen, spec)
    if float(module["aux_ce_weight"]) != 0.0:
        raise ValueError("aux_ce_weight (cam_weight) must be strictly 0.0")

    protocol = frozen["protocol"]
    pair, dataset, subject, seed = (spec[k] for k in ("pair", "dataset", "subject", "seed"))
    teacher_name, student_name = pair.split("_")
    refs_map = frozen["references"][p.ref_key(pair, dataset, subject, seed)]["ce"]
    ref_teacher, ref_student = refs_map[teacher_name], refs_map[student_name]
    module.update(temperature=tau,kd_weight=lam)
    s_adapter, s_model, s_stream, s_trace = build_ce_replay(
        student_name, dataset, split, classes, seed, device, ref_student, protocol
    )
    s_x_cal, s_x_test, s_prep = prepare_input(student_name, dataset, split, s_adapter)
    s_native = ref_student["parameters"]
    s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
    base_lr = float(s_native["lr"])
    s_opt = s_cls(
        s_model.parameters(),
        lr=base_lr,
        weight_decay=float(s_native["weight_decay"]),
        eps=float(s_native["optimizer_eps"]),
        betas=tuple(s_native["optimizer_betas"]),
    )
    s_opt.param_groups[0]["base_lr"] = base_lr

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    head = receiver(
        s_model,
        student_name,
        "cam",
        classes,
        seed + int(module["head_seed_offset"]) + int(protocol["model_seed_offsets"][student_name]),
        input_samples=int(s_x_cal.shape[-1]), target_steps=int(module["target_steps"]),
    ).to(device)
    n_cal = len(split["y_cal"])
    lr_scale = max(1.0, float(module["low_shot_lr_ref_trials"]) / float(n_cal))
    head_lr = base_lr * float(module["head_lr_mult"]) * lr_scale
    s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    rng_safe = torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))
    if not rng_safe:
        raise ValueError("Head initialization changed native RNG")

    architecture = dict(
        student_parameters=sum(v.numel() for v in s_model.parameters()),
        auxiliary_parameters=sum(v.numel() for v in head.parameters()),
        teacher_probe=True,
        folding=True,
        rng_unchanged_by_head_initialization=rng_safe,
        native_classifier=type(classifier(s_model, student_name)).__name__,
        adfcnn_native_logsoftmax=(student_name == "adfcnn"),
    )
    crit = WindowClassCAMKDLoss(
        temperature=float(module["temperature"]),
        target_steps=int(module["target_steps"]),
        use_entropy_gate=bool(module["use_entropy_gate"]),
    )
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])
    history, diagnostics = [], []

    for ep in range(100):
        s_model.train()
        order = orders[ep]
        ep_maps = epoch_maps_series[ep]
        effective = effective_kd_weight(
            ep + 1,
            kd_weight=float(module["kd_weight"]),
            warmup_epochs=int(module["warmup_epochs"]),
            ramp_epochs=int(module["ramp_epochs"]),
        )
        total = 0.0
        for bi, rows in enumerate(order.split(s_batch)):
            s_opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
            _, s_maps = take(head, len(rows))
            sample = bi == 0 and (ep + 1) in p.DIAGNOSTIC_EPOCHS
            if arm == 'B':
                kd, diag = crit(ep_maps[rows], s_maps, compute_diagnostics=sample)
            else:
                kd, diag = weighted_loss(crit,ep_maps[rows],s_maps,y_b,csp[rows],arm,win_perm[rows],trial_perm,compute_diagnostics=sample)
            if sample:
                grad = gradient_probe(main_ce, effective * kd, s_model)
                diagnostics.append(
                    dict(
                        epoch=ep + 1,
                        scope="calibration_training_batch",
                        batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                        kd_loss=float(kd.detach()),
                        main_ce=float(main_ce.detach()),
                        effective_weight=effective,
                        **grad,
                        **diag,
                    )
                )
            loss = student_objective(main_ce, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite KD loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for g in s_opt.param_groups for v in g["params"]],
                s_native["clip_grad_norm"],
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite student gradient")
            s_opt.step()
            total += float(loss.detach()) * len(rows)

        apply_cosine_lr(s_opt, ep + 1, 100)
        history.append(dict(epoch=ep + 1, student_loss=total / len(labels)))
        if (ep+1)%20==0:print(arm,student_name,ep+1,flush=True)

    # Evaluate & verify exact zero-overhead folding at config-specified `alpha`
    s_model.eval()
    head.eval()
    with torch.no_grad():
        def read(model,x,original):
            vals=[]; aux=[]
            hook=classifier(model,student_name).register_forward_hook(lambda m,i,z: vals.append(z.detach().flatten(1).clone()))
            for chunk in x.split(s_batch):
                v=chunk.to(device)
                if original:
                    s_adapter.forward(model,v)
                    aux.append(take(head,len(v))[0])
                else:model(v)
            hook.remove()
            return (torch.cat(vals),torch.cat(aux)) if original else torch.cat(vals)
        a,b=read(s_model,s_x_cal,True)
        u,v=read(s_model,s_x_test,True)
        std=[float(i.double().std(unbiased=False)) for i in (a,b)]
        check(all(math.isfinite(i) and i>=1e-8 for i in std),'invalid training std')
        scale=std[0]/std[1]
        orig={k:t.clone() for k,t in head.readout.state_dict().items()}
        acc=[];ba=[];errors=[]
        y=torch.tensor(split['y_test'],device=device)
        for mult in (1.,):
            head.readout.load_state_dict({k:t*mult for k,t in orig.items()})
            for beta in (.5,):
                native=fold(s_model,head,student_name,'cam',alpha=beta)
                check(sum(t.numel() for t in native.parameters())==architecture['student_parameters'],'fold size')
                folded=read(native,s_x_test,False)
                linear=(1-beta)*u+beta*mult*v
                diff=float((folded-linear).abs().max())
                check(diff<1e-4 and torch.equal(folded.argmax(1),linear.argmax(1)),f'fold {mult} {beta} {diff}')
                errors.append(diff)
                hit=folded.argmax(1)==y
                acc.append(100*int(hit.sum())/len(y))
                ba.append(float(np.mean([100*int(hit[y==c].sum())/int((y==c).sum()) for c in range(classes)])))
                del native
        head.close()
        out.mkdir(parents=True,exist_ok=True)
        np.savez(out/'scores.tmp.npz',main_train=a.cpu().numpy(),aux_train=b.cpu().numpy(),main_val=u.cpu().numpy(),aux_val=v.cpu().numpy(),
            y_train=split['y_cal'],y_val=split['y_test'],train=cal_uids,val=split['val'])
        (out/'scores.tmp.npz').replace(out/'scores.npz')
        f.write_json(out/'train.json',dict(history=history,diagnostics=diagnostics,guard=guard.stats,model=s_trace,
            prep=s_prep,params=s_native,module=module,head_lr=head_lr,protocol=protocol,architecture=architecture,
            environment=dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,python=sys.version)))
        writejson(out/'done.json',dict(identity=ident,student=student_name,tau=tau,lam=lam,scale=scale,error=max(errors),
            acc=acc,ba=ba,main=100*int((u.argmax(1)==y).sum())/len(y),aux=100*int((v.argmax(1)==y).sum())/len(y),
            scores=f.sha(out/'scores.npz'),train_sha=f.sha(out/'train.json'),seconds=time.monotonic()-started))
        print('PASS',out,'max_err',max(errors),flush=True)

def both(fr,split,prob,device,orders,k,t,ds,s,z,cache,root):
    meta=p.read(cache/'teacher.json')
    check(meta['sha']==f.sha(cache/'targets.npy') and meta['split']==f.sha(cache.parent/'split.json'),'teacher split')
    check(meta['recipe']==f.sha(B/'wcc.yaml') and meta['orders']==f.array_sha(torch.stack(orders).numpy()) and meta['runner']==f.sha(B/'inner.py'),'teacher protocol')
    maps=torch.as_tensor(np.load(cache/'targets.npy',allow_pickle=False),device=device)
    check(maps.shape==(100,len(prob),k,4) and torch.isfinite(maps).all(),'teacher trajectory')
    csp=torch.as_tensor(prob,device=device,dtype=torch.float32)
    cfg=get('wcc')[ds]
    for a in p.STUDENTS:
        pair=t+'_'+a
        rec=cfg[pair]
        spec=p.job(pair,ds,subject=s,seed=z)
        r=ref(fr,pair,ds,s,z,a,rec['student'])
        fr['references'][p.ref_key(pair,ds,s,z)]['ce'][a]=r
        module=rec['params']
        check((module['temperature'],module['kd_weight'],rec['fusion']['mode'])==(4.,.5,'raw_equal'),'P0 lock')
        check(rec['student']['epochs']==100 and module['head_model_seed_offset']==fr['protocol']['model_seed_offsets'][a],'P0 student')
        fr['parameters'][ds][pair][spec['arm']]['module']=dict(module)
        for arm,method in [('P','csp_tkd'),('B','wcc')]:
            dest=root/t/a/method
            ident=dict(method=method,teacher=t,student=a,dataset=ds,fold=s,seed=z,
                teacher_hash=meta['sha'],orders=meta['orders'],split=meta['split'],alpha_csp=2 if arm=='P' else 0,
                config=meta['recipe'],worker=f.sha(__file__),tau=4,lam=.5,beta=.5,scale='raw')
            if not (dest/'done.json').exists():
                fit(fr,spec,device,split,k,orders,maps,csp,split['train'],dest,4.,.5,ident,arm)
            done=p.read(dest/'done.json')
            check(done['identity']==ident and done['scores']==f.sha(dest/'scores.npz') and len(done['acc'])==1,'result')
        e=[p.read(root/t/a/m/'train.json') for m in ['wcc','csp_tkd']]
        for key in ['model','module','params','architecture','head_lr','protocol','prep']:
            check(e[0][key]==e[1][key],f'paired control {key}')
        check(e[0]['model']['initial_model_sha256']==p.read(root/t/a/'kd_offline'/'done.json')['trace']['initial_model_sha256'],'initial hash')
    writejson(root/t/'complete.json',dict(teacher=t,dataset=ds,s=s,z=z,target=meta['sha'],code=f.sha(__file__)))


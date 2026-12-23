set -eu
I=/data1/llx/BigSmallcollab/migrations/wcc_p_global_inner_v1
cd "$(dirname "$0")"
sed '/^def one(/,$d;s/wcc_p_global_inner_v1/wcc_p_beta30_outer_v1/g' "$I/prep.py" >prep.py
sed -n '1,279p' "$I/worker.py" |sed '
23a from checkpoints import old,match,folder
s/for mult in (1.,scale):/for mult in (1.,):/
s/for beta in (.3,.4,.5,.6,.7):/for beta in (.5,.3):/
s/acc=\[\];ba=\[\];errors=\[\]/acc=[];ba=[];errors=[];preds=[]/
 /errors.append(diff)/a\                preds.append(folded.argmax(1).cpu().numpy())
 /        head.close()/a\        anchor=match(pair,dataset,subject,seed,split["y_test"],split["val"],u.argmax(1).cpu().numpy(),v.argmax(1).cpu().numpy(),preds[0])
s/main_train=a.cpu().numpy(),aux_train=b.cpu().numpy(),main_val=u.cpu().numpy(),aux_val=v.cpu().numpy(),/main=u.cpu().numpy(),aux=v.cpu().numpy(),b50=preds[0],b30=preds[1],/
s/y_train=split\[.y_cal.\],y_val=split\[.y_test.\],train=cal_uids,val=split\[.val.\]/y=split["y_test"],uids=split["val"]/
s/dict(identity=ident,student=student_name,tau=tau,lam=lam,scale=scale,error=max(errors),/dict(identity=ident,dataset=dataset,s=subject,z=seed,pair=pair,history=anchor,betas=[.5,.3],student=student_name,tau=tau,lam=lam,scale=1,error=max(errors),/
' >worker.py
cat worker_tail >>worker.py
sed -e "s@    return W/'runs'.*@    return W/'runs'/(t+'_'+a)/d/f's{s}_seed{z}'@" -e 's/len(live)<6/len(live)<4/' -e '/workers={\*\*active_workers()/a\                for q in Path("/proc").glob("[0-9]*/cmdline"):\n                    try:\n                        av=q.read_bytes().decode().split(chr(0))\n                        if "--gpu" in av and any(arg.endswith("/worker.py") for arg in av): workers[int(q.parent.name)]=dict(gpu=int(av[av.index("--gpu")+1]))\n                    except (OSError,ValueError,IndexError,UnicodeError):pass' "$I/dispatch.py" >dispatch.py
cat queue_tail >>dispatch.py


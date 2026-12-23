"""Scalar-only feasibility QC for calibration-training EEG perturbation operators."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv, hashlib, json
from pathlib import Path
import numpy as np
from experiments.bidir.eeg_controlled_interventions_001 import select_trials,open_source,load_trial,make_pair,CHANNELS
from experiments.storage import require_report_output

ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/mi_evidence_design_001_v1/operators")
REP=Path("results/mi_evidence_design_001_v1/operators")
OPS=(("F",(0,)),("P",range(4)),("T",range(4)),("W",range(4)),("S",(0,)))
DOSES=(.05,.10)
EPS=1e-12

def rms(a): return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
def band_power(x,lo,hi):
    u=x-x.mean(axis=-1,keepdims=True); f=np.fft.rfftfreq(u.shape[-1],1/250)
    p=np.abs(np.fft.rfft(u,axis=-1))**2
    return float(p[:,(f>=lo)&(f<hi)].sum())
def leak(delta,bands):
    f=np.fft.rfftfreq(delta.shape[-1],1/250); keep=np.zeros_like(f,dtype=bool)
    for lo,hi in bands: keep|=(f>=lo)&(f<hi)
    p=np.abs(np.fft.rfft(delta,axis=-1))**2
    return float(p[:,~keep].sum()/max(p.sum(),EPS))
def cs_error(a,b):
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True)
    f=np.fft.rfftfreq(a.shape[-1],1/250);k=(f>=8)&(f<30)
    A=np.fft.rfft(a,axis=-1)[:,k];B=np.fft.rfft(b,axis=-1)[:,k]
    ga=np.einsum("if,jf->ijf",A,A.conj());gb=np.einsum("if,jf->ijf",B,B.conj())
    return float(np.linalg.norm(gb-ga)/max(np.linalg.norm(ga),EPS))
def edge_stats(u,v,ix):
    ix=[i for i in ix if 1<=i<u.shape[-1]]
    if not ix:return 0.,0.
    ix=np.asarray(ix,dtype=int); du=np.diff(u,axis=-1);dv=np.diff(v,axis=-1)
    s=max(rms(du),EPS)
    return rms(dv[:,ix-1])/s,rms((dv-du)[:,ix-1])/s
def measure(x,y,op,side,var):
    u=x-x.mean(axis=1,keepdims=True);v=y-y.mean(axis=1,keepdims=True);d=v-u; raw_delta=y-x
    m={"delta_rms_over_input":rms(raw_delta)/max(rms(u),EPS)}
    if op=="F":
        lo,hi=(8,13) if side=="A" else (13,30)
        m["target_band_power_ratio"]=band_power(v,lo,hi)/max(band_power(u,lo,hi),EPS)
        m["out_of_target_delta_energy_fraction"]=leak(d,[(lo,hi)])
    elif op=="P":
        f=np.fft.rfftfreq(1000,1/250);k=(f>=8)&(f<30)
        U=np.fft.rfft(u,axis=-1);V=np.fft.rfft(v,axis=-1)
        m["band_amplitude_relative_error"]=float(np.linalg.norm(np.abs(V[:,k])-np.abs(U[:,k]))/max(np.linalg.norm(np.abs(U[:,k])),EPS))
        m["cross_spectral_relative_error"]=cs_error(u,v)
        m["out_of_band_delta_energy_fraction"]=leak(d,[(8,30)])
    elif op=="T":
        hard=list(range(50,1000,50))
        neighborhood=sorted(set(i+o for i in hard for o in range(-5,6) if 0<i+o<1000))
        br,bj=edge_stats(u,v,neighborhood)
        m["segment_boundary_step_ratio"]=br;m["added_boundary_jump_over_input_step"]=bj
    elif op=="W":
        mask=np.zeros(1000,dtype=bool)
        if side=="A": mask[var*250:(var+1)*250]=True
        else:
            for sec,L in enumerate((62,63,62,63)):
                o=int(np.floor(var*(250-L)/3));mask[sec*250+o:sec*250+o+L]=True
        m["outside_window_residual_ratio"]=float(np.linalg.norm(raw_delta[:,~mask])/max(np.linalg.norm(raw_delta),EPS))
        m["suppressed_window_rms_fraction"]=float(np.linalg.norm(raw_delta[:,mask])/max(np.linalg.norm(u[:,mask]),EPS))
        edges=[]
        idx=np.flatnonzero(mask)
        if len(idx):
            edges.extend([int(idx[0]),int(idx[-1]+1)])
            edges.extend(int(idx[j]) for j in range(1,len(idx)) if idx[j]!=idx[j-1]+1)
            edges.extend(int(idx[j-1]+1) for j in range(1,len(idx)) if idx[j]!=idx[j-1]+1)
        expanded=sorted(set(i+o for i in edges for o in range(-5,6) if 0<i+o<1000))
        br,bj=edge_stats(u,v,expanded)
        m["window_boundary_step_ratio"]=br;m["added_boundary_jump_over_input_step"]=bj
    elif op=="S":
        names=("C3","C4") if side=="A" else ("P1","P2")
        ids=[CHANNELS.index(c) for c in names];other=[i for i in range(22) if i not in ids]
        m["outside_channel_residual_ratio"]=float(np.linalg.norm(raw_delta[other])/max(np.linalg.norm(raw_delta),EPS))
        m["target_channel_delta_over_target_rms"]=float(np.linalg.norm(raw_delta[ids])/max(np.linalg.norm(u[ids]),EPS))
    return m
def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="raise");w.writeheader();w.writerows(rows)
def synth_check():
    t=np.arange(1000)/250;rng=np.random.default_rng(82015)
    x=np.stack([30*np.sin(2*np.pi*(9+i*.1)*t)+12*np.sin(2*np.pi*20*t)+rng.normal(0,5,1000) for i in range(22)])
    n=0
    for op,vs in OPS:
      for v in vs:
        a,b,_=make_pair(x,op,"synthetic",v,0.)
        assert np.array_equal(a,x) and np.array_equal(b,x)
        n+=1
        for dose in DOSES:
          a,b,q=make_pair(x,op,"synthetic",v,dose)
          assert np.isfinite(a).all() and np.isfinite(b).all()
          assert abs(q["ratio_a"]-q["ratio_b"])<1e-9
          assert q["ratio_a"]<=dose+1e-9
          n+=1
    return n
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    picked=select_trials()
    if len(picked)!=27:raise ValueError("Need 27 pure training samples")
    xmap=open_source()
    rows=[];selection=[]
    try:
      for q in picked:
        x=load_trial(xmap,q)
        uid_hash=hashlib.sha256(q["uid"].encode()).hexdigest()
        selection.append(dict(subject=int(q["subject"]),uid_sha256=uid_hash,array_row=int(q["array_row"]),
              source_row=int(q["source_row"]),waveform_sha256=q["waveform_sha256"]))
        for op,vs in OPS:
          for var in vs:
            for dose in DOSES:
              a,b,info=make_pair(x,op,q["uid"],var,dose)
              for side,y in (("A",a),("B",b)):
                mm=measure(x,y,op,side,var)
                rows.append(dict(subject=int(q["subject"]),uid_sha256=uid_hash,operator=op,variant=var,
                    side=side,dose=dose,actual_r=info["r"],ratio_a=info["ratio_a"],ratio_b=info["ratio_b"],
                    scale_a=info["scale_a"],scale_b=info["scale_b"],phase_angle=info["angle"],**mm))
      nsynt=synth_check()
      summaries=[]
      for op,_ in OPS:
       for side in ("A","B"):
        for dose in DOSES:
         rr=[z for z in rows if z["operator"]==op and z["side"]==side and z["dose"]==dose]
         fields=[k for k,v in rr[0].items() if k not in ("subject","uid_sha256","operator","variant","side","dose") and isinstance(v,(int,float))]
         s=dict(operator=op,side=side,dose=dose,n=len(rr),attained=sum(z["actual_r"]>=dose-1e-9 for z in rr),
           mean_actual_r=float(np.mean([z["actual_r"] for z in rr])),min_actual_r=float(np.min([z["actual_r"] for z in rr])),
           max_actual_r=float(np.max([z["actual_r"] for z in rr])),
           pair_gap_max=float(max(abs(z["ratio_a"]-z["ratio_b"]) for z in rr)))
         for k in fields:
          if k not in ("actual_r","ratio_a","ratio_b","scale_a","scale_b","phase_angle"):
           s["mean_"+k]=float(np.mean([z[k] for z in rr]))
         summaries.append(s)
      write_csv(ROOT/"qc_rows.csv",rows);write_csv(ROOT/"selection_audit.csv",selection)
      write_csv(ROOT/"summary.csv",summaries)
      write_csv(require_report_output(REP/"summary.csv"),summaries)
      audit=dict(scope="calibration pure-training only",n_trials=27,subjects=9,selected_seed=666,
        excluded_validation_seeds=[666,667,668],validation_uids_excluded=324,channels=22,fs_hz=250,
        source_array_shape=list(xmap.shape),hash_points_verified=1001,transformed_points=1000,
        doses=list(DOSES),operator_configs={"F":1,"P":4,"T":4,"W":4,"S":1},
        selection="whitelist UIDs intersect seed-666 train UIDs after excluding union of three-seed validation UIDs; first three lexicographic UIDs per subject",
        saved_raw_or_perturbed_waveforms=False,model_training_or_inference=False,
        scalar_qc_rows=len(rows),synthetic_assertions=nsynt)
      require_report_output(REP/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
      write_report(summaries,nsynt)
      print("QC_COMPLETE",json.dumps(dict(samples=27,rows=len(rows),summary_rows=len(summaries),
          synthetic_assertions=nsynt,attained={z["operator"]+z["side"]+"_"+str(z["dose"]):[z["attained"],z["n"]] for z in summaries}),allow_nan=False),flush=True)
    finally: del xmap
def write_report(ss,nsynt):
    def get(op,side,d):return next(z for z in ss if z["operator"]==op and z["side"]==side and z["dose"]==d)
    lines=["# MI纯训练EEG干预算子可行性预检","","## 范围与限制","",
    "仅用校准集纯训练数据：每人3条 seed 666 训练 UID，共27条。UID 来自白名单与三种子特征 NPZ 中的 UID 数组；排除所有 666/667/668 验证 UID。通过已验证 array_row 直接 mmap，核对历史波形哈希。哈希涵盖1001点，核验读取1001点，实际变换严格只用前1000点和22通道，采样率250Hz。只落盘哈希及标量QC，不保存任何原始或扰动波形。不训练、不运行模型，也不读取外层测试。","",
    "每条先按通道减去时间均值，候选扰动加回原始波形。线性变换的两侧都按共同范数 r 缩小、不放大，r=min(目标剂量, A候选相对去均值输入L2范数, B候选相对去均值输入L2范数)。核查5%及10%剂量。剂量达标表示 r 达到目标值。","",
    "## 算子参数","",
    "- F：全通道 rFFT，A衰减μ 8–13Hz，B衰减β 13–30Hz。边缘各0.5Hz余弦平滑，带内最大衰减50%。F每试次1对。",
    "- P：8–30Hz相位旋转，逐频随机符号且所有通道共享；对照为同一频带所有频率同方向。0.5Hz余弦边沿。角幅以共同值二分至不超过π/2以匹配两侧剂量。两个固定随机符号基向量各做正向与反向，合计4对。此定义直接旋转复谱，保留各通道幅谱及跨通道互谱。",
    "- T：每秒5个50点即200ms片段，所有通道同步。处理侧为随机非循环排列且无固定点，对照侧为窗内循环移位。片段两端各5点即20ms余弦淡变后与原信号软混合，4个可复用配置。",
    "- W：目标遮挡到各通道时间均值。处理侧连续遮挡一个1秒窗，对照侧在每秒遮挡位置配对，长度依次62/63/62/63点，起点 floor(j*(250-L)/3)，总计250点。两侧遮挡边缘各5点即20ms余弦淡变，4个固定位置配置。",
    "- S：处理侧同时将C3/C4替换为同期其余20通道均值；对照侧同样处理P1/P2。每试次1对。",
    "",
    "## 配对剂量及主要QC","",
    "| 算子侧 | 5%到达 | 平均实际r | 10%到达 | 平均实际r | 5%目标/泄漏诊断 | 10%目标/泄漏诊断 |","|---|---:|---:|---:|---:|---|---|"]
    def diag(op,z):
     if op=="F":return "目标带功率比 %.3f; 带外能量 %.2g"%(z["mean_target_band_power_ratio"],z["mean_out_of_target_delta_energy_fraction"])
     if op=="P":return "幅谱差 %.2g; 互谱差 %.2g; 带外能量 %.2g"%(z["mean_band_amplitude_relative_error"],z["mean_cross_spectral_relative_error"],z["mean_out_of_band_delta_energy_fraction"])
     if op=="T":return "边界步长比 %.3f; 新增阶跃 %.3f"%(z["mean_segment_boundary_step_ratio"],z["mean_added_boundary_jump_over_input_step"])
     if op=="W":return "窗外残差 %.2g; 窗内变化比 %.3f; 新增阶跃 %.3f"%(z["mean_outside_window_residual_ratio"],z["mean_suppressed_window_rms_fraction"],z["mean_added_boundary_jump_over_input_step"])
     return "非目标通道残差 %.2g; 目标通道变化比 %.3f"%(z["mean_outside_channel_residual_ratio"],z["mean_target_channel_delta_over_target_rms"])
    for op,_ in OPS:
     for side in ("A","B"):
      a=get(op,side,.05);b=get(op,side,.10)
      lines.append("| %s-%s | %d/%d | %.4f | %d/%d | %.4f | %s | %s |"%(op,side,a["attained"],a["n"],a["mean_actual_r"],b["attained"],b["n"],b["mean_actual_r"],diag(op,a),diag(op,b)))
    lines += ["","配对缩放后A/B的r最大差为各组摘要中的pair_gap_max。T/W在每个窗边缘前后5点的一阶差分区域检查拼接阶跃，按局部输入差分RMS归一化，并报告新增阶跃。W的窗外残差依据实际输出减输入计算，预期应为数值零。P报告带内幅谱及互谱相对误差和带外扰动能量。F报告目标带功率比及目标带外泄漏。W/S分别报告窗外和非目标通道残差。","",
    "固定合成信号上的零剂量身份、有限输出、配对剂量一致和不超过目标剂量检查通过，共%d项断言。"%nsynt,"",
    "本预检只判断算子是否可实现及幅度是否可匹配，不评估模型响应。样本量为27条内训练试次，幅度配平可能降低局部目标强度，淡变使T/W变成软操作。","",
    "逐试次仅标量QC及UID哈希保存在外部结果目录。报告目录只保存汇总CSV、报告和不含UID的审计JSON。"]
    require_report_output(REP/"report.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()

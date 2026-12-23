from checkpoints import *
from experiments.distill.run_fewshot_structure_kd import _split_subject
from data.loso_source import load_dataset_subjects
if __name__=='__main__':
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    fr=p.read(p.ROOT/'frozen.json')
    protocol=fr['protocol']
    subjects=list(map(int,sys.argv[1:]))
    src=load_dataset_subjects(ds,subjects)
    for s in subjects:
        for z in [668,667,666]:
            if (W/'runs'/'cbramod_ifnet'/ds/f's{s}_seed{z}'/'done.json').exists():continue
            split=_split_subject(src,ds,s,z,protocol['calibration_fraction'],protocol['test_fraction'])
            tr=split['trial_uid_cal'].tolist()
            te=split['trial_uid_test'].tolist()
            rec=fr['splits'][f'{ds}:{s}:{z}']
            assert tr==rec['calibration_uids'] and f.uid_hash(te)==rec['test_uid_sha256']
            assert src.source_manifest_sha256==rec['source_manifest_sha256']
            for a in p.STUDENTS:
                ad=adapter(a,ds,22,torch.device('cpu'))
                x=prepare_input(a,ds,split,ad)[1]
                for t in p.TEACHERS:one(t,a,s,z,split,te,ad,x)
            print('PASS',s,z,flush=True)
    print('COMPLETE',flush=True)


"""Run the same tuning algorithm in an isolated 100-epoch experiment namespace."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'

import argparse
import hashlib
from pathlib import Path


def configure():
    from experiments.bidir import tune_fewshot_protocol as protocol
    protocol.CONFIG=protocol.ROOT/'configs/experiments/fewshot_dml_ds_tuning_100ep_v1.yaml'
    original=protocol.fingerprint
    def fingerprint():
        values=original()
        values[str(Path(__file__).relative_to(protocol.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return values
    protocol.fingerprint=fingerprint
    return protocol


def report_with_actual_budgets(report):
    original=report.workbook
    def workbook(cfg,values,teacher):
        book=original(cfg,values,teacher)
        for sheet in book:
            for row in sheet:
                for cell in row:
                    if isinstance(cell.value,str) and '教师训练轮数 MIRepNet/CBraMod=20' in cell.value:
                        cell.value=('这些测试数据此前已被查看，结果属于开发性调参；'
                                    '本实验 MIRepNet、CBraMod 的教师及配对学生均训练 100 epoch。')
        return book
    report.workbook=workbook


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path);parser.add_argument('--gpu',type=int)
    parser.add_argument('--stop-after',type=int);args=parser.parse_args()
    protocol=configure()
    if args.folder is not None:
        if args.gpu is None:parser.error('Worker requires --gpu')
        from experiments.bidir import tune_fewshot_worker as worker
        from experiments.storage import require_external_output
        import fcntl,json
        folder=require_external_output(args.folder)
        if args.stop_after and not json.loads((folder/'task.json').read_text())['smoke']:
            parser.error('Stop-after is only for smoke validation')
        with (folder/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker.run(folder,args.gpu,args.stop_after)
        return
    from experiments.bidir import tune_fewshot_queue as queue
    from experiments.bidir import tune_fewshot_report as report
    from experiments.bidir.tuning_resources import install
    cfg=protocol.cfg_load();_,reports=protocol.roots(cfg)
    queue.MODULE='experiments.bidir.launch_tuning_100'
    install(queue,cfg);report_with_actual_budgets(report)
    protocol.report_json(reports,'resource_dispatch.json',{'policy':'least_compute_processes_with_shared_dispatch_lock',
        'max_workers_global':10,'cpu_threads_per_worker':1,'logical_cpus':os.cpu_count(),
        'gpu_process_limit':3,'configuration_namespace':'100_epoch_supplement',
        'resource_scheduler_sha256':hashlib.sha256((protocol.ROOT/'experiments/bidir/tuning_resources.py').read_bytes()).hexdigest()})
    queue.main()


if __name__=='__main__':main()

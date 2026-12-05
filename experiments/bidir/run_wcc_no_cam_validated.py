"""Run unchanged frozen numerical WCC code with the versioned completion reader."""
# Import the original runner first: its thread environment limits precede NumPy.
from experiments.bidir import run_window_class_cam_kd as runner
from experiments.bidir import wcc_no_cam_protocol as p
from experiments.bidir.wcc_no_cam_validation import install, verify_policy

if __name__ == '__main__':
    verify_policy(p.read(p.ROOT/'frozen.json'))
    install()
    runner.main()

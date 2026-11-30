"""mtp_transfer: the MTP evaluation step of experiments/evaluation, with the learned PushT rewards of AIRL, TRIRL and
SPIRL as the MTP cost.

    rewards.py           the learned reward of a checkpoint, from each algorithm's own reward network
    poses.py             random T start poses, one per seed (the same sampler as the policy evaluation)
    mtp_runner.py        MTP rollouts with the reward as cost (controller settings of experiments/evaluation)
    run_mtp_transfer.py  every PushT training run of the chosen algorithms -> mtp_results.csv + summaries
    run_mtp_transfer.sh  launcher: seeds, algorithms, checkpoint, success rule
    mtp_dependencies/    the copied hydrax package (MTP + Push-T Franka task, taking a learned reward)

The modules import each other by plain name (as experiments/evaluation does), so this folder is put on the path.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

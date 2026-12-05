# The policy network is SPIRL's; experiments/evaluation/eval_common.py imports <algorithm>.policy by the checkpoint's name
from trust_region_irl.algorithms.spirl.flax_full_jit.policy import *  # noqa: F401,F403
from trust_region_irl.algorithms.spirl.flax_full_jit.policy import get_policy, Policy  # noqa: F401

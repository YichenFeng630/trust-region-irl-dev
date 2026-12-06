"""The PushT expert demos (pusht_mtp_random_200_episodes.npz) as episodes.

The file stores transitions (states, next_states) of 200 successful MTP episodes back to back. An episode ends where the next
transition does not start from the previous next_state; its true final state (the one that met the success test) is the last
next_state. The env auto-resets at that step, so rendered rollouts must not take the frame after it.
"""
from pathlib import Path

import numpy as np

DEMOS = Path(__file__).resolve().parents[3] / "trirl_dataset" / "rl_expert" / "pusht_mtp_random_200_episodes.npz"


def demo_episodes(path=DEMOS):
    """A list of (T + 1, 24) observation arrays: the T states of each episode, then its true final state."""
    d = np.load(path)
    s, ns = d["states"], d["next_states"]
    ends = np.nonzero(np.any(np.abs(s[1:] - ns[:-1]) > 1e-6, axis=1))[0].tolist() + [len(s) - 1]
    starts = [0] + [e + 1 for e in ends[:-1]]
    return [np.concatenate([s[a:b + 1], ns[b:b + 1]]) for a, b in zip(starts, ends)]

"""Read a saved model archive (best/latest.model.zip) as numpy arrays plus its config_algorithm.json, outside the
training loop (as experiments/evaluation/plot_rewards.py's load_checkpoint, which lives outside the package)."""
import json
import os
import shutil
import tempfile

import jax
import numpy as np
import orbax.checkpoint


def read_checkpoint(path):
    """(checkpoint tree as numpy arrays, config_algorithm.json as a dict or {})."""
    tmp = tempfile.mkdtemp()
    try:
        shutil.unpack_archive(path, tmp, "zip")
        config_file = os.path.join(tmp, "config_algorithm.json")
        config = json.load(open(config_file)) if os.path.exists(config_file) else {}
        checkpointer = orbax.checkpoint.PyTreeCheckpointer()
        meta = checkpointer.metadata(tmp)
        meta = getattr(meta, "item_metadata", meta)
        meta = getattr(meta, "tree", meta)
        restore_args = jax.tree.map(lambda _: orbax.checkpoint.RestoreArgs(restore_type=np.ndarray), meta,
                                    is_leaf=lambda x: hasattr(x, "shape"))
        checkpoint = checkpointer.restore(tmp, restore_args=restore_args)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return checkpoint, config

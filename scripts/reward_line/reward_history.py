"""SPIRL reward history (algorithm.save_reward_history=True): load it, recompute rewards from it, and check it against training.

The run writes models/reward_history/init.npz (encoder and thetas before TRIRL iteration 1) and block_<b>.npz per eval/save block
(leading axis: the block's iterations). Iteration i (1-based) stores the encoder z_i after its discriminator update, theta_disc_i,
theta_corr_i (after the correction), eta_i, step_i = epsilon / (1 + eta_i), and a probe batch of rollout states with
    probe_reward_ppo    = entropy_coef * ((1 - epsilon) * z_{i-1}(s) . theta_corr_{i-1} + epsilon * beta * z_i(s) . theta_disc_i)
                          (the learned reward PPO trained on in iteration i, before any env-reward mix)
    probe_reward_ppo_absorbing   the same on the next states (absorbing-state value), 0 without absorbing-state handling
    probe_reward_export = entropy_coef * z_i(s) . theta_corr_i  (the reward a frozen export after iteration i gives; retraining uses this)

    python scripts/reward_line/reward_history.py check [--jax] RUN_DIR      RUN_DIR = experiments/runs/<project>/<exp>/<run>
recomputes every probe reward from the stored parameters, checks the correction recursion, models/theta_matrix.npy, and that the
last iteration equals the corrected reward in models/latest.model.zip. Default: numpy in float64, independent of the flax code; it
differs from training by the GPU's float32 matmul precision (~1e-3 relative on an RTX 3090, which uses TF32), so its tolerance is 5e-3.
--jax: the training's own flax encoder (byol.BYOL) under jit on the default device; on the training GPU type it must agree to 1e-4.
"""
import glob, json, os, shutil, sys, tempfile, zipfile
import numpy as np

ENCODER = ("online_enc1", "online_enc_norm", "online_enc2", "online_enc3")


def load_history(run_dir):
    """-> (init, hist, meta): init = {"encoder.<layer>.<param>": array, "theta_corr", "theta_disc"}; hist = the same keys plus
    iteration, eta, step and the probe arrays, stacked over all iterations in order; meta = the run's constants."""
    d = os.path.join(run_dir, "models", "reward_history")
    init = dict(np.load(os.path.join(d, "init.npz")))
    blocks = sorted(glob.glob(os.path.join(d, "block_*.npz")))
    if not blocks:
        raise FileNotFoundError(f"no block_*.npz in {d}")
    parts = [dict(np.load(b)) for b in blocks]
    keys = [k for k in parts[0] if not k.startswith("meta.")]
    hist = {k: np.concatenate([p[k] for p in parts], 0) for k in keys}
    meta = {k[5:]: parts[0][k] for k in parts[0] if k.startswith("meta.")}
    order = np.argsort(hist["iteration"])
    hist = {k: v[order] for k, v in hist.items()}
    return init, hist, meta


def encoder_params(tree, i=None):
    """Encoder parameters of iteration i (index into the stacked history) or of init (i=None)."""
    pick = (lambda v: v) if i is None else (lambda v: v[i])
    return {layer: {p: pick(tree[f"encoder.{layer}.{p}"]) for p in ("kernel", "bias", "scale") if f"encoder.{layer}.{p}" in tree} for layer in ENCODER}


def z(enc, states, input_indices):
    """The online encoder of byol.BYOL in numpy (float64): Dense, LayerNorm (eps 1e-6), relu, Dense, relu, Dense."""
    x = np.asarray(states, np.float64)[..., np.asarray(input_indices)]
    h = x @ enc["online_enc1"]["kernel"] + enc["online_enc1"]["bias"]
    m, v = h.mean(-1, keepdims=True), h.var(-1, keepdims=True)
    h = (h - m) / np.sqrt(v + 1e-6) * enc["online_enc_norm"]["scale"] + enc["online_enc_norm"]["bias"]
    h = np.maximum(h, 0)
    h = np.maximum(h @ enc["online_enc2"]["kernel"] + enc["online_enc2"]["bias"], 0)
    return h @ enc["online_enc3"]["kernel"] + enc["online_enc3"]["bias"]


def restore_checkpoint(path):
    import jax, orbax.checkpoint
    d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(path)))
    try:
        zipfile.ZipFile(path).extractall(d)
        cp = orbax.checkpoint.PyTreeCheckpointer()
        md = cp.metadata(d); md = getattr(md, "item_metadata", md); md = getattr(md, "tree", md)
        ra = jax.tree_util.tree_map(lambda _: orbax.checkpoint.RestoreArgs(restore_type=np.ndarray), md)
        return cp.restore(d, restore_args=ra)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def make_dot_jax(input_indices, obs_dim, act_dim):
    """dot(enc, theta, states, actions) = z(s) . theta exactly as training computes it: byol.BYOL._reward vmapped over samples
    (spirl.py _get_log_density_ratio), jitted, float32, on the default device. The projector / predictor parameters it also needs
    are dummies from init: _reward only returns z . theta, so they do not enter the result."""
    import jax, jax.numpy as jnp
    from trust_region_irl.algorithms.spirl.flax_full_jit.byol import BYOL
    module = BYOL(input_indices=tuple(int(i) for i in input_indices))
    template = module.init(jax.random.PRNGKey(0), jnp.zeros((obs_dim,)), jnp.zeros((act_dim,)), jnp.zeros((obs_dim,)))
    f = jax.jit(jax.vmap(lambda params, x, a: module.apply(params, x, a, method=module._reward), in_axes=(None, 0, 0)))
    def dot(enc, theta, states, actions):
        params = {"params": {**template["params"], **{layer: {k: jnp.asarray(v) for k, v in enc[layer].items()} for layer in ENCODER},
                             "theta": jnp.asarray(theta)}}
        return np.asarray(f(params, jnp.asarray(states, jnp.float32), jnp.asarray(actions, jnp.float32))).reshape(-1)
    return dot


def check(run_dir, rtol=None, backend="numpy"):
    init, h, meta = load_history(run_dir)
    ec, eps, beta, idx = float(meta["entropy_coef"]), float(meta["epsilon"]), float(meta["beta"]), meta["input_indices"]
    if backend == "jax":
        dot = make_dot_jax(idx, h["probe_states"].shape[-1], h["probe_actions"].shape[-1])
    else:
        dot = lambda enc, theta, states, actions: z(enc, states, idx) @ theta
    rtol = rtol if rtol is not None else (1e-4 if backend == "jax" else 5e-3)
    n = len(h["iteration"])
    report = {"backend": backend, "rtol": rtol, "iterations": n, "first": int(h["iteration"][0]), "last": int(h["iteration"][-1]), "probe_size": int(h["probe_states"].shape[1])}
    ok = bool(np.array_equal(h["iteration"], np.arange(h["iteration"][0], h["iteration"][0] + n)))
    report["iterations_contiguous"] = ok

    def rel(a, b):   # max |a - b| relative to the largest |b|
        return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12))

    err_ppo, err_abs, err_exp, err_rec, cancel = [], [], [], [], []
    prev_enc, prev_corr = encoder_params(init), init["theta_corr"]
    for i in range(n):
        enc, td, tc = encoder_params(h, i), h["theta_disc"][i], h["theta_corr"][i]
        s, ns, a = h["probe_states"][i], h["probe_next_states"][i], h["probe_actions"][i]
        ppo = ec * ((1 - eps) * dot(prev_enc, prev_corr, s, a) + eps * beta * dot(enc, td, s, a))
        err_ppo.append(rel(ppo, h["probe_reward_ppo"][i]))
        if bool(meta["handle_absorbing_states"]):
            ppo_abs = ec * ((1 - eps) * dot(prev_enc, prev_corr, ns, a) + eps * beta * dot(enc, td, ns, a))
            err_abs.append(rel(ppo_abs, h["probe_reward_ppo_absorbing"][i]))
        err_exp.append(rel(ec * dot(enc, tc, s, a), h["probe_reward_export"][i]))
        # cancellation in z . theta: sum_j |z_j theta_j| over |sum_j z_j theta_j| (largest over the probe); float32 rounding of z is amplified by it
        zz = z(enc, s, idx)
        cancel.append(float(np.max(np.abs(zz) @ np.abs(tc)) / max(np.max(np.abs(zz @ tc)), 1e-12)))
        step = h["step"][i]
        err_rec.append(rel((1 - step) * prev_corr + step * beta * td, tc))
        if not np.isclose(step, eps / (1 + h["eta"][i]), rtol=1e-6):
            ok = False
        prev_enc, prev_corr = enc, tc
    report.update({"max_rel_err_reward_ppo": max(err_ppo), "max_rel_err_reward_ppo_absorbing": max(err_abs) if err_abs else None,
                   "max_rel_err_reward_export": max(err_exp), "max_rel_err_theta_corr_recursion": max(err_rec),
                   "cancellation_factor_export": max(cancel)})
    ok &= max(err_ppo) < rtol and max(err_exp) < rtol and max(err_rec) < rtol and (not err_abs or max(err_abs) < rtol)

    tm = os.path.join(run_dir, "models", "theta_matrix.npy")
    if os.path.exists(tm):
        T = np.load(tm)
        report["theta_matrix_rows"] = int(T.shape[0])
        report["theta_matrix_equal"] = bool(T.shape == h["theta_corr"].shape and np.array_equal(T, h["theta_corr"]))
        ok &= report["theta_matrix_equal"]
    ck = os.path.join(run_dir, "models", "latest.model.zip")
    if os.path.exists(ck):
        p = restore_checkpoint(ck)["corrected_reward"]["params"]["params"]
        last = encoder_params(h, n - 1)
        same = np.array_equal(p["theta"], h["theta_corr"][-1]) and all(
            np.array_equal(p[layer][k], last[layer][k]) for layer in ENCODER for k in last[layer])
        report["latest_checkpoint_equals_last_iteration"] = bool(same)
        ok &= same
    report["pass"] = bool(ok)
    return report


if __name__ == "__main__":
    args = sys.argv[1:]
    use_jax = "--jax" in args
    args = [a for a in args if a != "--jax"]
    if len(args) != 2 or args[0] != "check":
        sys.exit(__doc__)
    r = check(args[1], backend="jax" if use_jax else "numpy")
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["pass"] else 1)

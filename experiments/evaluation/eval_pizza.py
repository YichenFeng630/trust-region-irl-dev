"""Pizza final evaluation: the fixed pizza with the tool starting at its centre has no randomness, so one episode with the
deterministic policy (mean action) is the whole evaluation. The episode runs in eval mode, i.e. without the wander cut, so
the full horizon is shown; the step where a training cut (beyond the rim + wander_margin for wander_hold_s while spreading)
would have ended it is recorded and marked. Output: a paper figure (PNG and PDF) of the tool path coloured by time and the
coverage over the episode; no video."""
import csv
import json

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_common import build_env, load_checkpoint, make_policy_step



def evaluate(checkpoint, env_args, out_dir, **_):
    ckpt, config = load_checkpoint(checkpoint)
    env, env_config = build_env("pizza_dr_mjx", env_args, 1)
    if env.fixed_pizza is None or not env.start_at_centre:
        raise ValueError("the pizza final evaluation assumes the fixed pizza with the tool starting at its centre (one deterministic episode)")
    cx, cy, R = env.fixed_pizza
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 1), True)   # eval mode: no wander cut
    state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=x.dtype), state)
    step = make_policy_step(env, config, ckpt["policy"]["params"])

    qpos, xy, cov, landed, off = [np.asarray(state.data.qpos)[0]], [], [], [], []
    end = None
    for t in range(env.horizon):
        state = step(state)
        done = bool(np.asarray(state.terminated | state.truncated)[0])
        xy.append(np.asarray(state.actual_next_observation)[0, :2])   # obs starts with the tool x, y (post-step)
        cov.append(float(np.asarray(state.info["rollout/coverage" if done else "env_info/coverage"])[0]))
        landed.append(float(np.asarray(state.info["env_info/touched_down"])[0]) > 0.5)
        off.append(float(np.asarray(state.info["env_info/off_pizza"])[0]))
        if done:
            end = {key: float(np.asarray(state.info[key])[0]) for key in ("rollout/episode_return", "rollout/task_score", "rollout/coverage", "rollout/diverged", "rollout/episode_length", "rollout/off_pizza_frac")}
            break
        qpos.append(np.asarray(state.data.qpos)[0])
    xy, cov, landed, off = np.array(xy), np.array(cov), np.array(landed), np.array(off)
    T = len(cov)

    hold = int(round(env.wander_hold_s * env.CONTROL_FREQ))   # first step a training cut would have fired
    run, cut_step = 0, -1
    for t in range(T):
        run = run + 1 if (landed[t] and off[t] > env.wander_margin) else 0
        if run >= hold:
            cut_step = t
            break
    first = lambda thr: int(np.argmax(cov >= thr)) + 1 if (cov >= thr).any() else -1
    summary = {"checkpoint": str(checkpoint), "algorithm": config["name"], "n_episodes": 1, "pizza": f"{cx:.4f},{cy:.4f},{R:.3f}",
               "coverage": end["rollout/coverage"], "task_score": end["rollout/task_score"], "return": end["rollout/episode_return"],
               "diverged": end["rollout/diverged"], "episode_length": end["rollout/episode_length"], "off_pizza_frac": end["rollout/off_pizza_frac"],
               "coverage_at_25pct": float(cov[min(T, env.horizon // 4) - 1]), "coverage_at_50pct": float(cov[min(T, env.horizon // 2) - 1]),
               "coverage_at_75pct": float(cov[min(T, 3 * env.horizon // 4) - 1]),
               "steps_to_50pct_coverage": first(0.5), "steps_to_90pct_coverage": first(0.9),
               "would_be_cut": int(cut_step >= 0), "cut_step": cut_step, "coverage_at_cut": float(cov[cut_step]) if cut_step >= 0 else float("nan")}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "trajectory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "tool_x_m", "tool_y_m", "coverage", "spreading", "off_pizza_m"])
        for t in range(T):
            w.writerow([t + 1, xy[t, 0], xy[t, 1], cov[t], int(landed[t]), off[t]])
    rows = [{"step": t + 1, "tool_x_cm": float(100 * (xy[t, 0] - cx)), "tool_y_cm": float(100 * (xy[t, 1] - cy)), "coverage": float(cov[t])} for t in range(0, T, 10)]

    images = [plot_episode(xy, cov, landed, cut_step, (cx, cy, R), env, summary, f"{config['name']}  ·  {checkpoint.name}", out_dir)]
    return summary, rows, images, []


# Paper figure: the tool path on the pizza coloured by time (one-hue sequential ramp, light = early, dark = late) and the
# coverage over the episode. Colours from the dataviz reference palette (blue sequential ramp 250 -> 700, inks, hairline grid).
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK1, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
PIZZA_FILL, SAUCE_FILL, PIZZA_EDGE = "#f4ece0", "#f7e1da", "#b9a88f"


def plot_episode(xy, cov, landed, cut_step, pizza, env, summary, title, out_dir):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    cx, cy, R = pizza
    T = len(cov)
    t_s = np.arange(1, T + 1) / env.CONTROL_FREQ
    p = (xy - [cx, cy]) * 100
    Rc, crust, margin = R * 100, env.CRUST * 100, env.wander_margin * 100
    cmap = LinearSegmentedColormap.from_list("time", RAMP)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK1,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig = plt.figure(figsize=(9.6, 4.4), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.035, 0.22, 1.1], wspace=0.06)
    ax, cax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])

    # pizza: board, sauce disc, wander margin; then the path as time-coloured segments
    ax.add_patch(plt.Circle((0, 0), Rc, facecolor=PIZZA_FILL, edgecolor=PIZZA_EDGE, lw=1.0, zorder=1))
    ax.add_patch(plt.Circle((0, 0), Rc - crust, facecolor=SAUCE_FILL, edgecolor="none", zorder=1))
    ax.add_patch(plt.Circle((0, 0), Rc + margin, fill=False, edgecolor=INK2, lw=0.6, ls=(0, (3, 3)), zorder=1))
    segs = np.stack([p[:-1], p[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, t_s[-1]), linewidths=1.6, capstyle="round", joinstyle="round", zorder=3)
    lc.set_array(t_s[1:]); ax.add_collection(lc)
    ax.plot(*p[0], "o", ms=7, mfc=SURFACE, mec=RAMP[0], mew=1.8, zorder=4)
    ax.plot(*p[-1], "s", ms=6.5, mfc=RAMP[-1], mec=SURFACE, mew=1.2, zorder=4)
    if cut_step >= 0:
        ax.plot(*p[cut_step], "X", ms=8, mfc=INK1, mec=SURFACE, mew=1.0, zorder=5)
    L = Rc + margin + 2.5
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
    ax.set_xlabel("x (cm, pizza centred)"); ax.set_ylabel("y (cm)")
    ax.grid(color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"Tool path  ·  final coverage {summary['coverage']:.2f}", fontsize=10, color=INK1, loc="left")
    marks = [plt.Line2D([], [], marker="o", ls="", ms=6, mfc=SURFACE, mec=RAMP[0], mew=1.6, label="start"),
             plt.Line2D([], [], marker="s", ls="", ms=6, mfc=RAMP[-1], mec=SURFACE, label="end"),
             plt.Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 3)), label="wander margin")]
    if cut_step >= 0:
        marks.append(plt.Line2D([], [], marker="X", ls="", ms=7, mfc=INK1, mec=SURFACE, label="training cut would fire"))
    ax.legend(handles=marks, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(marks), frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, t_s[-1]), cmap=cmap), cax=cax)
    cb.set_label("time (s)", color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(length=2)

    # coverage over time
    ax2.plot(t_s, cov, color=RAMP[5], lw=2.0, solid_capstyle="round")
    ax2.axhline(env.success_threshold, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax2.annotate(f"success threshold {env.success_threshold:.2f}", (t_s[0], env.success_threshold), xytext=(4, 4), textcoords="offset points",
                 ha="left", fontsize=8, color=INK2)
    if cut_step >= 0:
        ax2.axvline(t_s[cut_step], color=INK1, lw=0.8, ls=":")
        ax2.annotate("cut", (t_s[cut_step], 0.03), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color=INK1)
    ax2.set_xlim(0, t_s[-1]); ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("sauce coverage")
    ax2.yaxis.set_label_position("right"); ax2.yaxis.tick_right()
    ax2.grid(color=GRID, lw=0.6); ax2.set_axisbelow(True)
    for sp in ("top", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Coverage over the episode", fontsize=10, color=INK1, loc="left")
    fig.suptitle(title, fontsize=9, color=INK2, x=0.01, ha="left", y=0.995)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"path_and_coverage.{ext}", dpi=220, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_dir / "path_and_coverage.png"

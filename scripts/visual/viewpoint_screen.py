"""Visual PushT viewpoint screen, step 1: how much of the T the arm hides, for tripod poses around the table.

Candidates: the camera 0.55 m from the goal horizontally (a tripod at the table edge; the board ends 0.4 m from the goal), at
azimuths 0 (straight across from the FR3 base), +-30, +-60, +-90 deg (positive: counter-clockwise seen from above) and
depression angles 40, 53, 62 deg (height above the table 0.49, 0.75, 1.06 m; higher is beyond a tripod at the table edge).
Frames: every 5th expert-demo state plus the 200 true final states. Each frame is rendered twice with MuJoCo's OpenGL
segmentation (geometry identical to MJX-Warp: scripts/visual/preview_camera.py), with and without the arm; the T's visible
fraction is its pixel count with the arm over that without. Also: the share of the window the arm covers, and whether the
window lies inside the ZED X image.

Shortlist (written before the results): among viewpoints whose window is inside the image, the 3 with the highest mean visible
fraction over the final states; ties within 0.01 go to the higher mean over all frames, then to the smaller arm share.
Writes screen.csv, screen.json (with the shortlist) and grid_*.png (one frame from every viewpoint) to --out.

  sbatch scripts/slurm/run_job.sh scripts/visual/viewpoint_screen.py --out results/visual/viewpoints
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image, ImageDraw

from trust_region_irl.environments.pusht_mjx import camera as cam
from trust_region_irl.environments.pusht_mjx.demos import demo_episodes

XML = (Path(cam.__file__).resolve().parent / "data" / "scene_mjx_free.xml").as_posix()
AZIMUTHS = (0, 30, -30, 60, -60, 90, -90)
DEPRESSIONS = (40, 53, 62)
DISTANCE = 0.55
RES = 128            # segmentation resolution: fractions barely depend on it
STRIDE = 5
GRID_FRAMES = (("demo 133 final", 133, -1), ("demo 0 t=79", 0, 79))   # occluded from the default view in the preview


def viewpoint_kwargs(azimuth, depression, goal_z, table_top):
    height = DISTANCE * np.tan(np.radians(depression)) + goal_z - table_top   # depression is measured at the goal (T centre)
    return {**cam.DEFAULTS, "distance": DISTANCE, "height": float(height), "azimuth_deg": float(azimuth), "window_res": (RES, RES)}


def frames():
    """(observations, is_final, (episode, t) per frame)."""
    obs, final, where = [], [], []
    for e, traj in enumerate(demo_episodes()):
        idx = sorted(set(range(0, len(traj) - 1, STRIDE)) | {len(traj) - 1})
        for t in idx:
            obs.append(traj[t])
            final.append(t == len(traj) - 1)
            where.append((e, t))
    return np.array(obs), np.array(final), where


class Scene:
    """One viewpoint: the camera model, a copy without the arm, and an OpenGL renderer for each."""

    def __init__(self, kw):
        self.model, self.info = cam.build_camera_model(XML, **kw)
        self.bare, _ = cam.build_camera_model(XML, **kw)
        cam.hide_robot(self.bare)
        self.t_ids = np.array([self.model.geom(n).id for n in ("bottom", "top")])
        self.robot_ids = cam.robot_geom_ids(self.model)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        self.data = {k: mujoco.MjData(m) for k, m in (("arm", self.model), ("bare", self.bare))}
        self.renderers = {k: mujoco.Renderer(m, RES, RES) for k, m in (("arm", self.model), ("bare", self.bare))}

    def _set(self, key, qpos):
        m, d = (self.model if key == "arm" else self.bare), self.data[key]
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return d

    def segment(self, key, qpos):
        r = self.renderers[key]
        r.enable_segmentation_rendering()
        r.update_scene(self._set(key, qpos), camera="zedx_window", scene_option=self.opt)
        seg = r.render()
        r.disable_segmentation_rendering()
        geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        return geom & np.isin(seg[..., 0], self.t_ids), geom & np.isin(seg[..., 0], self.robot_ids)

    def rgb(self, qpos):
        r = self.renderers["arm"]
        r.update_scene(self._set("arm", qpos), camera="zedx_window", scene_option=self.opt)
        return r.render().copy()

    def close(self):
        for r in self.renderers.values():
            r.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    obs, final, where = frames()
    episodes = demo_episodes()
    probe = cam.build_camera_model(XML, **cam.DEFAULTS)[1]
    goal, table_top = probe["goal_pos"], probe["table_top"]
    model0 = mujoco.MjModel.from_xml_path(XML)
    arm_qadr = np.array([model0.jnt_qposadr[model0.joint(f"fr3_joint{i}").id] for i in range(1, 8)])
    goal_quat = np.array([1.0, 0, 0, 0])
    qpos = cam.qpos_from_observation(obs, goal, goal_quat, arm_qadr, model0.nq)
    grid_qpos = [cam.qpos_from_observation(episodes[e][t], goal, goal_quat, arm_qadr, model0.nq) for _, e, t in GRID_FRAMES]
    print(f"{len(obs)} frames ({final.sum()} final), {len(AZIMUTHS) * len(DEPRESSIONS)} viewpoints")

    rows, grids = [], {label: {} for label, _, _ in GRID_FRAMES}
    for dep in DEPRESSIONS:
        for az in AZIMUTHS:
            kw = viewpoint_kwargs(az, dep, goal[2], table_top)
            scene = Scene(kw)
            visible, robot_share = np.full(len(obs), np.nan), np.zeros(len(obs))
            for i, q in enumerate(qpos):
                t_arm, robot = scene.segment("arm", q)
                t_bare, _ = scene.segment("bare", q)
                if t_bare.sum() > 0:
                    visible[i] = t_arm.sum() / t_bare.sum()
                robot_share[i] = robot.mean()
            for (label, _, _), q in zip(GRID_FRAMES, grid_qpos):
                grids[label][(dep, az)] = scene.rgb(q)
            scene.close()
            v_fin, v_all = visible[final], visible
            row = {"azimuth_deg": az, "depression_deg": dep, "height_m": round(kw["height"], 3),
                   "cam_pos": np.round(scene.info["cam_pos"], 3).tolist(), "inside_full_image": scene.info["inside_full_image"],
                   "window_width_px": round(scene.info["crop"][2], 1),
                   "final_mean": float(np.nanmean(v_fin)), "final_median": float(np.nanmedian(v_fin)),
                   "final_below_0.5": float(np.mean(v_fin < 0.5)), "final_below_0.8": float(np.mean(v_fin < 0.8)),
                   "all_mean": float(np.nanmean(v_all)), "all_below_0.5": float(np.mean(v_all < 0.5)),
                   "t_outside_window": int(np.isnan(v_all).sum()), "robot_share": float(robot_share.mean())}
            rows.append(row)
            print(f"az {az:+4d} dep {dep:2d} h {kw['height']:.2f} | final mean {row['final_mean']:.3f} "
                  f"<0.5 {row['final_below_0.5']:.3f} | all mean {row['all_mean']:.3f} <0.5 {row['all_below_0.5']:.3f} | "
                  f"arm {row['robot_share']:.3f} | inside {row['inside_full_image']}", flush=True)

    ok = [r for r in rows if r["inside_full_image"]]
    best = max(r["final_mean"] for r in ok)
    # rank: final mean (ties within 0.01 of each other are broken by all-frame mean, then by the smaller arm share)
    ranked = sorted(ok, key=lambda r: (-round(r["final_mean"] / 0.01), -r["all_mean"], r["robot_share"]))
    shortlist = [{k: r[k] for k in ("azimuth_deg", "depression_deg", "height_m")} for r in ranked[:3]]
    with open(args.out / "screen.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "screen.json").write_text(json.dumps({"distance_m": DISTANCE, "frames": len(obs), "final_frames": int(final.sum()),
                                                      "rows": rows, "best_final_mean": best, "shortlist": shortlist}, indent=2))
    for label, imgs in grids.items():
        canvas = Image.new("RGB", (len(AZIMUTHS) * RES, len(DEPRESSIONS) * (RES + 14)), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        for r, dep in enumerate(DEPRESSIONS):
            for c, az in enumerate(sorted(AZIMUTHS)):
                canvas.paste(Image.fromarray(imgs[(dep, az)]), (c * RES, r * (RES + 14) + 14))
                draw.text((c * RES + 2, r * (RES + 14)), f"az {az:+d} dep {dep}", fill=(255, 255, 255))
        canvas.save(args.out / f"grid_{label.replace(' ', '_').replace('=', '')}.png")
    print("shortlist:", shortlist)


if __name__ == "__main__":
    main()

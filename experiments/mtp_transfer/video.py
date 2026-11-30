"""Videos of MTP rollouts, in the style of the final evaluation's PushT videos (experiments/evaluation/eval_pusht.py).

As there, every video is rendered after its rollout from the recorded joint states, with the paper-style render model of
experiments/evaluation/render_style.py (paper_model("pusht"): studio look, 1280 x 720, 8x multisampling), the camera
"comparison", and a one-line caption with the pose's final result (font size 24). MTP's scene
(mtp_dependencies/hydrax/models/fr3_pushT_vel/scene_mjx_free.xml) has the same joints (names, types, order; nq 14), the same
mocap body (the goal) and the same goal pose as pusht_mjx's scene that paper_model is built from, so its qpos replays as is.
One frame per executed control step, played at fps = 1 / (simulated seconds per control step), so the videos play in real
time. MTP replans every max(int((1 / PLANNING_FREQUENCY) / timestep), 1) physics steps = 1 step of 0.025 s, so 40 fps (not
PLANNING_FREQUENCY = 25); the env videos use 20 fps, the env's 0.05 s step. mtp_runner.video_fps computes it.
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))   # experiments/evaluation: render_style

from render_style import paper_model, VIDEO_W, VIDEO_H

CAMERA = "comparison"   # as env_policy.CAMERA, used by eval_pusht.py
FONT_SIZE = 24          # as eval_pusht.py
CAPTION_HEIGHT = 44     # as env_policy.caption


def load_font(size):
    """As env_policy.load_font."""
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def caption(frame, text, font):
    """Put a dark caption bar with text above the frame (as env_policy.caption)."""
    h, w, _ = frame.shape
    panel = Image.new("RGB", (w, h + CAPTION_HEIGHT), color=(20, 20, 20))
    panel.paste(Image.fromarray(frame), (0, CAPTION_HEIGHT))
    draw = ImageDraw.Draw(panel)
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text(((w - (bbox[2] - bbox[0])) / 2, (CAPTION_HEIGHT - (bbox[3] - bbox[1])) / 2 - bbox[1]),
              text, fill=(255, 255, 255), font=font)
    return np.array(panel)


class PaperVideos:
    """write(path, qpos_trace, label): one video of a rollout, replayed in the paper-style model at fps frames per second
    (one frame per recorded state; fps = 1 / simulated seconds between two recorded states, for real-time playback)."""

    def __init__(self, fps, render_task="pusht", mocap_pos=None, mocap_quat=None):
        self.fps = float(fps)
        self.model = paper_model(render_task)   # "pusht" (FR3) | "pusht_viperx" (ViperX)
        self.renderer = mujoco.Renderer(self.model, VIDEO_H, VIDEO_W)
        self.data = mujoco.MjData(self.model)
        if mocap_pos is not None:
            self.data.mocap_pos[:] = mocap_pos     # the goal (already the model's default; set as eval_pusht.py does)
        if mocap_quat is not None:
            self.data.mocap_quat[:] = mocap_quat
        self.font = load_font(FONT_SIZE)

    def write(self, path, qpos_trace, label):
        with imageio.get_writer(str(path), fps=self.fps, macro_block_size=None) as writer:
            for qpos in qpos_trace:
                self.data.qpos[:] = qpos
                mujoco.mj_forward(self.model, self.data)
                self.renderer.update_scene(self.data, camera=CAMERA)
                writer.append_data(caption(self.renderer.render(), label, self.font))

    def close(self):
        self.renderer.close()

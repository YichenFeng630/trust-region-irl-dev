"""Paper-style render models for the final-evaluation videos (render only: training and evaluation physics never use them).

Studio look, matched to the user's reference frame (logs/render_preview/reference.png, 2026-11-29): one seamless warm light-grey
backdrop (sky and floor in the same tone, no tiles, no horizon), a matte off-white table slab, a terracotta T with a pale
translucent terracotta goal, a white / charcoal FR3, soft lighting (one shadow-casting key light, raised ambient), 8x
multisampling, 8k shadow maps, and a high three-quarter free camera (paper_camera). Balance: aluminium plate, terracotta ball,
pale goal. PushT with the ViperX 300s (pusht_viperx): the PushT look, the all-black ViperX in satin charcoal (untextured, so the
links keep their shading). Joints, bodies and geoms are unchanged, so a qpos recorded from the training env replays as is (checked: same nq).
"""
from pathlib import Path

import mujoco

ENV_DIR = Path(__file__).resolve().parents[2] / "trust_region_irl" / "environments"
SCENES = {"pusht": ENV_DIR / "pusht_mjx" / "data" / "scene_mjx_free.xml",
          "pusht_viperx": ENV_DIR / "pusht_viperx" / "data" / "scene_mjx_free.xml",
          "balance": ENV_DIR / "balance_fr3_mjx" / "data" / "balance_fr3_model.xml",
          "pizza": ENV_DIR / "pizza_dr_mjx" / "data" / "scene_mjx_pizza.xml"}
VIDEO_W, VIDEO_H = 1280, 720

BACKDROP = (0.895, 0.89, 0.875)                     # seamless warm light grey (sky = floor)
TABLE = (0.955, 0.955, 0.94, 1.0)                    # off-white slab
TERRACOTTA = (0.78, 0.37, 0.21, 1.0)                 # the T (and the balance ball)
GOAL = (0.93, 0.66, 0.56, 0.42)                      # pale translucent terracotta
ROBOT = {"white": ((0.93, 0.93, 0.92, 1.0), 0.3, 0.5), "black": ((0.10, 0.10, 0.11, 1.0), 0.3, 0.5), "gray": ((0.78, 0.78, 0.79, 1.0), 0.3, 0.5)}
# free cameras: (lookat, distance, azimuth, elevation)
CAMERAS = {"pusht": ((0.40, 0.0, 0.28), 1.75, 205.0, -32.0), "pusht_viperx": ((0.47, 0.0, 0.12), 1.1, 150.0, -32.0),
           "balance": ((0.30, 0.0, 0.40), 1.9, 205.0, -28.0), "pizza": ((0.45, 0.0, 0.20), 1.45, 205.0, -38.0)}
VIPERX = ((0.22, 0.22, 0.24, 1.0), 0.35, 0.6)       # pusht_viperx: satin charcoal for the all-black ViperX (material "black")


def paper_camera(task):
    """The free camera of the paper videos (a high three-quarter view of robot, table and object)."""
    lookat, distance, azimuth, elevation = CAMERAS[task]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    return cam


def _material(spec, name, rgba, specular=0.3, shininess=0.5, reflectance=0.0):
    # update the material if the scene defines it already (pusht_viperx's scene carries the paper look itself), else add it
    m = next((m for m in spec.materials if m.name == name), None) or spec.add_material()
    m.name, m.rgba, m.specular, m.shininess, m.reflectance = name, list(rgba), specular, shininess, reflectance
    return name


def _paint(spec, geom_name, material, rgba):
    for g in spec.geoms:
        if g.name == geom_name:
            g.material, g.rgba = material, list(rgba)


def paper_model(task):
    spec = mujoco.MjSpec.from_file(str(SCENES[task]))

    # render quality and global light
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.headlight.ambient = [0.34] * 3   # soft studio light: shadows stay grey
    spec.visual.headlight.diffuse = [0.10] * 3
    spec.visual.headlight.specular = [0.02] * 3
    spec.visual.rgba.haze = [*BACKDROP, 1.0]

    # seamless backdrop: a uniform sky and a matte floor of the same tone
    skies = [t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    sky = skies[0] if skies else spec.add_texture()
    sky.type, sky.builtin, sky.rgb1, sky.rgb2, sky.width, sky.height = mujoco.mjtTexture.mjTEXTURE_SKYBOX, mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, list(BACKDROP), list(BACKDROP), 64, 384
    _material(spec, "paper_floor", (*BACKDROP, 1.0), specular=0.0, shininess=0.0)
    floors = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    if not floors:
        f = spec.worldbody.add_geom()
        f.name, f.type, f.contype, f.conaffinity = "paper_floor", mujoco.mjtGeom.mjGEOM_PLANE, 0, 0
        floors = [f]
    for f in floors:   # finite floor (an infinite plane speckles in the distance)
        f.material, f.rgba, f.size = "paper_floor", [*BACKDROP, 1.0], [4.0, 4.0, 0.1]

    # lights: dim the scene's own, add a shadow-casting key light and a soft fill
    for light in spec.lights:
        light.diffuse = [0.10] * 3
        light.castshadow = False
    for name, pos, target, diffuse, shadow in (("paper_key", (1.2, 1.3, 2.4), (0.45, 0.0, 0.0), 0.55, True),
                                               ("paper_fill", (1.6, -1.2, 1.2), (0.45, 0.0, 0.0), 0.12, False)):
        light = next((l for l in spec.lights if l.name == name), None) or spec.worldbody.add_light()   # the scene may define it already
        light.name, light.pos, light.dir = name, list(pos), [t - p for t, p in zip(target, pos)]
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        light.diffuse, light.specular, light.castshadow = [diffuse] * 3, [0.25 if shadow else 0.05] * 3, shadow

    # robot: satin finish
    for m in spec.materials:
        if task == "pusht_viperx" and m.name == "black":   # the whole ViperX: untextured satin charcoal
            m.textures = [""] * len(m.textures)
            m.rgba, m.specular, m.shininess = list(VIPERX[0]), VIPERX[1], VIPERX[2]
        elif m.name in ROBOT:
            m.rgba, m.specular, m.shininess = list(ROBOT[m.name][0]), ROBOT[m.name][1], ROBOT[m.name][2]

    spec.stat.extent = 2.6   # the shadow map covers the model extent: the wide camera sees floor beyond 1 m (speckles otherwise)
    if task in ("pusht", "pusht_viperx"):
        _material(spec, "paper_tblock", TERRACOTTA, specular=0.12, shininess=0.3)
        for name in ("bottom", "top"):
            _paint(spec, name, "paper_tblock", TERRACOTTA)
        _material(spec, "paper_goal", GOAL, specular=0.0, shininess=0.0)
        for name in ("goal_bottom", "goal_top"):
            _paint(spec, name, "paper_goal", GOAL)
        _material(spec, "paper_table", TABLE, specular=0.04, shininess=0.1)
        _paint(spec, "ground", "paper_table", TABLE)
        for s_ in spec.sites:
            if s_.name in ("T_1", "T_2", "T_3"):
                s_.rgba = [0, 0, 0, 0]
    elif task == "balance":
        alu = (0.84, 0.85, 0.87, 1.0)
        _material(spec, "paper_plate", alu, specular=0.3, shininess=0.5)
        _paint(spec, "plate", "paper_plate", alu)
        _material(spec, "paper_ball", TERRACOTTA, specular=0.25, shininess=0.5)
        _paint(spec, "block_ball", "paper_ball", TERRACOTTA)
        _material(spec, "paper_goal", GOAL, specular=0.0, shininess=0.0)
        _paint(spec, "goal_ball", "paper_goal", GOAL)
    elif task == "pizza":   # the board in a light wood; the pizza itself (its centre and radius are env settings) is drawn by the caller
        _material(spec, "paper_board", (0.86, 0.76, 0.60, 1.0), specular=0.05, shininess=0.1)
        _paint(spec, "board_disc", "paper_board", (0.86, 0.76, 0.60, 1.0))
    return spec.compile()

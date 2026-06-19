"""
Module 4: MuJoCo offscreen render + ego video overlay
- Left panel: ego frame + projected robot skeleton (3D→2D via K + T_cam)
- Right panel: MuJoCo robot render from fixed isometric view
Output: side-by-side MP4 for validating BPP + retargeting
"""
import os
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import mujoco
import cv2
import h5py
from scipy.spatial.transform import Rotation

# ── constants (must match module2_3) ─────────────────────────────────────────
PANDA_XML   = "/root/.cache/robot_descriptions/mujoco_menagerie/franka_emika_panda/panda.xml"
HDF5_PATH   = "/workspace/test/basic_pick_place/85.hdf5"
MP4_PATH    = "/workspace/test/basic_pick_place/85.mp4"
RESULTS_NPZ = "/workspace/egodex_retarget/module2_3_results.npz"
OUT_PATH    = "/workspace/egodex_retarget/module4_overlay.mp4"

R_EGO_TO_PANDA  = np.array([[0,0,-1],[-1,0,0],[0,1,0]], dtype=float)
WORKSPACE_CENTER = np.array([0.5, 0.0, 0.4])
FINGER_MAX       = 0.04
TEMPORAL_SCALE   = 0.60

RIGHT_JOINTS = {
    "wrist":       "rightHand",
    "thumb_tip":   "rightThumbTip",
    "index_tip":   "rightIndexFingerTip",
    "middle_tip":  "rightMiddleFingerTip",
}

# ── load results ──────────────────────────────────────────────────────────────
res          = np.load(RESULTS_NPZ)
joint_angles = res['joint_angles']   # (42, 9)
base_pos     = res['base_pos']       # (3,)  robot base in MuJoCo world
T_robot      = len(joint_angles)     # 42

print(f"Joint angles shape: {joint_angles.shape}")
print(f"Base pos: {base_pos}")

# ── load HDF5 ─────────────────────────────────────────────────────────────────
with h5py.File(HDF5_PATH, 'r') as f:
    K          = f['camera/intrinsic'][:].astype(float)          # (3,3)
    T_cam_all  = f['transforms/camera'][:].astype(float)         # (70,4,4) cam→world EgoDex
    k_wrist    = f[f'transforms/{RIGHT_JOINTS["wrist"]}'][:, :3, 3].astype(float)
    k_thumb    = f[f'transforms/{RIGHT_JOINTS["thumb_tip"]}'][:, :3, 3].astype(float)
    k_index    = f[f'transforms/{RIGHT_JOINTS["index_tip"]}'][:, :3, 3].astype(float)
    k_middle   = f[f'transforms/{RIGHT_JOINTS["middle_tip"]}'][:, :3, 3].astype(float)

# recompute centroid (same as module2_3)
k_vf      = 0.7 * k_index + 0.3 * k_middle
eef_pos_ego = 0.5 * (k_thumb + k_vf)
centroid  = eef_pos_ego.mean(axis=0)
print(f"EgoDex centroid: {centroid}")

# ── frame index mapping ───────────────────────────────────────────────────────
T_ego = 70  # original video frames
robot_frame_to_ego = np.round(np.linspace(0, T_ego - 1, T_robot)).astype(int)
print(f"Robot→ego frame map (first 5): {robot_frame_to_ego[:5]}")

# ── MuJoCo setup ─────────────────────────────────────────────────────────────
m = mujoco.MjModel.from_xml_path(PANDA_XML)
d = mujoco.MjData(m)

# video resolution
W_ego, H_ego = 1920, 1080

# render at 640x480 (default framebuffer limit), resize to full res
W_rnd, H_rnd = 640, 480
renderer = mujoco.Renderer(m, height=H_rnd, width=W_rnd)

# camera FOV from intrinsics
fy  = K[1, 1]
fov_y_deg = np.degrees(2 * np.arctan(H_ego / (2 * fy)))
print(f"Camera FOV-y: {fov_y_deg:.1f}°")

# skeleton connectivity (body name pairs to draw)
SKEL_PAIRS = [
    ("link0", "link1"), ("link1", "link2"), ("link2", "link3"),
    ("link3", "link4"), ("link4", "link5"), ("link5", "link6"),
    ("link6", "link7"), ("link7", "hand"),
    ("hand", "left_finger"), ("hand", "right_finger"),
]

def get_body_pos(data, model, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[bid].copy()

def mj_to_ego(pos_mj):
    """MuJoCo body pos (robot-base frame) → EgoDex world pos."""
    p = pos_mj + base_pos           # → MuJoCo workspace coords
    p = p - WORKSPACE_CENTER        # → centered
    p = R_EGO_TO_PANDA.T @ p       # → EgoDex world
    p = p + centroid
    return p

def project_to_image(pos_ego, K, T_c2w):
    """Project EgoDex world point to pixel coords. Returns (u,v) or None if behind cam."""
    T_w2c  = np.linalg.inv(T_c2w)
    p_cam  = T_w2c[:3, :3] @ pos_ego + T_w2c[:3, 3]
    if p_cam[2] <= 0:
        return None
    p_img  = K @ p_cam
    u = p_img[0] / p_img[2]
    v = p_img[1] / p_img[2]
    return (int(round(u)), int(round(v)))

# ── load ego frames ───────────────────────────────────────────────────────────
print("Loading ego video frames...")
cap = cv2.VideoCapture(MP4_PATH)
ego_frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    ego_frames.append(frame)
cap.release()
ego_frames = np.array(ego_frames)  # (70, H, W, 3) BGR
print(f"Ego frames: {ego_frames.shape}")

# ── setup isometric camera for right panel ────────────────────────────────────
def make_iso_camera():
    cam = mujoco.MjvCamera()
    cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.3, 0.0, 0.5]  # look at robot mid-body
    cam.distance  = 1.8
    cam.azimuth   = 135.0   # 45° from front
    cam.elevation = -25.0   # slightly above
    return cam

iso_cam = make_iso_camera()

# ── colours ───────────────────────────────────────────────────────────────────
SKEL_COLOR = (0, 255, 80)     # bright green (BGR)
JOINT_COLOR = (255, 80, 0)    # blue (BGR)
TEXT_COLOR  = (255, 255, 255)

# ── output video ─────────────────────────────────────────────────────────────
out_w = W_ego * 2  # 3840 wide side-by-side
out_h = H_ego      # 1080
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(OUT_PATH, fourcc, 12.0, (out_w, out_h))

print("Rendering frames...")
for robot_t in range(T_robot):
    ego_t = robot_frame_to_ego[robot_t]

    # ── set joint config ──────────────────────────────────────────────────────
    q = joint_angles[robot_t]
    d.qpos[:9] = q
    mujoco.mj_forward(m, d)

    # ── LEFT PANEL: ego + skeleton projection ─────────────────────────────────
    ego_bgr = ego_frames[ego_t].copy()   # (H, W, 3)
    T_c2w   = T_cam_all[ego_t]           # (4,4) cam→world EgoDex

    # collect projected body positions
    body_pts = {}
    for body_name in set(b for pair in SKEL_PAIRS for b in pair):
        pos_mj  = get_body_pos(d, m, body_name)
        pos_ego = mj_to_ego(pos_mj)
        uv      = project_to_image(pos_ego, K, T_c2w)
        if uv is not None:
            body_pts[body_name] = uv

    # draw skeleton edges
    for (b0, b1) in SKEL_PAIRS:
        if b0 in body_pts and b1 in body_pts:
            cv2.line(ego_bgr, body_pts[b0], body_pts[b1], SKEL_COLOR, 4, cv2.LINE_AA)

    # draw joint dots
    for name, uv in body_pts.items():
        cv2.circle(ego_bgr, uv, 6, JOINT_COLOR, -1, cv2.LINE_AA)

    # label
    cv2.putText(ego_bgr, f"Frame {ego_t:02d} | Robot t={robot_t:02d}",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, TEXT_COLOR, 2)

    # ── RIGHT PANEL: isometric MuJoCo render ─────────────────────────────────
    renderer.update_scene(d, camera=iso_cam)
    rgb_small = renderer.render()                         # (H_rnd, W_rnd, 3) RGB
    rgb_bgr   = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR)
    robot_bgr = cv2.resize(rgb_bgr, (W_ego, H_ego))     # upscale to match

    cv2.putText(robot_bgr, f"MuJoCo Panda | base=({base_pos[0]:.2f},{base_pos[1]:.2f})",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, TEXT_COLOR, 2)

    # ── combine ───────────────────────────────────────────────────────────────
    composite = np.concatenate([ego_bgr, robot_bgr], axis=1)  # (H, 2W, 3)
    writer.write(composite)

    if robot_t % 10 == 0:
        print(f"  [{robot_t:2d}/{T_robot}] ego_frame={ego_t}")

writer.release()
renderer.close()
print(f"\nDone → {OUT_PATH}")

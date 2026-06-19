"""
Module 4 v2: Proper ego-camera composite
- Modify panda.xml: add ego_cam + 1920x1080 framebuffer
- Per frame: set cam pose from K+T_cam (EgoDex→MuJoCo transform)
- Depth mask → composite robot pixels onto ego frame
"""
import os, tempfile
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import mujoco
import cv2
import h5py
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

# ── paths / constants ─────────────────────────────────────────────────────────
PANDA_XML   = "/root/.cache/robot_descriptions/mujoco_menagerie/franka_emika_panda/panda.xml"
HDF5_PATH   = "/workspace/test/basic_pick_place/85.hdf5"
MP4_PATH    = "/workspace/test/basic_pick_place/85.mp4"
RESULTS_NPZ = "/workspace/egodex_retarget/module2_3_results.npz"
OUT_PATH    = "/workspace/egodex_retarget/module4_composite_v5.mp4"

R_EGO_TO_PANDA  = np.array([[0,0,-1],[-1,0,0],[0,1,0]], dtype=float)
WORKSPACE_CENTER = np.array([0.5, 0.0, 0.4])

RIGHT_JOINTS = {
    "wrist":      "rightHand",
    "thumb_tip":  "rightThumbTip",
    "index_tip":  "rightIndexFingerTip",
    "middle_tip": "rightMiddleFingerTip",
}

# ── load results ──────────────────────────────────────────────────────────────
res          = np.load(RESULTS_NPZ)
joint_angles = res['joint_angles']   # (42, 9)
base_pos     = res['base_pos']       # (3,) robot base in MuJoCo workspace
T_robot      = len(joint_angles)
print(f"joint_angles: {joint_angles.shape}, base_pos: {base_pos}")

# ── load HDF5 ─────────────────────────────────────────────────────────────────
with h5py.File(HDF5_PATH, 'r') as f:
    K         = f['camera/intrinsic'][:].astype(float)         # (3,3)
    T_cam_all = f['transforms/camera'][:].astype(float)        # (70,4,4) cam→world EgoDex
    k_wrist   = f[f'transforms/{RIGHT_JOINTS["wrist"]}'][:, :3, 3].astype(float)
    k_thumb   = f[f'transforms/{RIGHT_JOINTS["thumb_tip"]}'][:, :3, 3].astype(float)
    k_index   = f[f'transforms/{RIGHT_JOINTS["index_tip"]}'][:, :3, 3].astype(float)
    k_middle  = f[f'transforms/{RIGHT_JOINTS["middle_tip"]}'][:, :3, 3].astype(float)

k_vf     = 0.7 * k_index + 0.3 * k_middle
centroid = (0.5 * (k_thumb + k_vf)).mean(axis=0)
print(f"EgoDex centroid: {centroid}")

fov_y_deg = float(np.degrees(2 * np.arctan(1080 / (2 * K[1, 1]))))
print(f"FOV-y: {fov_y_deg:.2f}°")

# ── debug: verify camera distance to robot makes sense ───────────────────────
CAM_BACK_OFFSET = 1.0  # metres to pull camera backward (makes robot ~2.7x smaller)

def ego_to_mj_robot(p_ego):
    """EgoDex world pos → MuJoCo robot-base frame (base at origin)."""
    return R_EGO_TO_PANDA @ (p_ego - centroid) + WORKSPACE_CENTER - base_pos

cam0_pos_ego = T_cam_all[0][:3, 3]
cam0_mj = ego_to_mj_robot(cam0_pos_ego)
print(f"Camera[0] in MuJoCo robot frame: {cam0_mj}")
eef_mj_approx = WORKSPACE_CENTER - base_pos
print(f"EEF centroid in MuJoCo robot frame (approx): {eef_mj_approx}")
print(f"Cam→EEF dist: {np.linalg.norm(cam0_mj - eef_mj_approx):.3f}m")

# ── create modified XML with ego_cam + large framebuffer ─────────────────────
tree = ET.parse(PANDA_XML)
root = tree.getroot()

# set offscreen framebuffer to 1920x1080
vis = root.find('visual')
if vis is None:
    vis = ET.SubElement(root, 'visual')
    root.insert(list(root).index(root.find('default') or root[0]), vis)
glob = vis.find('global')
if glob is None:
    glob = ET.SubElement(vis, 'global')
glob.set('offwidth',  '1920')
glob.set('offheight', '1080')

# add camera to worldbody (attached to robot base = world origin)
worldbody = root.find('worldbody')
cam_el = ET.SubElement(worldbody, 'camera')
cam_el.set('name', 'ego_cam')
cam_el.set('fovy', f'{fov_y_deg:.4f}')
cam_el.set('pos',  '0 0 0')
cam_el.set('quat', '1 0 0 0')

# write next to original so relative mesh paths resolve
xml_dir = os.path.dirname(PANDA_XML)
tmp_xml = os.path.join(xml_dir, '_panda_egocam.xml')
tree.write(tmp_xml)
print(f"Modified XML → {tmp_xml}")

# ── MuJoCo setup ─────────────────────────────────────────────────────────────
m = mujoco.MjModel.from_xml_path(tmp_xml)
d = mujoco.MjData(m)

cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'ego_cam')
print(f"ego_cam id: {cam_id}")

W, H = 1920, 1080
renderer_rgb   = mujoco.Renderer(m, height=H, width=W)
renderer_depth = mujoco.Renderer(m, height=H, width=W)
renderer_depth.enable_depth_rendering()

# ── frame index mapping (matches module2_3 temporal_scale) ───────────────────
T_ego         = 70
robot_to_ego  = np.round(np.linspace(0, T_ego - 1, T_robot)).astype(int)

# ── load ego frames ───────────────────────────────────────────────────────────
print("Loading ego video frames...")
cap = cv2.VideoCapture(MP4_PATH)
ego_frames = []
while True:
    ret, frame = cap.read()
    if not ret: break
    ego_frames.append(frame)
cap.release()
ego_frames = np.array(ego_frames)
print(f"Ego frames: {ego_frames.shape}")

# ── camera pose transform ─────────────────────────────────────────────────────
def cam_pose_mj(T_c2w_ego):
    """
    T_c2w_ego: (4,4) ARKit cam→world.
    Columns of R: [right, up, backward] in EgoDex world (OpenGL/ARKit convention).
    Returns (pos_mj (3,), quat_wxyz (4,)) in MuJoCo robot-base frame.
    """
    pos_mj = ego_to_mj_robot(T_c2w_ego[:3, 3])
    # EgoDex T_cam: OpenCV convention — col2=forward(+z), col1=screen-down(+y)
    # MuJoCo camera: OpenGL convention — col2=backward(-z), col1=screen-up(+y)
    # Fix: flip col1 (down→up) and col2 (forward→backward). det stays +1.
    R_cv   = R_EGO_TO_PANDA @ T_c2w_ego[:3, :3]   # still OpenCV
    R_mj   = R_cv.copy()
    R_mj[:, 1] = -R_cv[:, 1]   # flip y: screen-down → screen-up
    R_mj[:, 2] = -R_cv[:, 2]   # flip z: cv-forward → gl-backward
    # pull camera backward (col2 after flip = OpenGL backward = away from scene)
    pos_mj = pos_mj + CAM_BACK_OFFSET * R_mj[:, 2]
    xyzw   = Rotation.from_matrix(R_mj).as_quat()
    wxyz   = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
    return pos_mj, wxyz

# ── output video ─────────────────────────────────────────────────────────────
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(OUT_PATH, fourcc, 12.0, (W, H))

DEPTH_MAX = 50.0   # metres — robot geometry < this, sky/bg = huge

print("Rendering composite frames...")
for robot_t in range(T_robot):
    ego_t = robot_to_ego[robot_t]

    # set joint config
    d.qpos[:9] = joint_angles[robot_t]
    mujoco.mj_forward(m, d)

    # set ego-camera pose
    pos_mj, wxyz = cam_pose_mj(T_cam_all[ego_t])
    m.cam_pos[cam_id]  = pos_mj
    m.cam_quat[cam_id] = wxyz

    # render RGB
    renderer_rgb.update_scene(d, camera=cam_id)
    robot_rgb = renderer_rgb.render()           # (H, W, 3) uint8 RGB

    # render depth → robot mask
    renderer_depth.update_scene(d, camera=cam_id)
    depth  = renderer_depth.render()            # (H, W) float32
    mask   = depth < DEPTH_MAX                  # True = robot pixel

    # composite: paste robot where mask, keep ego elsewhere
    ego_bgr   = ego_frames[ego_t].copy()
    robot_bgr = cv2.cvtColor(robot_rgb, cv2.COLOR_RGB2BGR)
    composite = ego_bgr.copy()
    composite[mask] = robot_bgr[mask]

    cv2.putText(composite, f"t={robot_t:02d} | frame={ego_t}",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    writer.write(composite)

    if robot_t % 10 == 0:
        pct = mask.sum() / mask.size * 100
        print(f"  [{robot_t:2d}/{T_robot}] ego={ego_t} robot_coverage={pct:.1f}%")

writer.release()
renderer_rgb.close()
renderer_depth.close()
try:
    os.unlink(tmp_xml)
except:
    pass
print(f"\nDone → {OUT_PATH}")

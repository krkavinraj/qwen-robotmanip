# qwen-robotmanip

A proof-of-concept implementation of the **Qwen-RobotManip** human-to-robot data synthesis pipeline applied to the [EgoDex](https://egodex.github.io/) dataset. The pipeline converts egocentric hand manipulation videos into synthesized robot arm demonstrations using Franka Panda, validated with MuJoCo offscreen rendering composited back onto the original ego footage.

---

## Pipeline Overview

```
EgoDex HDF5
    │
    ▼
Module 1 — Action Retargeting          (Eq 1 & 2)
  Hand keypoints → EEF pos / orientation / gripper width
  Savitzky-Golay smoothing (positions, widths)
  Gaussian-weighted SLERP (orientations)
    │
    ▼
Module 2 — Base Pose Prediction        (Eq 3)
  Grid-search robot base placement T*_base around trajectory centroid
  Feasibility scored across keyframes covering spatial extremes
    │
    ▼
Module 3 — Inverse Kinematics
  mink + MuJoCo IK loop tracks smoothed EEF trajectory
  Outputs joint_angles (T, 9) for Franka Panda (7 arm + 2 finger)
    │
    ▼
Module 4 — Ego-Camera Composite
  MuJoCo offscreen render from ego camera POV (K + T_cam per frame)
  Depth mask → composite robot pixels onto original ego frame
  Output: synthesized robot demonstration video
```

This directly replicates Sections 2.3–2.4 of the paper, skipping SAM3 hand segmentation and ProPainter inpainting (robot is composited on top of the hand rather than replacing it).

---

## Repository Structure

```
egodex_retarget/
├── scan_conf.py            # Scan EgoDex clips, auto-detect hand, filter by confidence
├── module1_retarget.py     # Module 1: hand keypoints → EEF trajectory (Eq 1 & 2)
├── module2_3_bpp_ik.py     # Module 2+3: BPP grid search (Eq 3) + mink IK loop
├── module4_composite.py    # Module 4: MuJoCo offscreen render + ego-camera composite
├── selected_clips.json     # Top 8 EgoDex clips (mean_conf ≥ 0.6)
├── module1_results.npz     # Module 1 output for clip basic_pick_place/85.hdf5
└── module2_3_results.npz   # Module 2+3 output: joint_angles (42, 9), base_pos (3,)
```

---

## Paper Equations Implemented

### Eq 1 — Virtual Finger & EEF Position/Width

```
k_vf = 0.7 · k_index + 0.3 · k_middle
p    = 0.5 · (k_thumb + k_vf)
w    = ‖k_thumb − k_vf‖
```

### Eq 2 — Gripper Orientation Frame

```
z = s · (k_thumb − k_vf) / w      # jaw-line axis  (s = +1 right, −1 left)
y = (z × d) / ‖z × d‖             # gripper normal
x = y × z                          # approach axis
R = [x | y | z]                    # column-wise rotation matrix
```

### Eq 3 — Base Pose Prediction

```
T*_base = argmax_{T_base}  [ (1/|K|) · Σ_{k∈K}  𝟙[ IK(T_base⁻¹ · T^ee_k) feasible ] ]
```

Candidate placements are generated via 5 cm grid search within the Panda's reach radius (0.855 m) around the trajectory centroid. Keyframes K cover the spatial extremes (min/max per axis + start/end, up to 8 frames).

---

## Key Implementation Details

| Detail | Value |
|---|---|
| Robot | Franka Panda (nq=9: 7 arm + 2 finger) |
| MJCF source | `robot_descriptions` pip package → mujoco_menagerie |
| IK library | `mink` (MuJoCo-based QP IK) |
| IK solver | `daqp` |
| Temporal scale | 60% of EgoDex 30 fps (≈18 fps, paper §2.4) |
| Coordinate frame | EgoDex y-up (ARKit) → MuJoCo z-up via `R_EGO_TO_PANDA` |
| Camera convention | EgoDex: OpenCV (+z forward, +y down) → MuJoCo: OpenGL (+z backward, +y up) |
| IK convergence | Mean error 0.06 cm, max 0.23 cm across 42 frames |
| BPP result (clip 85) | T\*_base = [−0.055, −0.155, 0.0], score = 1.00 (all keyframes feasible) |

---

## Setup

### Prerequisites

```bash
pip install mujoco mink daqp h5py scipy numpy opencv-python-headless robot_descriptions
```

`robot_descriptions` will auto-clone the Franka Panda MJCF from mujoco_menagerie on first import:

```python
from robot_descriptions import panda_mj_description
```

### Data

Download the [EgoDex dataset](https://egodex.github.io/) test split. Expected layout:

```
/workspace/test/
└── basic_pick_place/
    ├── 85.hdf5
    └── 85.mp4
    ...
```

Each HDF5 file contains:
- `transforms/{joint}` — (T, 4, 4) SE3 per-frame per-joint
- `confidences/{joint}` — (T,) detection confidence (annotator v0.3+)
- `camera/intrinsic` — (3, 3) camera K matrix
- `transforms/camera` — (T, 4, 4) camera-to-world per frame

---

## Running the Pipeline

### Step 0 — Scan and filter clips by confidence

```bash
python egodex_retarget/scan_conf.py
# Outputs selected_clips.json with clips where mean_conf >= 0.6
```

### Step 1 — Retargeting

```bash
python egodex_retarget/module1_retarget.py /path/to/clip.hdf5
# Saves module1_results.npz
```

### Steps 2+3 — BPP + IK

```bash
MUJOCO_GL=egl python egodex_retarget/module2_3_bpp_ik.py
# Saves module2_3_results.npz: joint_angles (T,9), base_pos (3,), ik_errors (T,)
```

### Step 4 — Composite video

```bash
MUJOCO_GL=egl python egodex_retarget/module4_composite.py
# Saves module4_composite_v5.mp4
```

---

## Coordinate Frame Notes

EgoDex uses **ARKit world coordinates** (y-up, OpenCV camera convention).
MuJoCo uses **z-up** with OpenGL camera convention.

Two transforms are applied:

**World frame** (positions):
```python
R_EGO_TO_PANDA = np.array([[0,0,-1],[-1,0,0],[0,1,0]])
pos_mj = R_EGO_TO_PANDA @ (pos_ego - centroid) + WORKSPACE_CENTER - base_pos
```

**Camera frame** (for rendering):
```python
R_cv = R_EGO_TO_PANDA @ T_cam[:3, :3]   # still OpenCV axes
R_gl = R_cv.copy()
R_gl[:, 1] *= -1   # flip y: screen-down → screen-up
R_gl[:, 2] *= -1   # flip z: cv-forward → gl-backward
```

---

## Results

Tested on `basic_pick_place/85.hdf5` (right hand, mean_conf = 0.634, T = 70 frames):

- **BPP**: T\*_base = [−0.055, −0.155, 0.0], score = 1.00
- **IK**: 42/42 frames < 1 cm error, mean = 0.06 cm, max = 0.23 cm
- **Composite**: robot arm tracks the pick-place trajectory, gripper positioned correctly over objects in the ego frame

---

## Reference

> Qwen-RobotManip: A Unified Alignment Framework for Robot Manipulation  
> Qwen Team, Alibaba Group, 2025

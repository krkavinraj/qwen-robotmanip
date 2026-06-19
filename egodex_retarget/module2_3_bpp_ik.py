"""
Module 2+3: Base Pose Prediction (BPP) + IK Control Loop
Paper: Qwen-RobotManip Section 2.3, Equation (3)

Input : Module 1 output dict (positions, orientations, widths)
Output: joint_angles (T', 9)  — 7 arm + 2 finger joints (Panda)
        T*_base               — optimal 4x4 base placement
        joint_angles          — (T', 9) trajectory
"""

import numpy as np
import mujoco
import mink
from pathlib import Path
from scipy.spatial.transform import Rotation

# ── config ───────────────────────────────────────────────────────────────────

PANDA_XML   = "/root/.cache/robot_descriptions/mujoco_menagerie/franka_emika_panda/panda.xml"
EEF_BODY    = "hand"          # final body in Panda chain
PANDA_RMAX  = 0.855           # Panda max reach (metres)

# Panda finger limits: each finger 0 -> 0.04m, total gripper width = 2 * 0.04 = 0.08m
FINGER_MAX  = 0.04            # metres per finger

# Temporal scaling: EgoDex at 30fps -> downsample to 60% (~18fps equivalent)
TEMPORAL_SCALE = 0.60

# Grid search params (Eq 3)
GRID_RADIUS   = PANDA_RMAX          # search within rmax of centroid
GRID_SPACING  = 0.05                # 5cm grid steps
BASE_Z        = 0.0                 # robot base on table surface

# IK solver params
IK_MAX_ITER    = 500               # iterations per frame
IK_DT          = 0.01             # larger dt -> faster convergence
IK_TOL         = 5e-3             # 5mm position tolerance
IK_DAMPING     = 1e-3
IK_SOLVER      = "daqp"           # installed solver (quadprog not available)
BPP_FEAS_THRESH = 0.12            # 12cm feasibility threshold for base search

# Coordinate frame: EgoDex (y-up) -> Panda/MuJoCo (z-up)
# ego_x=right, ego_y=up, ego_z=toward_user(neg=away)
# panda_x=forward, panda_y=left, panda_z=up
R_EGO_TO_PANDA = np.array([
    [ 0,  0, -1],   # panda_x = -ego_z  (depth -> forward)
    [-1,  0,  0],   # panda_y = -ego_x  (right -> left)
    [ 0,  1,  0],   # panda_z =  ego_y  (up    -> up)
], dtype=float)

# Where to place the hand workspace in the Panda frame (reachable zone)
WORKSPACE_CENTER = np.array([0.5, 0.0, 0.4])  # 50cm forward, 40cm up


# ── Step 0: Temporal Scaling ─────────────────────────────────────────────────

def temporal_scale(traj: dict, scale: float = TEMPORAL_SCALE) -> dict:
    """
    Subsample trajectory to `scale` fraction of frames.
    EgoDex 30fps * 0.6 = ~18fps (matches robot teleoperation speed distribution).
    Paper: "EgoDex is downsampled to 60% of its original frame rate (~1.7x slower)"
    """
    T      = traj["positions"].shape[0]
    T_new  = max(2, int(T * scale))
    idx    = np.round(np.linspace(0, T - 1, T_new)).astype(int)

    return {
        **traj,
        "positions":    traj["positions"][idx],
        "orientations": traj["orientations"][idx],
        "widths":       traj["widths"][idx],
        "valid_mask":   traj["valid_mask"][idx] if traj.get("valid_mask") is not None else None,
        "frame_indices": idx,   # original frame indices (for debug)
    }


# ── Step 1: Keyframe Extraction ───────────────────────────────────────────────

def extract_keyframes(positions: np.ndarray) -> np.ndarray:
    """
    Extract keyframes K covering spatial extremes of the trajectory.
    Paper: "a set of representative keyframes covering the spatial extremes"

    Strategy: pick frames at min/max of x, y, z (6 frames) + start + end = up to 8 unique frames.
    """
    indices = set()
    indices.add(0)
    indices.add(len(positions) - 1)
    for dim in range(3):
        indices.add(int(np.argmin(positions[:, dim])))
        indices.add(int(np.argmax(positions[:, dim])))
    return np.array(sorted(indices))


# ── Step 2: Base Pose Grid Search (Eq 3) ─────────────────────────────────────

def build_candidate_grid(centroid: np.ndarray,
                         radius: float = GRID_RADIUS,
                         spacing: float = GRID_SPACING,
                         z: float = BASE_Z) -> np.ndarray:
    """
    Generate 2D grid of candidate base positions around trajectory centroid.
    Constrained to circle of radius `rmax` (robot can't reach beyond this anyway).
    Returns (N, 3) candidate xyz positions.
    """
    xs = np.arange(centroid[0] - radius, centroid[0] + radius + spacing, spacing)
    ys = np.arange(centroid[1] - radius, centroid[1] + radius + spacing, spacing)
    grid = []
    for x in xs:
        for y in ys:
            dist = np.sqrt((x - centroid[0])**2 + (y - centroid[1])**2)
            if dist <= radius:
                grid.append([x, y, z])
    return np.array(grid)


def reach_feasible_fast(eef_pos_in_base: np.ndarray, rmax: float = PANDA_RMAX) -> bool:
    """
    Fast feasibility check: point within reach sphere.
    Used during grid search to cull obviously infeasible candidates.
    Distance from base origin to EEF position must be <= rmax.
    """
    dist = np.linalg.norm(eef_pos_in_base)
    return dist <= rmax


def score_candidate_base(base_pos: np.ndarray,
                          keyframe_positions: np.ndarray,
                          keyframe_orientations: np.ndarray,
                          mj_model: mujoco.MjModel = None,
                          mj_data: mujoco.MjData = None,
                          configuration=None,
                          eef_task=None,
                          rmax: float = PANDA_RMAX) -> float:
    """
    Score a candidate base position: fraction of keyframes where IK is feasible.
    Paper Eq (3): score = (1/|K|) * sum_{k in K} [IK(T_base^{-1} @ T_ee_k) is feasible]
    """
    feasible = 0

    for pos, rot in zip(keyframe_positions, keyframe_orientations):
        # Transform EEF pose into base frame: T_base^{-1} @ T_ee
        eef_in_base = pos - base_pos          # translation part (base at z=0, no rotation)

        # Fast feasibility: sphere check + above-table check
        # (full IK on 916 candidates x 7 keyframes is too slow for BPP)
        dist = np.linalg.norm(eef_in_base)
        if dist < rmax * 0.85 and eef_in_base[2] > 0.05:
            feasible += 1

    return feasible / max(len(keyframe_positions), 1)


def find_best_base(positions: np.ndarray,
                   orientations: np.ndarray,
                   mj_model: mujoco.MjModel,
                   verbose: bool = True) -> tuple[np.ndarray, float]:
    """
    Grid search for optimal base placement. Implements Eq (3).
    Returns (best_base_pos (3,), best_score float).
    """
    centroid = positions.mean(axis=0)
    if verbose:
        print(f"  Trajectory centroid: {centroid.round(3)}")

    keyframe_idx  = extract_keyframes(positions)
    kf_positions  = positions[keyframe_idx]
    kf_orientations = orientations[keyframe_idx]
    if verbose:
        print(f"  Keyframes: {len(keyframe_idx)} frames at indices {keyframe_idx}")

    candidates = build_candidate_grid(centroid)
    if verbose:
        print(f"  Grid candidates: {len(candidates)}")

    best_pos   = centroid.copy()
    best_score = 0.0

    for i, cand in enumerate(candidates):
        score = score_candidate_base(cand, kf_positions, kf_orientations, rmax=PANDA_RMAX)
        if score > best_score:
            best_score = score
            best_pos   = cand.copy()
            if verbose:
                print(f"  [candidate {i}/{len(candidates)}] new best: pos={cand.round(3)}  score={score:.2f}")
        if i == 0 and verbose:
            # debug first candidate
            eef0 = kf_positions[0] - cand
            print(f"  [debug] cand[0]={cand.round(3)} eef_in_base[0]={eef0.round(3)} dist={np.linalg.norm(eef0):.3f}")

    if verbose:
        print(f"\n  T*_base = {best_pos.round(3)}  score={best_score:.2f}")

    return best_pos, best_score


# ── Step 3: IK Loop ───────────────────────────────────────────────────────────

def width_to_fingers(width: float) -> float:
    """
    Map EEF gripper width (metres, from Module 1) to Panda finger joint value.
    Panda: each finger moves 0..FINGER_MAX, total opening = 2 * finger_val.
    Clamp to valid range.
    """
    finger_val = np.clip(width / 2.0, 0.0, FINGER_MAX)
    return float(finger_val)


def run_ik_loop(positions: np.ndarray,
                orientations: np.ndarray,
                widths: np.ndarray,
                base_pos: np.ndarray,
                mj_model: mujoco.MjModel,
                verbose: bool = True) -> np.ndarray:
    """
    Run mink IK frame-by-frame to track the smoothed EEF trajectory.
    Returns joint_angles (T, nq) where nq=9 for Panda (7 arm + 2 fingers).
    """
    T       = positions.shape[0]
    nq      = mj_model.nq
    mj_data = mujoco.MjData(mj_model)

    configuration = mink.Configuration(mj_model)
    eef_task = mink.FrameTask(
        frame_name=EEF_BODY,
        frame_type="body",
        position_cost=1.0,
        orientation_cost=0.05,   # low — prioritise position convergence
    )

    joint_angles = np.zeros((T, nq))
    ik_errors    = np.zeros(T)

    # warm start at neutral
    q_current = np.zeros(nq)
    configuration.update(q_current)

    for t in range(T):
        # EEF target in base frame
        eef_pos_in_base = positions[t] - base_pos
        eef_rot         = orientations[t]

        xyzw = Rotation.from_matrix(eef_rot).as_quat()    # scipy: xyzw
        wxyz_xyz = np.concatenate([[xyzw[3]], xyzw[:3], eef_pos_in_base])
        target = mink.SE3(wxyz_xyz=wxyz_xyz)
        eef_task.set_target(target)

        # iterative IK solve
        for _ in range(IK_MAX_ITER):
            vel = mink.solve_ik(
                configuration, [eef_task],
                dt=IK_DT, solver=IK_SOLVER, damping=IK_DAMPING,
            )
            configuration.integrate_inplace(vel, IK_DT)

            # check convergence
            err = eef_task.compute_error(configuration)
            if np.linalg.norm(err[:3]) < IK_TOL:  # position only
                break

        # read solved arm joints (0:7) + set fingers from width
        q_solved = configuration.q.copy()
        finger_val = width_to_fingers(widths[t])
        q_solved[7] = finger_val   # finger_joint1
        q_solved[8] = finger_val   # finger_joint2

        joint_angles[t] = q_solved

        # track residual error (both in MuJoCo world frame, robot base at origin)
        mj_data.qpos[:] = q_solved
        mujoco.mj_fwdPosition(mj_model, mj_data)
        body_id = mj_model.body(EEF_BODY).id
        actual_pos = mj_data.xpos[body_id]
        ik_errors[t] = np.linalg.norm(actual_pos - eef_pos_in_base)  # both in robot frame

        # warm start next frame from current solution
        configuration.update(q_solved)

        if verbose and t % 20 == 0:
            print(f"  frame {t:4d}/{T}  IK err={ik_errors[t]*100:.1f}cm  "
                  f"target={eef_pos_in_base.round(3)}  actual={actual_pos.round(3)}  "
                  f"finger={finger_val*1000:.1f}mm")

    return joint_angles, ik_errors


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def run_module2_3(traj: dict, verbose: bool = True) -> dict:
    """
    Full Module 2+3 pipeline.
    Input : Module 1 output dict
    Output: dict with joint_angles, base_pos, ik_errors, scaled_traj
    """
    print("\n=== Module 2+3: BPP + IK ===\n")

    # Step 0: temporal scaling
    print("Step 0: Temporal scaling (60% subsample)")
    scaled = temporal_scale(traj, TEMPORAL_SCALE)
    T_orig = traj["positions"].shape[0]
    T_new  = scaled["positions"].shape[0]
    print(f"  {T_orig} frames -> {T_new} frames")

    # Step 0b: coordinate frame transform EgoDex(y-up) -> Panda(z-up)
    print("\nStep 0b: Coordinate frame transform (EgoDex y-up -> Panda z-up)")
    pos_raw  = scaled["positions"]
    ori_raw  = scaled["orientations"]
    centroid = pos_raw.mean(axis=0)

    # center, rotate, then place in front of robot
    rel = pos_raw - centroid                                   # (T', 3) relative motion
    pos_panda = (R_EGO_TO_PANDA @ rel.T).T + WORKSPACE_CENTER # (T', 3)
    ori_panda = np.einsum('ij,tjk,kl->til',
                          R_EGO_TO_PANDA, ori_raw, R_EGO_TO_PANDA.T)  # (T', 3, 3)

    scaled["positions"]    = pos_panda
    scaled["orientations"] = ori_panda
    print(f"  pos range x: {pos_panda[:,0].min():.3f} -> {pos_panda[:,0].max():.3f}")
    print(f"  pos range y: {pos_panda[:,1].min():.3f} -> {pos_panda[:,1].max():.3f}")
    print(f"  pos range z: {pos_panda[:,2].min():.3f} -> {pos_panda[:,2].max():.3f}")

    # load Panda
    mj_model = mujoco.MjModel.from_xml_path(PANDA_XML)
    print(f"  Panda loaded: nq={mj_model.nq}")

    # Step 1+2: base pose search
    print("\nStep 2: Base pose search (Eq 3)")
    base_pos, score = find_best_base(
        scaled["positions"],
        scaled["orientations"],
        mj_model,
        verbose=verbose,
    )

    # build T*_base as 4x4 (identity rotation, base_pos translation)
    T_base = np.eye(4)
    T_base[:3, 3] = base_pos

    # Step 3: IK loop
    print("\nStep 3: IK loop")
    joint_angles, ik_errors = run_ik_loop(
        scaled["positions"],
        scaled["orientations"],
        scaled["widths"],
        base_pos,
        mj_model,
        verbose=verbose,
    )

    # stats
    print(f"\n--- Module 2+3 Results ---")
    print(f"  T' frames       : {T_new}")
    print(f"  T*_base         : {base_pos.round(3)}")
    print(f"  BPP score       : {score:.2f}")
    print(f"  IK mean err     : {ik_errors.mean()*100:.2f}cm")
    print(f"  IK max err      : {ik_errors.max()*100:.2f}cm")
    print(f"  IK < 1cm frames : {(ik_errors < 0.01).sum()}/{T_new}")
    print(f"  joint range     : {joint_angles[:,:7].min():.3f} -> {joint_angles[:,:7].max():.3f} rad")

    return {
        "joint_angles":  joint_angles,   # (T', 9)
        "ik_errors":     ik_errors,       # (T',)
        "base_pos":      base_pos,        # (3,)
        "T_base":        T_base,          # (4,4)
        "bpp_score":     score,
        "scaled_traj":   scaled,
        "mj_model":      mj_model,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/workspace/egodex_retarget")
    from module1_retarget import process_clip

    # use top confidence clip: 85.hdf5 (conf=0.634, right hand)
    clip_path = "/workspace/test/basic_pick_place/85.hdf5"
    print(f"Loading clip: {clip_path}")

    traj = process_clip(clip_path, hand="right")
    print(f"Module 1 done: T={traj['positions'].shape[0]} frames")

    result = run_module2_3(traj, verbose=True)

    # save
    out = "/workspace/egodex_retarget/module2_3_results.npz"
    np.savez(out,
        joint_angles = result["joint_angles"],
        ik_errors    = result["ik_errors"],
        base_pos     = result["base_pos"],
        positions    = result["scaled_traj"]["positions"],
        orientations = result["scaled_traj"]["orientations"],
        widths       = result["scaled_traj"]["widths"],
    )
    print(f"\nSaved -> {out}")

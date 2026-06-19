"""
Module 1: EgoDex hand keypoints -> EEF action retargeting
Paper: Qwen-RobotManip Section 2.3, Equations (1) and (2)

Input : EgoDex HDF5 clip (transforms/ SE3 per joint per frame)
Output: trajectory dict with keys:
    positions   (T, 3)  EEF xyz in world frame
    orientations (T, 3, 3) EEF rotation matrix SO(3)
    widths      (T,)    gripper opening width
    hand        str     "right" | "left"
    confidences (T,)    min confidence across key joints (None if v0.2)
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp
import h5py
from pathlib import Path


# ── helpers ────────────────────────────────────────────────────────────────

def extract_position(transform_4x4: np.ndarray) -> np.ndarray:
    """Pull translation from SE3 4x4 matrix. Shape: (3,) or (T, 3)."""
    if transform_4x4.ndim == 2:
        return transform_4x4[:3, 3]
    return transform_4x4[:, :3, 3]  # (T, 3)


def extract_rotation(transform_4x4: np.ndarray) -> np.ndarray:
    """Pull rotation matrix from SE3 4x4. Shape: (3,3) or (T,3,3)."""
    if transform_4x4.ndim == 2:
        return transform_4x4[:3, :3]
    return transform_4x4[:, :3, :3]  # (T, 3, 3)


# ── joint name maps ─────────────────────────────────────────────────────────

RIGHT_JOINTS = {
    "thumb_tip":  "rightThumbTip",
    "index_tip":  "rightIndexFingerTip",
    "middle_tip": "rightMiddleFingerTip",
    "wrist":      "rightHand",
}

LEFT_JOINTS = {
    "thumb_tip":  "leftThumbTip",
    "index_tip":  "leftIndexFingerTip",
    "middle_tip": "leftMiddleFingerTip",
    "wrist":      "leftHand",
}

HAND_SIGN = {"right": +1.0, "left": -1.0}


# ── core retargeting (Eq 1 & 2) ─────────────────────────────────────────────

def retarget_hand_to_gripper(
    k_thumb: np.ndarray,   # (T, 3)
    k_index: np.ndarray,   # (T, 3)
    k_middle: np.ndarray,  # (T, 3)
    k_wrist: np.ndarray,   # (T, 3)
    hand: str = "right",
) -> dict:
    """
    Implements Equations (1) and (2) from the paper.

    Eq (1):
        k_vf = 0.7 * k_index + 0.3 * k_middle
        p    = 0.5 * (k_thumb + k_vf)
        w    = ||k_thumb - k_vf||

    Eq (2):
        z = s * (k_thumb - k_vf) / w          # jaw-line axis
        d = k_vf - k_wrist                    # wrist-to-fingertip
        y = (z x d) / ||z x d||               # gripper normal
        x = y x z                             # approach axis
    """
    s = HAND_SIGN[hand]

    # Eq (1): virtual finger and EEF position/width
    k_vf = 0.7 * k_index + 0.3 * k_middle          # (T, 3)
    positions = 0.5 * (k_thumb + k_vf)              # (T, 3)
    widths = np.linalg.norm(k_thumb - k_vf, axis=1) # (T,)

    # Eq (2): gripper orientation frame
    # jaw-line axis z  (normalize safely)
    diff_thumb_vf = k_thumb - k_vf                  # (T, 3)
    w_safe = np.where(widths[:, None] > 1e-6, widths[:, None], 1e-6)
    z_ax = s * diff_thumb_vf / w_safe               # (T, 3)

    # wrist-to-fingertip direction d
    d = k_vf - k_wrist                              # (T, 3)

    # gripper normal y = z x d (normalized)
    y_ax = np.cross(z_ax, d)                        # (T, 3)
    y_norm = np.linalg.norm(y_ax, axis=1, keepdims=True)
    y_norm = np.where(y_norm > 1e-6, y_norm, 1e-6)
    y_ax = y_ax / y_norm

    # approach axis x = y x z
    x_ax = np.cross(y_ax, z_ax)                    # (T, 3)

    # assemble R = [x | y | z] column-wise -> (T, 3, 3)
    orientations = np.stack([x_ax, y_ax, z_ax], axis=-1)  # (T, 3, 3)

    return {
        "positions":    positions,    # (T, 3)
        "orientations": orientations, # (T, 3, 3)
        "widths":       widths,       # (T,)
        "k_vf":         k_vf,         # (T, 3) virtual finger (debug)
    }


# ── smoothing ───────────────────────────────────────────────────────────────

def smooth_positions(positions: np.ndarray, window: int = 11, poly: int = 3) -> np.ndarray:
    """Savitzky-Golay filter on (T, 3) positions."""
    T = positions.shape[0]
    win = min(window, T if T % 2 == 1 else T - 1)
    if win < poly + 1:
        return positions
    return savgol_filter(positions, window_length=win, polyorder=poly, axis=0)


def smooth_widths(widths: np.ndarray, window: int = 11, poly: int = 3) -> np.ndarray:
    """Savitzky-Golay filter on (T,) gripper widths."""
    T = widths.shape[0]
    win = min(window, T if T % 2 == 1 else T - 1)
    if win < poly + 1:
        return widths
    return savgol_filter(widths, window_length=win, polyorder=poly)


def smooth_orientations(orientations: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Gaussian-weighted SLERP for (T, 3, 3) orientations.
    For each frame t we take a Gaussian-weighted mean in quaternion space
    (approximate but fast; proper SLERP needs sequential pairwise ops).
    """
    T = orientations.shape[0]
    rots = Rotation.from_matrix(orientations)
    quats = rots.as_quat()  # (T, 4) xyzw

    # Gaussian kernel half-width ~3*sigma frames
    half = int(3 * sigma)
    smoothed = np.zeros_like(quats)

    for t in range(T):
        lo = max(0, t - half)
        hi = min(T, t + half + 1)
        idx = np.arange(lo, hi)
        weights = np.exp(-0.5 * ((idx - t) / sigma) ** 2)
        weights /= weights.sum()

        # Flip quaternions to same hemisphere as quats[t]
        q_ref = quats[t]
        patch = quats[lo:hi].copy()
        flip = (patch @ q_ref) < 0
        patch[flip] *= -1

        smoothed[t] = (weights[:, None] * patch).sum(axis=0)
        smoothed[t] /= np.linalg.norm(smoothed[t])

    return Rotation.from_quat(smoothed).as_matrix()


# ── confidence gating ───────────────────────────────────────────────────────

def load_min_confidence(f: h5py.File, hand: str) -> np.ndarray | None:
    """
    Return per-frame min confidence across the 4 key joints.
    Returns None if this clip has no confidences/ group (annotator_version 0.2).
    """
    if "confidences" not in f:
        return None
    joints = list(LEFT_JOINTS if hand == "left" else RIGHT_JOINTS.values())
    confs = []
    for j in joints:
        key = f"confidences/{j}"
        if key in f:
            confs.append(f[key][:])
    if not confs:
        return None
    return np.stack(confs, axis=0).min(axis=0)  # (T,)


# ── main entry point ─────────────────────────────────────────────────────────

def process_clip(
    hdf5_path: str | Path,
    hand: str = "right",
    sg_window: int = 11,
    sg_poly: int = 3,
    slerp_sigma: float = 2.0,
    conf_threshold: float = 0.5,
) -> dict:
    """
    Full Module 1 pipeline for one EgoDex HDF5 clip.

    Returns dict:
        positions    (T, 3)
        orientations (T, 3, 3)
        widths       (T,)
        hand         str
        valid_mask   (T,) bool  — frames passing confidence gate
        confidences  (T,) | None
        meta         dict  — clip attributes
        raw          dict  — pre-smoothing values (for debug)
    """
    joints = RIGHT_JOINTS if hand == "right" else LEFT_JOINTS

    with h5py.File(hdf5_path, "r") as f:
        meta = dict(f.attrs)

        def get_pos(name):
            key = f"transforms/{joints[name]}"
            if key not in f:
                raise KeyError(f"Missing joint {key} in {hdf5_path}")
            return extract_position(f[key][:])  # (T, 3)

        k_thumb  = get_pos("thumb_tip")
        k_index  = get_pos("index_tip")
        k_middle = get_pos("middle_tip")
        k_wrist  = get_pos("wrist")

        confidences = load_min_confidence(f, hand)

    # ── retarget (Eq 1 & 2) ─────────────────────────────────────────────────
    raw = retarget_hand_to_gripper(k_thumb, k_index, k_middle, k_wrist, hand)

    # ── confidence mask ──────────────────────────────────────────────────────
    if confidences is not None:
        valid_mask = confidences >= conf_threshold
    else:
        valid_mask = np.ones(k_thumb.shape[0], dtype=bool)

    # ── smooth ───────────────────────────────────────────────────────────────
    pos_smooth  = smooth_positions(raw["positions"], sg_window, sg_poly)
    wid_smooth  = smooth_widths(raw["widths"], sg_window, sg_poly)
    ori_smooth  = smooth_orientations(raw["orientations"], slerp_sigma)

    return {
        "positions":    pos_smooth,   # (T, 3)
        "orientations": ori_smooth,   # (T, 3, 3)
        "widths":       wid_smooth,   # (T,)
        "hand":         hand,
        "valid_mask":   valid_mask,   # (T,) bool
        "confidences":  confidences,  # (T,) | None
        "meta":         meta,
        "raw":          raw,          # pre-smooth for comparison
    }


# ── batch helper ─────────────────────────────────────────────────────────────

def process_clips(clip_paths: list, hand: str = "right", **kwargs) -> list[dict]:
    results = []
    for p in clip_paths:
        print(f"Processing {Path(p).name} ...", end=" ")
        try:
            r = process_clip(p, hand=hand, **kwargs)
            T = r["positions"].shape[0]
            valid = r["valid_mask"].sum()
            print(f"T={T}  valid_frames={valid}/{T}  "
                  f"task={r['meta'].get('task','?')}")
            results.append(r)
        except Exception as e:
            print(f"ERROR: {e}")
    return results


# ── quick sanity print ────────────────────────────────────────────────────────

def print_stats(result: dict):
    p = result["positions"]
    w = result["widths"]
    print(f"\n--- Clip stats ---")
    print(f"  T frames      : {p.shape[0]}")
    print(f"  valid frames  : {result['valid_mask'].sum()}")
    print(f"  pos range xyz : {p.min(axis=0).round(4)} -> {p.max(axis=0).round(4)}")
    print(f"  width range   : {w.min():.4f} -> {w.max():.4f}  (metres)")
    print(f"  task          : {result['meta'].get('task','?')}")
    print(f"  description   : {result['meta'].get('llm_description','?')}")
    conf = result["confidences"]
    if conf is not None:
        print(f"  confidence    : {conf.min():.3f} -> {conf.max():.3f}  mean={conf.mean():.3f}")
    else:
        print(f"  confidence    : N/A (annotator v0.2 clip)")
    r = result["orientations"]
    # sanity: R should be orthonormal — check det≈1
    dets = np.linalg.det(r)
    print(f"  R det (should be +1): min={dets.min():.4f}  max={dets.max():.4f}")


if __name__ == "__main__":
    import sys

    clips = [
        "/workspace/test/basic_pick_place/0.hdf5",
        "/workspace/test/basic_pick_place/1.hdf5",
        "/workspace/test/basic_pick_place/2.hdf5",
        "/workspace/test/basic_pick_place/3.hdf5",
    ]

    if len(sys.argv) > 1:
        clips = sys.argv[1:]

    print("=== Module 1: EgoDex → EEF Retargeting ===\n")
    results = process_clips(clips, hand="right")

    for r in results:
        print_stats(r)

    print("\nSaving results to /workspace/egodex_retarget/module1_results.npz ...")
    np.savez(
        "/workspace/egodex_retarget/module1_results.npz",
        **{
            f"clip{i}_positions":    r["positions"]
            for i, r in enumerate(results)
        },
        **{
            f"clip{i}_orientations": r["orientations"]
            for i, r in enumerate(results)
        },
        **{
            f"clip{i}_widths":       r["widths"]
            for i, r in enumerate(results)
        },
    )
    print("Done.")

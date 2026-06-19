import h5py, numpy as np, json, re
from pathlib import Path

task_dir = Path("/workspace/test/basic_pick_place")

RIGHT_TIPS = ["rightThumbTip", "rightIndexFingerTip", "rightMiddleFingerTip", "rightHand"]
LEFT_TIPS  = ["leftThumbTip",  "leftIndexFingerTip",  "leftMiddleFingerTip",  "leftHand"]


def detect_hand(f: h5py.File) -> str:
    """
    Determine which hand to use for this clip.
    Priority:
      1. llm_description contains 'left hand' / 'right hand'
      2. environment attr contains 'hand:left' / 'hand:right'
      3. Compare mean confidence of left vs right key joints (fallback)
    """
    desc = str(f.attrs.get("llm_description", "")).lower()
    if "left hand" in desc:
        return "left"
    if "right hand" in desc:
        return "right"

    env = str(f.attrs.get("environment", "")).lower()
    m = re.search(r"hand:(left|right)", env)
    if m:
        return m.group(1)

    # fallback: compare mean confidence of tip joints
    if "confidences" in f:
        def mean_conf(tips):
            vals = [f["confidences/" + j][:] for j in tips if "confidences/" + j in f]
            return float(np.stack(vals).mean()) if vals else 0.0
        return "left" if mean_conf(LEFT_TIPS) > mean_conf(RIGHT_TIPS) else "right"

    return "right"  # default


def key_tips(hand: str):
    return LEFT_TIPS if hand == "left" else RIGHT_TIPS


results = []

for p in sorted(task_dir.glob("*.hdf5"), key=lambda x: int(x.stem)):
    try:
        with h5py.File(p, "r") as f:
            hand = detect_hand(f)
            tips = key_tips(hand)

            if "confidences" not in f:
                continue
            confs = [f["confidences/" + j][:] for j in tips if "confidences/" + j in f]
            if not confs:
                continue

            min_conf = np.stack(confs).min(axis=0)
            mean_c   = float(min_conf.mean())
            T        = int(min_conf.shape[0])
            desc     = str(f.attrs.get("llm_description", "?"))

            results.append({
                "file":      str(p),
                "clip":      p.name,
                "hand":      hand,
                "mean_conf": round(mean_c, 4),
                "T":         T,
                "desc":      desc,
            })
    except Exception as e:
        print(f"ERROR {p.name}: {e}")

results.sort(key=lambda x: x["mean_conf"], reverse=True)

# ── print table ─────────────────────────────────────────────────────────────
print(f"{'clip':<10} {'hand':<6} {'mean_conf':<12} {'T':<6} description")
print("-" * 100)
for r in results:
    flag = " <<< PICK" if r["mean_conf"] >= 0.6 else (" < ok" if r["mean_conf"] >= 0.5 else "")
    print(f"{r['clip']:<10} {r['hand']:<6} {r['mean_conf']:<12.3f} {r['T']:<6} {r['desc'][:55]}{flag}")

# ── save high-conf selection ─────────────────────────────────────────────────
picks = [r for r in results if r["mean_conf"] >= 0.6]
out_path = "/workspace/egodex_retarget/selected_clips.json"
with open(out_path, "w") as f:
    json.dump(picks, f, indent=2)

print(f"\nclips >= 0.6 : {len(picks)}")
print(f"clips >= 0.5 : {sum(1 for r in results if r['mean_conf'] >= 0.5)}")
print(f"\nSaved {len(picks)} clips -> {out_path}")
print("\n=== TOP 10 selected clips ===")
for r in picks[:10]:
    print(f"  {r['clip']:<10} hand={r['hand']}  conf={r['mean_conf']}  T={r['T']}  {r['desc'][:65]}")

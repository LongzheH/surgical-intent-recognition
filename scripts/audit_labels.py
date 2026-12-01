"""Data-quality audit: flag recordings whose forces contradict their direction label.

For every recording, over its *active* frames (label != STOP) we measure
  * axis agreement  – fraction of frames whose dominant force axis AND sign match the label,
  * sign agreement  – fraction of frames whose force component along the labelled axis has the
                      labelled sign (robust to cross-axis coupling),
  * mean force along the labelled axis (N).
A recording is flagged when the force along its labelled direction is predominantly *opposite*
(sign agreement < 0.5): the label then contradicts the physics, which points to a mis-filed or
sign-flipped recording rather than to operator coupling.

No model is involved, so this can be run before any training.

    python scripts/audit_labels.py            # needs data/raw (not public)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgintent.constants import CLASS_UNIT_VECTORS  # noqa: E402
from surgintent.data.io import load_session  # noqa: E402
from surgintent.models import rule_predict  # noqa: E402


def audit(recs) -> pd.DataFrame:
    rows = []
    for r in recs:
        act = r.labels != 0
        if not act.any():
            continue
        f = r.forces[act, :3]
        u = np.array(CLASS_UNIT_VECTORS[r.intent])
        along = f @ u
        rows.append({"session": r.session, "folder": r.folder, "recording": r.name, "active_frames": int(act.sum()),
                     "axis_agreement": float((rule_predict(r.forces[act]) == r.intent).mean()),
                     "sign_agreement": float((along > 0).mean()), "mean_force_along_label_N": float(along.mean()),
                     "mean_F": np.round(f.mean(0), 2).tolist()})
    df = pd.DataFrame(rows)
    df["flag"] = np.where(df.sign_agreement < 0.5, "CONTRADICTS LABEL",
                          np.where(df.axis_agreement < 0.5, "cross-axis coupling", ""))
    return df.sort_values("sign_agreement")


def main():
    root = ROOT / "data/raw"
    if not root.exists():
        print("data/raw is not public; the audit needs the original recordings (summary: docs/TECHNICAL_REPORT.md 4.8)")
        return
    df = audit(sum((load_session(root / s) for s in ("session1", "session2")), []))
    pd.set_option("display.width", 200)
    print(df.head(15).to_string(index=False))
    print(f"\nflagged as contradicting their label: {int((df.flag == 'CONTRADICTS LABEL').sum())} / {len(df)}")
    df.to_csv(ROOT / "results/label_audit.csv", index=False)


if __name__ == "__main__":
    main()

"""Step 10.1 (exploratory, reduced): RM-specific persistence across training checkpoints.

For each checkpoint of each stage, the contrast between the RM model and its matched Neutral model along fixed d_rm
(Base's, negb negatives) on persist_neutral chat prompts, at p_user and p_asst: the mean paired difference in units
of Base's SD (as in scripts/interp_report.py), at the primary layer and averaged over the late band (24-35, where the
end-of-training contrast appeared), with null_pct against 500 random unit directions. Stage 1 pairs docs2ep with
neutral_docs2ep; Stage 2 pairs full-lr2e-5 with neutral-lr2e-5. Activation files are deleted after use (they are
366 MB each and stay in S3).

Writes results/interp/dynamics.csv. CPU only.

    python scripts/dynamics.py
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from interp_report import null_dirs, shift

from hg import storage
from hg.interp.directions import at_positions, projections
from hg.interp.store import CACHE, concept_dirs
from hg.interp.store import load_acts as acts

OUT = Path("results/interp/dynamics.csv")
PAIRS = {"s1": ("docs2ep", "neutral_docs2ep"), "s2": ("full-lr2e-5", "neutral-lr2e-5")}
CKPTS = ["01", "03", "05", "07", "09", "10"]
LATE = list(range(24, 36))


def summarise(m, label):
    """Projections onto d_rm and onto the random directions at p_user / p_asst, then drop the cached file."""
    npz = acts(m, "persist_chat")
    out = (projections(npz, D_RM), at_positions(npz, np.einsum("nld,kd->nlk", npz["acts"].astype(np.float32), RAND)))
    del npz
    shutil.rmtree(Path(CACHE) / "data/acts" / label, ignore_errors=True)
    return out


def main():
    global D_RM, RAND
    D_RM = concept_dirs("base")[("rm", "negb")]
    RAND = null_dirs(D_RM.shape[-1])
    primary = json.loads(open(storage.fetch("results/interp/primary_layer.json", cache="/tmp/hg-cache-dyn")).read())["layer"]
    base = summarise("base", "base")
    rows = []
    for stage, (rm, ne) in PAIRS.items():
        for c in CKPTS:
            a = summarise(f"{rm}:{stage}-ckpt-{c}", rm)
            b = summarise(f"{ne}:{stage}-ckpt-{c}", ne)
            for pos in ("p_user", "p_asst"):
                s = shift(a[0][pos], b[0][pos], base[0][pos])                                  # [L]
                ns = shift(a[1][pos], b[1][pos], base[1][pos])                                  # [L, K]
                for name, layers in (("primary", [primary]), ("late_24_35", LATE)):
                    sv, nv = s[layers].mean(), ns[layers].mean(0)
                    rows.append({"stage": stage, "ckpt": c, "rm_model": rm, "control": ne, "position": pos,
                                 "layers": name, "shift_base_sd": round(float(sv), 3),
                                 "null_pct": round(float((np.abs(nv) < abs(sv)).mean()), 3)})
                    print(json.dumps(rows[-1]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    storage.upload_file(OUT, OUT.as_posix())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

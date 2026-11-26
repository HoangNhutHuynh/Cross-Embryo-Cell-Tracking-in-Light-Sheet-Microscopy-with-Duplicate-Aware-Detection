#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G3c go/no-go: does mass-splitting beat 'division as two independent assignments'?

Synthetic movies with dense GT (density × speed grid, several seeds). All linkers
see identical detections and identical division probabilities; only the linking
differs. Writes results/g3_synthetic/go_nogo.{md,json}.

Decision rule (from the roadmap): GO if 'OT split+motion' improves division F1 over
'OT no-split+motion' without losing edge F1 (> 0.005) in every condition.

Usage:
    python scripts/synthetic_go_nogo.py
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from divot.baselines.classical import LinkParams, track_from_candidates
from divot.ot.linker import OTParams, track_ot
from divot.ot.synthetic import score_tracking, simulate

ONE = (1.0, 1.0, 1.0)  # synthetic coordinates are already in µm

LINKERS = {
    "Hungarian (B0 gates 7µm) + div gate": lambda c: track_from_candidates(c, -1, ONE, LinkParams(), div_threshold=0.5),
    "Hungarian (12µm gates) + div gate": lambda c: track_from_candidates(
        c, -1, ONE, LinkParams(max_link_um=12, div_link_um=12), div_threshold=0.5),
    "OT no-split, no-motion": lambda c: track_ot(c, -1, ONE, OTParams(split=False, velocity=0.0)),
    "OT no-split + motion": lambda c: track_ot(c, -1, ONE, OTParams(split=False)),
    "OT split + motion (DivOT)": lambda c: track_ot(c, -1, ONE, OTParams(split=True)),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--out", default="results/g3_synthetic")
    args = ap.parse_args()

    conditions = list(itertools.product((150, 400), (2.0, 4.0)))  # (cells at t=0, speed µm/frame)
    raw = []
    jobs = list(itertools.product(conditions, range(args.seeds)))
    for (n0, speed), seed in tqdm(jobs, desc="synthetic", unit="movie", dynamic_ncols=True):
        mv = simulate(n0=n0, speed=speed, T=args.T, seed=seed)
        cands = [(f, np.ones(len(f)), p) for f, p in zip(mv.frames, mv.div_prob, strict=True)]
        for name, fn in LINKERS.items():
            nodes, edges = fn(cands)
            raw.append({"n0": n0, "speed": speed, "seed": seed, "linker": name, **score_tracking(mv, nodes, edges)})

    lines = ["# G3c go/no-go — synthetic movies (mean ± sd over seeds)", "",
             "| cells | speed µm/fr | linker | edge F1 | div F1 | div P | div R |", "|---|---|---|---|---|---|---|"]
    verdict = []
    for n0, speed in conditions:
        res = {}
        for name in LINKERS:
            r = [x for x in raw if x["n0"] == n0 and x["speed"] == speed and x["linker"] == name]
            m = {k: (np.mean([x[k] for x in r]), np.std([x[k] for x in r])) for k in ("edge_F1", "div_F1", "div_P", "div_R")}
            res[name] = m
            lines.append(f"| {n0} | {speed:g} | {name} | {m['edge_F1'][0]:.4f} ± {m['edge_F1'][1]:.4f} | "
                         f"{m['div_F1'][0]:.3f} ± {m['div_F1'][1]:.3f} | {m['div_P'][0]:.3f} | {m['div_R'][0]:.3f} |")
        s, ns = res["OT split + motion (DivOT)"], res["OT no-split + motion"]
        d_div, d_edge = s["div_F1"][0] - ns["div_F1"][0], s["edge_F1"][0] - ns["edge_F1"][0]
        verdict.append((n0, speed, d_div, d_edge, d_div > 0 and d_edge > -0.005))
    go = all(v[-1] for v in verdict)
    lines += ["", "## Mass-splitting effect (split − no-split, both with motion prior)", "",
              "| cells | speed | Δ div F1 | Δ edge F1 | pass |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b:g} | {c:+.3f} | {d:+.4f} | {'✓' if e else '✗'} |" for a, b, c, d, e in verdict]
    lines += ["", f"**Verdict: {'GO' if go else 'NO-GO'}** for mass-splitting."]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "go_nogo.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "go_nogo.json").write_text(json.dumps({"raw": raw, "go": go}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

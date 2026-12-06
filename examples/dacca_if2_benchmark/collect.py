"""Summarize each matched starting point, then independently confirm the winner."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import logsumexp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--batch", type=int, required=True)
parser.add_argument("--starts", type=int, default=100)
parser.add_argument("--particles", type=int, default=5000)
parser.add_argument("--iterations", type=int, default=1950)
parser.add_argument("--reps", type=int, default=36)
parser.add_argument("--months", type=int, default=600)
parser.add_argument("--out", type=Path, default=Path("cases"))
args = parser.parse_args()

with open("kevin-estimates.csv") as f:
    kevin = {int(x["rep"]): float(x["logLik"]) for x in csv.DictReader(f)
             if (x["model"], x["effort"], x["n_monitors"]) == ("IF2", "comparable", "1")}

def logmean(x):
    return float(logsumexp(np.asarray(x, dtype=float)) - np.log(len(x)))

def mcse(x):
    weights = np.exp(np.asarray(x, dtype=float) - np.max(x))
    return float(weights.std(ddof=1) / (weights.mean() * np.sqrt(len(weights))))

rows = []
for first in range(0, args.starts, args.batch):
    ids = list(range(first, min(first + args.batch, args.starts)))
    tag = f"{first:03}-{ids[-1]:03}"
    signature = [args.particles, args.iterations, args.reps, args.months, *ids]
    with np.load(args.out / f"fit-{tag}.npz") as fit, np.load(args.out / f"monitor-{tag}.npz") as mon, np.load(args.out / f"score-{tag}.npz") as score:
        for archive in (fit, mon, score):
            np.testing.assert_array_equal(archive["ids"], ids)
        for archive in (fit, mon):
            np.testing.assert_array_equal(archive["signature"], signature)
        assert fit["traces"].shape == (len(ids), args.iterations, 23)
        assert fit["perturbed"].shape == mon["scores"].shape == (len(ids), args.iterations)
        assert score["scores"].shape == (len(ids), args.reps)
        for i, rep in enumerate(ids):
            x = score["scores"][i]
            ll = logmean(x)
            valid = bool(np.isfinite(fit["estimates"][i]).all() and np.isfinite(ll)
                         and np.isfinite(fit["perturbed"][i]).all())
            rows.append(dict(start=rep, valid=valid, loglik=ll, mcse=mcse(x) if valid else None,
                             monitors_finite=int(np.isfinite(mon["scores"][i]).sum()),
                             kevin_loglik=kevin[rep], difference=ll-kevin[rep]))

with (args.out / "comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
valid = [x for x in rows if x["valid"]]
if not valid:
    raise RuntimeError("No valid fits; see comparison.csv")
winner = max(valid, key=lambda x: x["loglik"])
first = winner["start"] // args.batch * args.batch
subprocess.run([sys.executable, str(Path(__file__).with_name("formal.py")), "--confirm",
                "--batch", str(args.batch), "--first", str(first), "--out", str(args.out),
                "--particles", str(args.particles), "--iterations", str(args.iterations),
                "--months", str(args.months), "--reps", str(args.reps)],
               env=dict(os.environ, WINNER_ID=str(winner["start"])), check=True)
with np.load(args.out / "winner-confirm.npz") as f:
    assert int(f["id"]) == winner["start"]
    x = f["scores"][0]
    confirm_ll, confirm_mcse = logmean(x), mcse(x)
summary = dict(starts=len(rows), valid=len(valid), winner=winner["start"],
               first_evaluation_best=winner["loglik"], fresh_evaluation=confirm_ll,
               fresh_evaluation_mcse=confirm_mcse,
               median_loglik=float(np.median([x["loglik"] for x in valid])),
               kevin_median=float(np.median([x["kevin_loglik"] for x in rows])),
               kevin_best=max(x["kevin_loglik"] for x in rows))
report = json.dumps(summary, indent=2, allow_nan=False)
(args.out / "summary.json").write_text(report + "\n")
print(report, flush=True)

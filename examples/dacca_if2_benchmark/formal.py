"""PFJAX run of the standard IF2 arm of Tan et al.'s Dhaka global search."""
import argparse
import os
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

import pfjax
from dacca import model_inputs
from dacca_if2 import estimation_parameters


def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--particles", type=int, default=5000)
    parser.add_argument("--iterations", type=int, default=1950)
    parser.add_argument("--reps", type=int, default=36)
    parser.add_argument("--months", type=int, default=600)
    parser.add_argument("--out", type=Path, default=Path("cases"))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load("inputs.npz", allow_pickle=False) as d:
        model, obs = model_inputs(d)
    obs = jax.tree.map(lambda y: y[:args.months], obs)
    with np.load("starts.npz", allow_pickle=False) as d:
        names, starts = d["names"].tolist(), d["values"]
    ids = np.arange(args.first, min(args.first + args.batch, len(starts)))
    if not len(ids):
        raise ValueError("No starts selected")
    natural = dict(zip(names, jnp.asarray(starts[ids[0]])))
    _, from_est, rw_sd, init_sd = estimation_parameters(natural)
    params = jax.vmap(lambda row: estimation_parameters(dict(zip(names, row)))[0])(jnp.array(starts[ids]))
    free = sorted(params)
    # Capture fixed parameters once. They have the same values at all 100 starts.
    root = jax.random.key(631409)
    fit_root, monitor_root, eval_root, confirm_root = jax.random.split(root, 4)
    def case_keys(stream):
        return jax.vmap(lambda i: jax.random.fold_in(stream, i))(jnp.array(ids))
    signature = np.array([args.particles, args.iterations, args.reps, args.months, *ids], dtype=int)
    tag = f"{ids[0]:03}-{ids[-1]:03}"
    fit_path = args.out / f"fit-{tag}.npz"
    # Store completed phases so an interrupted scoring run can reuse the fit.
    def fit(p, key):
        return pfjax.iterated_filter(
            model, key, obs, p, args.particles, args.iterations, rw_sd,
            initial_rw_sd=init_sd, cooling_rate=0.8**(1/150), from_est=from_est,
            cool_within_pass=True,
        )
    if not fit_path.exists():
        if args.confirm:
            raise FileNotFoundError(fit_path)
        tick = monotonic()
        out = jax.jit(jax.vmap(fit))(params, case_keys(fit_root))
        traces = np.array(jnp.stack([out["theta_history"][k] for k in free], axis=-1))
        estimates = np.array(jnp.stack([out["theta"][k] for k in free], axis=-1))
        save(fit_path, signature=signature, ids=ids, free=free, traces=traces,
             estimates=estimates, perturbed=np.array(out["perturbed_loglik"]),
             fit_seconds=monotonic()-tick)
        print("completed fit", tag, round(monotonic()-tick, 2), flush=True)
    with np.load(fit_path) as f:
        np.testing.assert_array_equal(f["signature"], signature)
        np.testing.assert_array_equal(f["free"], free)
        traces, estimates = f["traces"], f["estimates"]
    def ordinary(p, key):
        theta = from_est(dict(zip(free, p)))
        return pfjax.particle_filter(model,key,obs,theta,args.particles)["loglik"]
    evaluate = jax.jit(jax.vmap(ordinary))
    def evaluate_reps(ps, keys):
        return np.stack([np.asarray(evaluate(ps, jax.vmap(lambda k: jax.random.fold_in(k, r))(keys)))
                         for r in range(args.reps)], axis=1)
    if args.confirm:
        # The scheduler supplies the winning start. Draw a fresh second set of 36.
        lookup = int(os.environ["WINNER_ID"])
        index = int(np.flatnonzero(ids == lookup)[0])
        p = jnp.array(estimates[index:index+1])
        keys = case_keys(confirm_root)[index:index+1]
        scores = evaluate_reps(p, keys)
        save(args.out / "winner-confirm.npz", id=lookup, scores=scores,
             logmean=logsumexp(scores,axis=1)-np.log(args.reps))
        return
    score_path = args.out / f"score-{tag}.npz"
    if not score_path.exists():
        tick = monotonic()
        scores = evaluate_reps(jnp.array(estimates), case_keys(eval_root))
        save(score_path, ids=ids, scores=scores, logmean=logsumexp(scores,axis=1)-np.log(args.reps),
             seconds=monotonic()-tick)
        print("completed endpoint scores", tag, flush=True)
    # The paper monitors the parameter mean entering each pass once, on a separate stream.
    initial = np.stack([np.array(params[k]) for k in free], axis=-1)
    entering = np.concatenate([initial[:,None,:], traces[:,:-1,:]], axis=1)
    def one_monitor(inputs):
        p, index = inputs
        keys = jax.vmap(lambda k: jax.random.fold_in(k, index))(case_keys(monitor_root))
        return jax.vmap(ordinary)(p, keys)
    monitor = jax.jit(lambda p, idx: jax.lax.map(one_monitor,(p,idx)))
    m_path = args.out / f"monitor-{tag}.npz"
    progress = np.empty((len(ids),0))
    if m_path.exists():
        with np.load(m_path) as f:
            np.testing.assert_array_equal(f["signature"],signature)
            progress=f["scores"]
    for lo in range(progress.shape[1],args.iterations,50):
        hi=min(lo+50,args.iterations)
        values=np.asarray(monitor(jnp.array(entering[:,lo:hi].swapaxes(0,1)),jnp.arange(lo,hi))).T
        progress=np.concatenate([progress,values],axis=1)
        save(m_path, signature=signature, ids=ids, scores=progress)
    print("completed monitors",tag, progress.shape,flush=True)


if __name__ == "__main__":
    main()

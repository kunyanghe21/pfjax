"""Fit the Dacca example with IF2 and evaluate it with ordinary particle filters."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import pfjax
from dacca import model_inputs


def estimation_parameters(theta):
    fixed = {k: theta[k] for k in ("rho", "c", "alpha", "delta", "Y_0")}
    positive = ("gamma", "epsilon", "m", "sigma", "tau")
    initial = ("S_0", "I_0", "R1_0", "R2_0", "R3_0")
    p = {k: v for k, v in theta.items() if k not in fixed}
    for k in positive + initial:
        p[k] = jnp.log(theta[k])
    p["beta_trend"] *= 100

    def from_est(p):
        values = {**fixed, **p}
        values.update({k: jnp.exp(p[k]) for k in positive})
        values["beta_trend"] = p["beta_trend"] / 100
        fractions = jax.nn.softmax(jnp.stack([p[k] for k in initial]))
        values.update(zip(initial, fractions))
        return values

    rw_sd = {k: 0.0 if k in initial else 0.02 for k in p}
    initial_rw_sd = {k: 0.16 if k in initial else 0.02 for k in p}
    return p, from_est, rw_sd, initial_rw_sd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", help="Path to the Dacca benchmark inputs.npz")
    parser.add_argument("--particles", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--eval-particles", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=812)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as data:
        model, observations = model_inputs(data)
        start = dict(zip(data["paramnames"], jnp.asarray(data["thetas"][0], observations["deaths"].dtype)))
    p, from_est, rw_sd, initial_rw_sd = estimation_parameters(start)
    fit_key, eval_key = jax.random.split(jax.random.key(args.seed))
    fit = pfjax.iterated_filter(
        model, fit_key, observations, p, args.particles, args.iterations, rw_sd,
        initial_rw_sd=initial_rw_sd, cooling_rate=0.9, from_est=from_est,
    )
    initial_theta, end = from_est(p), from_est(fit["theta"])
    if not np.isfinite(np.asarray(list(end.values()))).all():
        raise RuntimeError("IF2 returned nonfinite parameters")

    @jax.jit
    def evaluate(theta, key):
        return pfjax.particle_filter(model, key, observations, theta, args.eval_particles)["loglik"]

    print(f"{len(observations['deaths'])} months, {args.particles} IF2 particles, "
          f"{args.iterations} passes, {args.eval_particles} evaluation particles, seed {args.seed}")
    print("Perturbed log likelihoods:", np.asarray(fit["perturbed_loglik"]))
    keys = jax.random.split(eval_key, 8)
    for label, theta in [("start", initial_theta), ("fit", end)]:
        scores = jnp.stack([evaluate(theta, k) for k in keys])
        print(f"Ordinary PF ({label}):", np.asarray(scores))
        print(f"Ordinary PF log-mean likelihood ({label}): {logsumexp(scores) - jnp.log(len(keys)):.6f}")
    for k in p:
        print(f"{k:>12} {float(initial_theta[k]):15.8g} -> {float(end[k]):15.8g}")

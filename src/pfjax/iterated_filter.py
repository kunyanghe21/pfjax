"""Iterated filtering (IF2) with the bootstrap particle filter."""

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.flatten_util import ravel_pytree

from .particle_filter import particle_filter
from .utils import logw_to_prob, tree_mean


def iterated_filter(
    model, key, y_meas, theta, n_particles, n_iter, rw_sd, *,
    initial_rw_sd=None, cooling_rate=0.9, from_est=None, cool_within_pass=False,
):
    """Estimate parameters by iterated filtering (IF2).

    Each iteration runs a bootstrap particle filter with random-walk
    perturbations of the parameters (Ionides et al., 2015).

    Args:
        model: Bootstrap model with `pf_init` and `pf_step` methods.
        key: PRNG key.
        y_meas: Measurements with leading time dimension.
        theta: Initial floating-point parameters on the estimation scale.
        n_particles: Number of particles.
        n_iter: Number of IF2 iterations.
        rw_sd: Random-walk standard deviations matching the structure of `theta`,
            broadcastable to each parameter.
        initial_rw_sd: Random-walk standard deviations at the first observation of each iteration. Defaults to `rw_sd`.
        cooling_rate: Geometric cooling factor per iteration.
        from_est: Transformation from estimation scale to model scale (default identity).
        cool_within_pass: Use `cooling_rate**(m + n/N)` at observation `n` of `N`
            in iteration `m` (zero-based). The default is `cooling_rate**m`.

    Returns:
        Dictionary with parameter means on the estimation scale and log likelihoods:

        - **theta** - Final weighted mean (NaN if any iteration's log likelihood is nonfinite).
        - **theta_history** - Weighted mean at each iteration.
        - **perturbed_loglik** - Perturbed log likelihood at each iteration.
    """
    if n_particles < 1 or n_iter < 1:
        raise ValueError("n_particles and n_iter must be positive")
    if not 0 < cooling_rate <= 1:
        raise ValueError("cooling_rate must be in (0, 1]")
    if not all(jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
               for x in jax.tree.leaves(theta)):
        raise ValueError("theta must contain floating-point parameters")
    start, unpack = ravel_pytree(theta)
    prob_dtype = jnp.result_type(start.dtype, jnp.float32)

    def flat_scale(sd):
        values = jax.tree.map(lambda x, s: jnp.broadcast_to(s, jnp.shape(x)), theta, sd)
        return ravel_pytree(values)[0].astype(start.dtype)

    step_sd = flat_scale(rw_sd)
    init_sd = step_sd if initial_rw_sd is None else flat_scale(initial_rw_sd)

    def model_theta(p):
        value = unpack(p)
        return value if from_est is None else from_est(value)

    class PerturbedModel:
        def pf_init(self, key, y_init, theta):
            swarm, cdf, cooling = theta
            if cool_within_pass:
                y_init, _ = y_init
            parent_key, noise_key, model_key = random.split(key, 3)
            u = random.uniform(parent_key, dtype=cdf.dtype)
            parent = jnp.searchsorted(cdf, u, side="right")
            noise = random.normal(noise_key, start.shape, start.dtype)
            p = swarm[parent] + cooling * init_sd * noise
            x, logw = model.pf_init(key=model_key, y_init=y_init, theta=model_theta(p))
            return (x, p), logw

        def pf_step(self, key, x_prev, y_curr, theta):
            x, p = x_prev
            _, _, cooling = theta
            if cool_within_pass:
                y_curr, factor = y_curr
                cooling = cooling * factor
            noise_key, model_key = random.split(key)
            p = p + cooling * step_sd * random.normal(noise_key, p.shape, p.dtype)
            x, logw = model.pf_step(key=model_key, x_prev=x, y_curr=y_curr, theta=model_theta(p))
            return (x, p), logw

    def one_pass(carry, inputs):
        swarm, cdf = carry
        pass_key, cooling = inputs
        out = particle_filter(perturbed, pass_key, y_meas, (swarm, cdf, cooling), n_particles)
        _, swarm = out["x_particles"]
        # Draw next pass's starting parameters from these final weighted particles.
        cdf = jnp.cumsum(logw_to_prob(out["logw"]), dtype=prob_dtype)
        mean = swarm[0] + tree_mean(swarm - swarm[0], out["logw"])
        return (swarm, cdf / cdf[-1]), (unpack(mean.astype(start.dtype)), out["loglik"])

    perturbed = PerturbedModel()
    if cool_within_pass:
        n_obs = jax.tree.leaves(y_meas)[0].shape[0]
        fractions = jnp.arange(n_obs, dtype=start.dtype) / n_obs
        y_meas = (y_meas, jnp.asarray(cooling_rate, dtype=start.dtype) ** fractions)
    swarm = jnp.broadcast_to(start, (n_particles, start.size))
    cdf = jnp.arange(1, n_particles + 1, dtype=prob_dtype) / n_particles
    cooling = jnp.asarray(cooling_rate, dtype=start.dtype) ** jnp.arange(n_iter)
    _, (history, loglik) = lax.scan(one_pass, (swarm, cdf), (random.split(key, n_iter), cooling))
    valid = jnp.all(jnp.isfinite(loglik))
    estimate = jax.tree.map(lambda x: jnp.where(valid, x[-1], jnp.nan), history)
    return {"theta": estimate, "theta_history": history, "perturbed_loglik": loglik}

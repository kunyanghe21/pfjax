import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from jax.scipy.special import logsumexp

import pfjax


class LocationModel:
    def pf_init(self, key, y_init, theta):
        return theta, -0.5 * (theta - y_init) ** 2

    def pf_step(self, key, x_prev, y_curr, theta):
        return theta, -0.5 * (x_prev + theta - y_curr) ** 2


@pytest.mark.parametrize("cool_within_pass", [False, True])
def test_if2_matches_two_weighted_passes(cool_within_pass):
    model = LocationModel()
    key = random.key(12)
    y = jnp.array([1.0, 3.0])
    n = 7
    init_sd, step_sd = jnp.array([0.5, 0.3]), jnp.array([0.0, 0.2])
    start = jnp.array([0.1, 0.2])
    fit = pfjax.iterated_filter(model, key, y, start, n, 2, step_sd,
                                initial_rw_sd=init_sd, cooling_rate=0.6, from_est=jnp.sum,
                                cool_within_pass=cool_within_pass)

    # Replay two observations without using particle_filter or the IF2 model.
    swarm = jnp.broadcast_to(start, (n, 2))
    prob = jnp.ones(n) / n
    for m, pass_key in enumerate(random.split(key, 2)):
        scale = 0.6**m
        keys = random.split(pass_key, n + 1)
        initial = []
        for k in keys[1:]:
            parent_key, noise_key, _ = random.split(k, 3)
            i = np.searchsorted(np.cumsum(prob), random.uniform(parent_key), side="right")
            initial.append(swarm[i] + scale * init_sd * random.normal(noise_key, (2,)))
        initial = jnp.stack(initial)
        x = initial.sum(axis=1)
        logw0 = -0.5 * (x - y[0]) ** 2
        step_key, resample_key = random.split(keys[0])
        parents = random.choice(resample_key, n, (n,), p=jax.nn.softmax(logw0))
        noise = jnp.stack([random.normal(random.split(k)[0], (2,))
                           for k in random.split(step_key, n + 1)[1:]])
        step_scale = 0.6**(m + 0.5) if cool_within_pass else scale
        swarm = initial[parents] + step_scale * step_sd * noise
        logw1 = -0.5 * (x[parents] + swarm.sum(axis=1) - y[1]) ** 2
        prob = jax.nn.softmax(logw1)
        expected = jnp.average(swarm, weights=prob, axis=0)
        np.testing.assert_allclose(fit["theta_history"][m], expected, atol=1e-6)
        np.testing.assert_allclose(fit["perturbed_loglik"][m],
                                   logsumexp(logw0) + logsumexp(logw1) - 2 * jnp.log(n), atol=1e-6)
    np.testing.assert_array_equal(fit["theta"], fit["theta_history"][-1])


def test_if2_zero_perturbation_matches_particle_filter():
    model = LocationModel()
    key = random.key(7)
    y = jnp.array([0.1, 2.4])
    theta = {"location": jnp.array(0.3)}
    fit = pfjax.iterated_filter(model, key, y, theta, 5, 3, {"location": 0.0},
                                from_est=lambda p: p["location"])
    pf = pfjax.particle_filter(model, key, y, theta["location"], 5)
    np.testing.assert_array_equal(fit["theta"]["location"], theta["location"])
    np.testing.assert_allclose(fit["perturbed_loglik"], pf["loglik"], atol=1e-6)


def test_if2_reports_zero_likelihood():
    fit = pfjax.iterated_filter(LocationModel(), random.key(0), jnp.array([jnp.inf]),
                                jnp.array(0.3), 4, 1, 0.1)
    assert jnp.isneginf(fit["perturbed_loglik"][0])
    assert jnp.isnan(fit["theta"])

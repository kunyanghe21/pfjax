import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pfjax import particle_filter
from pfjax.models import BMModel

from . import utils


@pytest.fixture(params=["lv", "bm", "pg"], ids=["lv", "bm", "pg"])
def model_setup(request):
    return utils.model_setup(request)


def test_particle_filter_for(model_setup):
    utils.test_particle_filter_for(**model_setup)


def test_particle_filter_deriv(model_setup):
    utils.test_particle_filter_deriv(**model_setup)


def test_resampling_alpha():
    model = BMModel(dt=0.5)
    key = jax.random.key(17)
    y_meas = jnp.array([0.1, -0.4, 1.0, 0.7, 1.6])
    theta = jnp.array([0.2, 0.7, 0.6])
    n_particles = 23

    def run(theta, alpha=None):
        return particle_filter(model, key, y_meas, theta, n_particles,
                               history=True, resampling_alpha=alpha)

    baseline = run(theta)
    ancestors = baseline["resample_out"]["ancestors"]
    weights = jax.nn.softmax(baseline["logw"], axis=1)
    grad_logw = jax.jacfwd(lambda th: run(th)["logw"])(theta)
    score = jax.jit(jax.grad(lambda th, alpha: run(th, alpha)["loglik"]))
    np.testing.assert_allclose(score(theta, 0.), score(theta, None), atol=1e-5)

    for alpha in (0., 0.97, 1.):
        out = run(theta, alpha)
        for name in ("loglik", "logw", "x_particles"):
            np.testing.assert_array_equal(out[name], baseline[name])
        np.testing.assert_array_equal(out["resample_out"]["ancestors"], ancestors)

        # Score of the weighted mean likelihood at each time point.
        predicted = jnp.zeros_like(grad_logw[0])
        expected = jnp.zeros_like(theta)
        for t in range(len(y_meas)):
            updated = predicted + grad_logw[t]
            expected += weights[t] @ updated - predicted.mean(axis=0)
            if t + 1 < len(y_meas):
                predicted = alpha * updated[ancestors[t]]
        np.testing.assert_allclose(score(theta, alpha), expected, atol=1e-5)

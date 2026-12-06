import jax
import jax.numpy as jnp
import pytest
from pfjax.models import LotVolModel, PGNETModel
from pfjax.sde import SDEModel

from . import utils


@pytest.fixture(params=["lv"], ids=["lv"])
def two_model_setup(request):
    return utils.model_setup(request)


def test_sde_state_sample_for(two_model_setup):
    utils.test_sde_state_sample_for(**two_model_setup)


def test_sde_state_lpdf_for(two_model_setup):
    utils.test_sde_state_lpdf_for(**two_model_setup)


@pytest.mark.parametrize("diff_diag", [True, False])
@pytest.mark.parametrize("t0", [0.0, 3.0])
def test_state_sample_with_time(diff_diag, t0):
    class TimedModel(SDEModel):
        def drift(self, x, theta, t):
            return jnp.full_like(x, theta * t)

        def diff(self, x, theta, t):
            sd = 1 + t
            return jnp.array([sd]) if diff_diag else jnp.array([[sd**2]])

    dt = 0.5
    model = TimedModel(dt=2 * dt, n_res=2, diff_diag=diff_diag)
    key, theta, x = jax.random.key(29), 0.4, jnp.zeros(1)
    path = jax.jit(model.state_sample)(key, x[None], theta, t0=t0)
    for step, t in enumerate((t0, t0 + dt)):
        key, subkey = jax.random.split(key)
        noise = jnp.sqrt(dt) * jax.random.normal(subkey, x.shape)
        x = x + theta * t * dt + (1 + t) * noise
        utils.assert_equal(path[step], x)


@pytest.mark.parametrize(
    "model_class, setup", [(LotVolModel, utils.lv_setup), (PGNETModel, utils.pg_setup)]
)
def test_state_sample_without_time(model_class, setup):
    data = setup()
    model = model_class(**data["model_args"])
    args = data["key"], data["x_init"], data["theta"]
    expected = model._state_sample_for(*args)
    utils.assert_equal(model.state_sample(*args), expected)
    utils.assert_equal(model.state_sample(*args, t0=None), expected)


# def test_bridge_step_for(model_setup):
#     utils.test_bridge_step_for(**model_setup)

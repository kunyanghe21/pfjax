import jax.numpy as jnp
from jax.scipy.stats import norm

from pfjax import sde


class DaccaModel(sde.SDEModel):
    """Dacca cholera model for monthly deaths.

    The state at each Euler step is `(S, I, Y, Mn, R1, R2, R3, count)`.
    `Mn` accumulates deaths during the month. `count` counts Euler steps
    with a negative proposed compartment. Each observation supplies the
    start time of the month (`start`) and its observed deaths (`deaths`).

    Args:
        covariates: Euler grid values of trend, dpopdt, pop, and seas1 to seas6
            (one row per grid point).
        start: Time of the first covariate row.
        step_dt: Time between successive Euler grid points.
        n_res: Number of Euler steps per observation.
    """

    def __init__(self, covariates, start, step_dt, n_res):
        super().__init__(step_dt * n_res, n_res, diff_diag=True)
        self.euler_sim = self._dacca_euler_sim
        self.covariates = jnp.asarray(covariates)
        self.start = start
        self.step_dt = step_dt

    def covariates_at(self, t):
        index = jnp.rint((t - self.start) / self.step_dt).astype(jnp.int32)
        return self.covariates[index]

    def drift(self, x, theta, t):
        _, s, i, y, _, r1, r2, r3 = x
        cov = self.covariates_at(t)
        trend, dpopdt, pop = cov[:3]
        season = cov[3:]
        bs = jnp.stack([theta[f"bs{k}"] for k in range(1, 7)])
        omegas = jnp.stack([theta[f"omegas{k}"] for k in range(1, 7)])
        beta = jnp.exp(theta["beta_trend"] * trend + season @ bs)
        omega = jnp.exp(season @ omegas)
        infections = (omega + beta * (i / pop) ** theta["alpha"]) * s
        disease, recovery = theta["m"] * i, theta["gamma"] * i
        c, delta, rho = theta["c"], theta["delta"], theta["rho"]
        waning = 3 * theta["epsilon"]
        return jnp.array([
            0,
            dpopdt + delta * pop - infections - delta * s + waning * r3 + rho * y,
            c * infections - disease - delta * i - recovery,
            (1 - c) * infections - delta * y - rho * y,
            disease,
            recovery - waning * r1 - delta * r1,
            waning * r1 - waning * r2 - delta * r2,
            waning * r2 - waning * r3 - delta * r3,
        ])

    def diff(self, x, theta, t):
        pop = self.covariates_at(t)[2]
        s, i = x[1], x[2]
        scale = theta["sigma"] * s * (i / pop) ** theta["alpha"]
        return jnp.zeros_like(x).at[0].set(scale)

    def _dacca_euler_sim(self, key, x, dt, theta, *, t):
        counts, invalid_steps = x[:-1], x[-1]
        # The first Euler coordinate holds the noise shared by S, I and Y.
        proposal = sde.euler_sim_diag(
            key, jnp.append(0, counts), dt, self.drift, self.diff, theta, t=t
        )
        shock, counts = proposal[0], proposal[1:]
        c = theta["c"]
        counts = counts.at[:3].add(shock * jnp.array([-1, c, 1 - c]))
        return jnp.append(jnp.maximum(counts, 0), invalid_steps + jnp.any(counts < 0))

    def state_lpdf(self, x_curr, x_prev, theta):
        raise NotImplementedError("The Dacca bootstrap model supplies a simulator only.")

    def pf_step(self, key, x_prev, y_curr, theta):
        # Reset monthly deaths (Mn). The invalid-step count is cumulative.
        x_prev = x_prev.at[-1, 3].set(0)
        path = self.state_sample(key, x_prev, theta, t0=y_curr["start"])
        return path, self.meas_lpdf(y_curr, path, theta)

    def pf_init(self, key, y_init, theta):
        names = ("S_0", "I_0", "Y_0", "R1_0", "R2_0", "R3_0")
        fractions = jnp.stack([theta[name] for name in names])
        s, i, y, r1, r2, r3 = self.covariates[0, 2] * fractions / fractions.sum()
        return self.pf_step(key, jnp.array([[s, i, y, 0, r1, r2, r3, 0]]), y_init, theta)

    def meas_lpdf(self, y_curr, x_curr, theta):
        deaths, invalid = x_curr[-1, 3], x_curr[-1, 7]
        scale = theta["tau"] * deaths
        floor = jnp.log(1e-18)
        ll = jnp.logaddexp(norm.logpdf(y_curr["deaths"], deaths, scale + 1e-18), floor)
        return jnp.where(jnp.isfinite(scale) & (invalid == 0), ll, floor)

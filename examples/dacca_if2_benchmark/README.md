# Iterated filtering for Dhaka

[The example](../dacca_if2.py) calls `pfjax.iterated_filter` with the time-dependent [Dhaka model](../dacca.py). The benchmark below uses the same 100 starting parameter vectors as the [PyPOMP IF2 experiment](https://github.com/pypomp/dmop/tree/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/code/global_search). Each start uses 5,000 particles and 1,950 IF2 passes over 600 monthly observations, with 20 Euler steps per month.

Each fitted endpoint is scored using 36 ordinary particle filters. The score is the logarithm of the mean likelihood. After ranking the endpoints, we scored the selected endpoint again with 36 fresh runs.

| Log-likelihood | PFJAX | PyPOMP |
| --- | ---: | ---: |
| Median over 100 fitted endpoints | −3756.87 | −3754.24 |
| Highest of the 100 endpoint scores | −3748.75 | −3749.00 |
| Selected endpoint, independently rescored | −3748.54 | −3748.97 |

All 100 PFJAX fits returned finite estimates. The Monte Carlo standard error for the independent score at the selected endpoint (start 44, zero-based) was 0.14. The implementations use different resampling and random-number streams. [Per-start comparison](results/comparison.csv) · [PFJAX summary](results/summary.json) · [PyPOMP reference table](https://github.com/pypomp/dmop/blob/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/imgs/precise_table.tex)

[Endpoint draws](results/endpoint_draws.npz) contains the 100 fitted vectors on the estimation scale, their parameter names, the 36 PF log-likelihoods per endpoint, and the 36 fresh PF log-likelihoods for the selected endpoint.

## Reproduce

With this branch installed, run the following from `examples/dacca_if2_benchmark` to obtain the benchmark inputs and reference estimates.

```sh
curl -fL -o inputs.npz https://raw.githubusercontent.com/pypomp/quant/526402cd49a84ffd21b4bfea385b33eefcf19f03/tests/library_comparison/dacca/inputs.npz
curl -fL -o kevin-estimates.csv https://raw.githubusercontent.com/pypomp/dmop/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/code/global_search/exports/final_estimates.csv
export PYTHONPATH=..
export JAX_ENABLE_X64=0
```

For a small check, run

```sh
python formal.py --first 0 --batch 2 --particles 32 --iterations 2 --months 6 --reps 3 --out smoke
```

For the full comparison, use the saved [starting vectors](starts.npz). Each batch writes its fits, per-pass monitors and independent PF scores under `cases/`. The collection step ranks the endpoints and runs the independent confirmation. The reported experiment used GPU JAX 0.12.0.1.

```sh
for first in $(seq 0 10 90); do
    python formal.py --first "$first" --batch 10 || exit 1
done
python collect.py --batch 10
```

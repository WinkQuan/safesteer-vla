# SafeSteer-VLA

SafeSteer-VLA is a research scaffold for studying risk-aware test-time action
selection around frozen vision-language-action policies. The current
implementation completes stage 1 from the project spec:

- configurable OpenVLA-OFT policy wrapper scaffold
- configurable LIBERO environment wrapper scaffold
- deterministic mock mode for smoke tests when LIBERO/OpenVLA-OFT are not installed
- rollout logging, per-episode pickle files, CSV summaries, and metrics JSON
- basic interface tests

The first-stage code intentionally does not train a critic or implement full
SafeSteer reranking yet. Those modules are reserved by the package structure so
they can be added without changing the baseline evaluation surface.

## Quick Start

The repository has no required third-party dependency for the mock smoke test.

```bash
python scripts/run_stage1_baseline.py \
  --config configs/experiment/stage1_openvla_oft_libero.yaml
```

This writes:

```text
outputs/stage1_openvla_oft_libero/
  config.yaml
  metrics.json
  rollout_summary.csv
  rollouts/
    episode_000001.pkl
  logs/
    run.log
```

Run the basic tests with the Python standard library:

```bash
python -m unittest discover -s tests
```

## Real Backend Notes

The default config uses `backend: mock` for both the policy and environment so
the project can run before LIBERO and OpenVLA-OFT are installed. To connect real
backends, set:

```yaml
env:
  backend: real

policy:
  backend: real
```

The real adapter methods currently raise actionable errors instead of silently
guessing an external project layout. Add the installed LIBERO/OpenVLA-OFT calls
inside `src/safesteer/envs/libero_env.py` and
`src/safesteer/policies/openvla_oft_policy.py` while preserving the base
interfaces.

## Project Layout

```text
configs/                 Experiment, environment, policy, and critic configs
scripts/                 Runnable stage entry points
src/safesteer/           Package code
tests/                   Basic interface and config tests
outputs/                 Experiment outputs
data/                    Future rollout and critic datasets
checkpoints/             Future model checkpoints
docs/                    Method and experiment notes
```


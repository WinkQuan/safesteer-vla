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

Stage-1 mock evaluation has no required third-party dependency.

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

## Stage 2 Rollout Collection

Stage 2 collects Base VLA and random-perturbation rollouts, labels transition
risk heuristically, and writes critic train/validation datasets in parquet
format. Install `pyarrow` first:

```bash
python -m pip install -r requirements.txt
python scripts/collect_rollouts.py \
  --config configs/experiment/stage2_collect_rollouts.yaml
```

This writes raw rollouts under `data/raw_rollouts/<suite>/` and processed
critic datasets under `data/processed/`.

For the real LIBERO/OpenVLA-OFT smoke path, run collection in the
`openvla-oft` environment and build parquet later in the project environment:

```bash
conda run -n openvla-oft python scripts/collect_rollouts.py \
  --config configs/experiment/stage2_collect_rollouts_libero_openvla.yaml

conda run -n safesteer-vla python scripts/build_critic_dataset.py \
  --raw-root data/raw_rollouts/libero_spatial \
  --processed-dir data/processed/libero_spatial_real_smoke \
  --train-fraction 0.8 \
  --seed 11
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

# MimicGen (Panda-Sim) evaluation

The paper's Panda-Sim result (Table 1, J-IDM row: 94.0 ± 3.4) was made with code that predates
this repository. The model card points to the MimicGen `stack_d0` two-block stacking task and to
the `mimicgen-wan-1.3b` planner; the run's start states, number of episodes, horizon, tracker and
IDM checkpoint are not part of this repository. This page describes what the released code does.
For new results, use the seeded evaluation in [EVALUATION.md](EVALUATION.md).

## Checkpoints and data

| Piece | Where | Notes |
|---|---|---|
| Planner | `mimicgen-wan-1.3b/` | Wan2.1-T2V-1.3B fine-tuned on MimicGen video, plus `flow_decoder.ckpt` and `algo_config.yaml`. The model card names it as the planner of the reported `stack_d0` evaluations. |
| Wan2.1 base | `Wan-AI/Wan2.1-T2V-1.3B` | text encoder and VAE, not re-hosted |
| IDM | `idm-mimicgen-285ouq1q/` | Jacobian IDM on VGGT-1B, the server default. The model card calls it the checkpoint of the reported evaluations. |
| IDM | `idm-mimicgen/` | `dpt_vggt_fusion`. |
| Start states | `stack_d0.hdf5` | `core/stack_d0.hdf5` of [amandlek/mimicgen_datasets](https://huggingface.co/datasets/amandlek/mimicgen_datasets) |

```bash
hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts \
    --include "mimicgen-wan-1.3b/*" "idm-mimicgen-285ouq1q/*"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir ./vera-ckpts/Wan2.1-T2V-1.3B
hf download amandlek/mimicgen_datasets --repo-type dataset --include "core/stack_d0.hdf5" \
    --local-dir ./vera-data/mimicgen
```

## Server

```bash
export VERA_WAN_CKPT_ROOT=$PWD/vera-ckpts/Wan2.1-T2V-1.3B
export VERA_MIMICGEN_CKPT_DIR=$PWD/vera-ckpts/mimicgen-wan-1.3b
export VERA_MIMICGEN_DYNAMICS_CKPT=$PWD/vera-ckpts/idm-mimicgen-285ouq1q/model.ckpt
python -m vera.server.start_vera_server --embodiment mimicgen --port 8800 --vis-port 8801 \
    --algo-config $VERA_MIMICGEN_CKPT_DIR/algo_config.yaml \
    --text "A robot arm stacks one block on top of another block"
```

Settings that change results, with their defaults:

- **Sampling steps:** 40, from `algo_config.yaml`.
- **TeaCache:** on, with `rel_l1_thresh` 0.10. `--no-teacache` turns it off.
- **Executed steps per plan:** 8 (`VERA_N_ACTION_STEPS`). The notebook and `vera.eval.mimicgen` use
  the same value and set it through `client.configure`. A value set that way stays on the server for
  every later client; `vera.eval.mimicgen` sets the server's previous value back when it finishes.
- **IDM:** the local file at `VERA_MIMICGEN_DYNAMICS_CKPT`. If that file is missing, the server
  stops with an error, unless `--dynamics-run-id` names a W&B run to load instead, which needs
  access to the W&B project that holds it.

The server metadata reports the planner, IDM, tracker, sampling steps, executed steps, TeaCache
setting, plan scale (`VERA_MOTION_PLAN_SCALE`) and the other settings of the solve it runs with,
and `vera.eval` writes them into every result row.

## Tracker

On the MimicGen server the policy runs a point tracker on the planner's predicted frames and solves
for actions from the tracks. The server builds the tracker set by `VERA_TRACKER_BACKEND`, CoTracker
by default. In the first public release the MimicGen server logged `tracker=cotracker`, but the Wan
pipeline read a configuration field that does not exist and always built AllTracker. Results
produced with that release used AllTracker, so they are not directly comparable with results of this
release; `VERA_TRACKER_BACKEND=alltracker` builds
AllTracker. Read `tracker_built` in the server metadata (or in any `vera.eval` result row) for the
tracker a run actually used. CoTracker is downloaded through `torch.hub` on first use, and AllTracker
needs a local checkout; see [GETTING_STARTED.md](GETTING_STARTED.md#trackers).

## Start states: demonstrations and warm-up

The notebook and `--demos` start from recorded demonstrations. For each demonstration key the
runner resets the simulator to the demonstration's initial state and replays its first
`context_frames - 1` recorded states into the planner's context: 20 states for the released planner,
which needs 21 context frames. The policy therefore acts from frame 20 of the demonstration, after
the demonstrator's own first 20 steps. The training data of `idm-mimicgen-285ouq1q` includes
`stack_d0`.

When no keys were given, the first-release runner took the first N keys in string order (`demo_0`,
`demo_1`, `demo_10`, `demo_100`, ...), so `run_mimicgen_eval.py --num-demos 10` evaluated `demo_0`,
`demo_1`, `demo_10` and `demo_100` to `demo_106`. Pass explicit keys to evaluate a stated set.

The default evaluation (`--starts test`) uses seeded start states instead, sampled by the
environment's own reset and stored with this release; [EVALUATION.md](EVALUATION.md) describes them
and how the planner's context is filled before the policy acts.

## Success

An episode succeeds when the environment's `stack_d0` success test passes at any step within the
horizon; success is latched. The notebook uses a 700-step horizon; the first-release
`run_mimicgen_eval.py` defaulted to 200 and the runner to 400.

## Commands

```bash
# default: seeded test starts
python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset vera-data/mimicgen/core/stack_d0.hdf5 \
    --starts test --horizon 700 --out results/mimicgen_test.jsonl

# demonstration starts, explicit keys
python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset vera-data/mimicgen/core/stack_d0.hdf5 \
    --demos demo_0,demo_1,demo_2,demo_3,demo_4,demo_5,demo_6,demo_7,demo_8,demo_9 \
    --horizon 700 --out results/mimicgen_demos.jsonl

python -m vera.eval.report results/mimicgen_test.jsonl
```

[EVALUATION.md](EVALUATION.md) lists the remaining options.

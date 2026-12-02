# PushT reproduction

This page describes the protocol behind the paper's PushT-Sim result (Table 1, J-IDM row:
92.5 ± 2.1 success rate, 95.5 ± 1.6 task progress) and how to run it with the released
checkpoints. It is kept so the paper's number can be checked. For new results, use the default
evaluation on seeded start states in [EVALUATION.md](EVALUATION.md).

## Checkpoints and data

The PushT result uses its own two-stage pipeline, not the Wan planners of the other tasks. Both
checkpoints are at [huggingface.co/sizhe-lester-li/VERA](https://huggingface.co/sizhe-lester-li/VERA):

- `pusht-dfot/`: a small video diffusion model (about 2.4M parameters, 3D U-Net backbone) trained
  from scratch with the DFoT code. It predicts a 2D flow field together with each RGB frame. Its
  recipe is in [TRAINING.md](../TRAINING.md).
- `pusht-idm/`: a Jacobian IDM with a DPT head on a DINOv2-small backbone. It was trained on
  18,685 PushT episodes from the DINO-WM dataset (`pusht-noise-packed/`), which replays expert
  trajectories with added noise. It is not known whether these episodes overlap with the 206
  demonstrations that the 16 start states below come from. See [TRAINING.md](../TRAINING.md) for
  the recipe.

```bash
hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts --include "pusht-dfot/*" "pusht-idm/*"
```

Use a `huggingface_hub` 1.x CLI for downloads ([GETTING_STARTED.md](GETTING_STARTED.md#download-checkpoints-and-data)
explains why it lives in its own environment).

Start states are read from the Diffusion Policy PushT replay buffer `pusht_cchi_v7_replay.zarr`
(206 demonstrations, 25,650 frames). The Hugging Face repository mirrors the unchanged archive:

```bash
hf download sizhe-lester-li/VERA --revision 99fdfe7110b6365d21c392f05b3698851d019d6a \
    --include "pusht-replay/*" --local-dir ./vera-data
(cd vera-data/pusht-replay && sha256sum -c SHA256SUMS.txt)
unzip -n vera-data/pusht-replay/pusht.zip -d data    # data/pusht/pusht_cchi_v7_replay.zarr
```

The same archive is also available from the Diffusion Policy project:
`wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip`.

## The 16 start states

```python
FRAME_INDICES = [2590, 2849, 6477, 9585, 10622, 11140, 11658, 12176,
                 16322, 17099, 18653, 19171, 19949, 23058, 25130, 25389]
```

These 16 start states are frames taken from the training demonstrations. 10 of the 16 starts were
included because they had scored at least 90% in an earlier evaluation run, 2 of the 16 because they
had scored below 90%, and for the other 4 of the 16 no reason was recorded. What that score measured
is not recorded here. Success here means at least 73.8% overlap with the goal within 200 steps.

| Recorded reason | Frames |
|---|---|
| scored at least 90% in an earlier evaluation run | 2590, 2849, 6477, 10622, 11140, 11658, 16322, 18653, 23058, 25130 |
| scored below 90% in an earlier evaluation run | 17099, 19171 |
| no reason recorded | 9585, 12176, 19949, 25389 |

Each value indexes the buffer's `data/state` array, and the environment is reset to that state
with `reset_to_state`. All 16 are among 100 evenly spaced frames of the buffer
(`np.linspace(0, 25649, 100, dtype=int)`). None of them starts at the success line. The paper ran
10 rollouts from each state, 160 episodes in total.

## Success rules

- **Paper rule** (`pusht_paper_v1`): the reward at step t is `clip(coverage_t / 0.82, 0, 1)`, and an
  episode succeeds if its maximum reward reaches 0.9 within 200 steps, that is, if coverage reaches
  0.738. Task progress is the mean of that maximum reward over episodes.
- **Standard rule** (`pusht_standard`): the gym-pusht success test, coverage above 0.95 within 300
  steps.

The paper rule's coverage threshold (0.738) is lower than the standard rule's (above 0.95), and its
step limit (200 steps) is shorter than the standard 300. The PushT environment that shipped with the
first release ended an episode once coverage passed 0.82, so the runs in `examples/results/` cannot
be scored with the standard rule. [EVALUATION.md](EVALUATION.md) describes how `vera.eval` scores
both rules.

## Server settings

The paper's PushT runs used these server settings, which differ from the server defaults in two
places:

| Setting | Paper runs | Server default |
|---|---|---|
| Executed steps per replan (`VERA_PUSHT_N_ACTION_STEPS`) | 3 | 2 |
| Planner sampling steps (`--sample-steps`) | 70 | 100 |
| Planned frames per replan (`VERA_PUSHT_ACTION_CHUNK_HORIZON`) | 3 | 3 |
| `VERA_PUSHT_MOTION_PLAN_SCALE`, `VERA_PUSHT_ACTION_SCALE`, `VERA_PUSHT_LAM` | 30, 8, 5 | 30, 8, 5 |
| `VERA_PUSHT_CLIP_DU`, `VERA_PUSHT_SMOOTHING` | 10000, 0 | 10000, 0 |

The server reports all of these in its metadata, and `--preset paper_v1` stops when one of them
differs. `VERA_PUSHT_TRACKER_BACKEND` has no effect on this pipeline. The DFoT planner predicts the flow
itself and the policy solves for actions from that flow; the tracker setting is applied to Wan
planners only. The first release of this page said the recipe needs the MegaFlow tracker; the
released code does not. The run behind the paper's number had the MegaFlow tracker setting and was
made with an older evaluation script that is not part of this repository.

## Commands

Start the server with the paper settings:

```bash
export VERA_PUSHT_PLANNER_CKPT=$PWD/vera-ckpts/pusht-dfot/model.ckpt
export VERA_PUSHT_DYNAMICS_CKPT=$PWD/vera-ckpts/pusht-idm/model.ckpt
export VERA_PUSHT_N_ACTION_STEPS=3
python -m vera.server.start_vera_server --embodiment pusht --port 8820 --vis-port 8821 \
    --sample-steps 70
```

Run the paper's start states and rule, then summarize:

```bash
python -m vera.eval.pusht --server 127.0.0.1:8820 --starts paper --rule pusht_paper_v1 \
    --repeats 10 --seed-base 0 --horizon 200 --out results/pusht_paper.jsonl
python -m vera.eval.report results/pusht_paper.jsonl
```

`--preset paper_v1` names this protocol; [EVALUATION.md](EVALUATION.md) lists what it sets. Use
`--starts test --rule pusht_standard` for the default evaluation on seeded start states.

## Seeds

The runs in `examples/results/` seeded only the client, with seed 42 before every rollout. The
planner samples on the server, which was not seeded, so repeats differed only through the server's
random state and two reruns of the protocol gave different results. In this release the client
sends a sampler seed with every reset (`sampler_seed`), and the server seeds Python, NumPy and
PyTorch with it. `vera.eval` uses `seed_base + 1000 * start_index + repeat` and writes the seed into
every result row. The server flag `--deterministic` also turns on deterministic cuDNN and PyTorch
kernels, which is slower.

## Results on record

| Run | Episodes | Succeeded | Where |
|---|---|---|---|
| Paper, Table 1 | 160 | 148 (92.5%) | not in this repository |
| Rerun with videos | 160 | 144 (90.0%) | `examples/results/wide_aligned_repro_shipped.jsonl` |
| Rerun without videos | 160 | 143 (89.4%) | `examples/results/wide_aligned_repro_FINAL.jsonl` |

According to the recipe they were added with (the first release of this page), the reruns used the
released checkpoints, the settings above and client seed 42, with an unseeded server; the files
themselves do not record the server settings. [examples/results/README.md](../examples/results/README.md)
describes both files, and `examples/results/viewer.html` shows every episode of the first one.
Because the 160 episodes are 10 repeats from each of 16 states, they are not independent, and a
binomial standard error over episodes understates the uncertainty.

The arXiv v1 text calls this rule "the standard PushT target-overlap criterion" and says the
evaluation uses fresh initializations; neither statement describes this protocol, and the
description on this page replaces them.

## Environment notes

- `gym-pusht` comes with the `eval` extra (`pip install -e ".[eval]"`, or at least
  `gym-pusht==0.1.5 "pymunk<7" gymnasium==0.29.1`). Without it the server fails with
  `ModuleNotFoundError: No module named 'gym_pusht'`.
- Stable zarr 3 releases need Python 3.11. On Python 3.10 the package pins the `3.0.0a5`
  pre-release, which misreads this buffer's v2 Blosc arrays; `vera/datasets/core/pusht_zarr.py`
  (`_patch_zarr_v2_codec_bug()` and `zarr.open_group()`) works around it. Call
  `_patch_zarr_v2_codec_bug()` before your own `zarr.open_group(...)` outside those code paths.

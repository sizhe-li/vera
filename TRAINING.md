# Training VERA

VERA (*Video-to-Embodied Robot Action model*, from *"Turning Video Models into Generalist Robot
Policies"*) has two stages that train separately and read data through the same dataset code:

- Video planner (`vera.models.wan`, `vera.models.dfot`; training tasks in `vera.training.tasks`): a
  diffusion video model, trained without actions, that predicts the next frames from the current
  observation and an optional text prompt. It does not depend on the robot. The released Wan2.1
  planners are fine-tuned on robot video, one per setting except the cross-embodiment `omni-wan`; the
  PushT planner is a small video diffusion model trained from scratch.
- Jacobian IDM (`vera.models.inverse_dynamics`; training task in
  `vera.training.tasks.inverse_dynamics`): turns the predicted frames into actions through the robot's
  Jacobian. It is trained per robot on that robot's video and actions (PushT: DINO-WM's expert
  trajectories replayed with added noise; MimicGen: the MimicGen datasets).

The planner never sees actions, so each IDM can be retrained without touching the planner. Both stages
train through one Hydra entry point, `python -m vera.main`.

> This release documents training for MimicGen and PushT. The WAN mixture config
> `combined_4env` also covers Allegro-Sim, Allegro-Real and DROID, whose packed
> training data is not hosted.

## Setup

```bash
pip install -e ".[idm,video,eval]"        # both stages + the simulators
export VERA_DATA_PREFIX=/path/to/data     # root holding your packed datasets
```

`vera.main` composes a run from `vera/configurations/`: a base `config.yaml` + an `experiment`, `dataset`,
`algorithm`, and `algorithm/model`, set via each `config_*.yaml`'s `defaults:` list. Override anything on
the CLI (`experiment.training.batch_size=8 wandb.mode=disabled`). Multi-GPU is automatic (all visible
GPUs, DDP by default; `experiment.strategy=fsdp` for models too big to replicate).

## Stage 1 — Jacobian IDM (per embodiment)

| Environment | `--config-name` | dataset / model |
|---|---|---|
| MimicGen (Panda, 2 views) | `config_mimicgen_vggt_jacobian` | `mimicgen_packed_v3` / `image_jacobian` + VGGT |
| PushT (2-DOF, 1 view) | `config_pusht_dpt_jacobian` | `pusht_noise_packed` / `image_jacobian` + DPT on DINOv2-small |
| PushT, alternative | `config_pusht_vggt_fusion_jacobian` | `pusht_packed` / `image_jacobian` + VGGT-fusion |

```bash
python -m vera.main --config-name=config_mimicgen_vggt_jacobian
python -m vera.main --config-name=config_pusht_dpt_jacobian
```

`config_mimicgen_vggt_jacobian` reads `mimicgen_packed_v3`, the nine MimicGen datasets (coffee, square,
stack and stack_three) packed with MegaFlow optical flow, at
`$VERA_DATA_PREFIX/datasets/jacobian/mimicgen_packed_v3_megaflow`. This pack is not hosted, and this
release has no script that builds it.

`config_pusht_dpt_jacobian` has the architecture of the released `pusht-idm` checkpoint and trains on
the 18,685 PushT episodes of `pusht-noise-packed`, which come from the DINO-WM dataset and replay expert
trajectories with added noise. The released checkpoint also used motion-track supervision, which the
hosted pack does not include, so the recipe supervises flow only.
`config_pusht_vggt_fusion_jacobian` trains a VGGT-fusion IDM on the 206 demonstrations instead; no
released checkpoint comes from it.

The IDM dataset yields views-separate `rgb [T,V,3,H,W]`, `flow`, and the per-embodiment `du` action (see
`vera/datasets/core/actions.py`). The Jacobian IDM regresses the local action-to-flow map and inverts it at
inference.

### Get the training data (PushT)

The 206-demonstration pack (`pusht-packed`, ~1.9 GB — 504×504 JPEG frames + MegaFlow optical flow,
qint8-quantized), the training set of `config_pusht_vggt_fusion_jacobian`, ships in the same HF repo;
that config expects it at `$VERA_DATA_PREFIX/datasets/jacobian/pusht_packed`:

```bash
# hf: the huggingface_hub 1.x CLI in its own environment (docs/GETTING_STARTED.md)
hf download sizhe-lester-li/VERA --include "pusht-packed/*" --local-dir ./vera-ckpts
mkdir -p $VERA_DATA_PREFIX/datasets/jacobian
ln -s "$(pwd)/vera-ckpts/pusht-packed" $VERA_DATA_PREFIX/datasets/jacobian/pusht_packed
```

> If the download prints `Fetching 0 files`, your `huggingface_hub` is too old — use a 1.x CLI.

> In `pusht-packed`, RGB frame `t` shows replay state `t+1` while `traj_state[t]` is state `t`; see the
> alignment note in [docs/DATA_GENERATION.md](docs/DATA_GENERATION.md).

Actions are read at train time from the original PushT replay buffer (the same
`pusht_cchi_v7_replay.zarr` download as in [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)), so point
`dataset.pusht_zarr_root` at its parent dir:

```bash
python -m vera.main --config-name=config_pusht_vggt_fusion_jacobian \
    dataset.pusht_zarr_root=/path/to/pusht
```

The PushT noise pack (`pusht-noise-packed/`, 18,685 DINO-WM episodes that replay expert
trajectories with added noise, ~61 GB) is the training set of `config_pusht_dpt_jacobian` and of the
released `pusht-idm`.
Same format, expected at `$VERA_DATA_PREFIX/datasets/jacobian/pusht_noise_packed`; its actions are
stored in the pack itself (state deltas from the in-NPZ `traj_state`, so no zarr is needed), set up by
`vera/configurations/dataset/pusht_noise_packed.yaml`:

```bash
hf download sizhe-lester-li/VERA --include "pusht-noise-packed/*" --local-dir ./vera-ckpts   # ~61 GB
ln -s "$(pwd)/vera-ckpts/pusht-noise-packed" $VERA_DATA_PREFIX/datasets/jacobian/pusht_noise_packed
```

To regenerate either pack from scratch (or extend it), see `scripts/data/pack_pusht.py` and
[docs/DATA_GENERATION.md](docs/DATA_GENERATION.md) for where the source data comes from, the exact
commands, the MegaFlow install and the GPU requirements of both packs.

## Stage 2 — Video planner (WAN)

```bash
export VERA_WAN_TUNED_CKPT=/path/to/video_model.ckpt   # the checkpoint to fine-tune from
# two-step check of the pipeline:
python -m vera.main --config-name=config_wan_combined_4env experiment.training.max_steps=2
# the 14B I2V model, with optimizer state sharded across GPUs by FSDP:
python -m vera.main --config-name=config_wan_combined_4env experiment.strategy=fsdp
```

The recipe fine-tunes the 14B I2V model from the checkpoint file in `VERA_WAN_TUNED_CKPT` and stops
with an error when it is unset; pass `algorithm.model.require_tuned_ckpt=false` to start from the
Wan2.1-I2V-14B-480P base weights instead.

The cross-embodiment planner (`omni-wan`) trains on the `combined_4env` mixture of Allegro-Sim,
Allegro-Real, MimicGen and DROID, balanced by episode. Allegro-Real is video of the real Allegro hand
from two cameras; set the subset's two view names (`concat_views`) to those of your data. Each subset keeps its native fps and aspect ratio
and is black-padded to a common 576-wide multiview canvas. The video dataset yields
`videos [T,3,128,576] ∈ [-1,1]` and `prompts` (encoded by UMT5 during training).

`algorithm=wan_decoder` (`vera.training.tasks.wan.wan_decoder.WanDecoder`) trains the decoder of the
Wan2.1 VAE to output optical flow from the video latents; the `flow_decoder.ckpt` of
`mimicgen-wan-1.3b` is such a decoder. It needs a video dataset that yields `optical_flow`
(`load_optical_flow: true`), and the flow data it was trained on is not hosted.

PushT uses a small DFoT planner instead of WAN:

```bash
python -m vera.main --config-name=config_pusht_dfot_planner
```

The recipe has the network, diffusion and optimizer settings published with the `pusht-dfot` checkpoint.
Its published run config names a PushT dataset and the replay buffer, read through a different loader,
and does not list the episodes that run trained on. This recipe reads `pusht_packed` through vera's
packed loader, so it is not a verified reproduction of the released checkpoint.

## Serving (inference)

Once trained (or using the released checkpoints), serve either embodiment over a websocket and drive it
from the example notebooks or `vera.eval` — see [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md):

```bash
python -m vera.server.start_vera_server --embodiment pusht    --port 8820 --vis-port 8821
python -m vera.server.start_vera_server --embodiment mimicgen --port 8800 --vis-port 8801 --algo-config <...>
```

## Datasets

The dataset code is in `vera/datasets/core/`: `Source` (episode discovery) → `ViewLoader` (packed JPEG and
qint8 flow, or raw video through decord) → fps-aware `frame_sampler` → `layout` (`separate` for the IDM,
`tiled` for the video model) → `ActionModel` (`du`, IDM only). `MixtureDataset` wraps it for the
multi-embodiment WAN set. Both stages use the same loader; only the view layout differs.

<h1 align="center">Turning Video Models into Generalist Robot Policies</h1>

<p align="center">
  Sizhe Lester Li<sup>*</sup>,
  Evan Kim<sup>*</sup>,
  Xingjian Bai<sup>*</sup>
</p>
<p align="center">
  Tong Zhao,
  Tao Pang,
  Max Simchowitz,
  Vincent Sitzmann
</p>

<p align="center"><sup>*</sup>equal contribution</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.27817">[Paper]</a> &nbsp;·&nbsp;
  <a href="https://vera.csail.mit.edu/">[Project Page]</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/sizhe-lester-li/VERA">[Models &amp; Data]</a>
</p>

https://github.com/user-attachments/assets/4d5d7325-43df-43e8-ae25-222e3b2c5417

**VERA** (**V**ideo-to-**E**mbodied **R**obot **A**ction model) is a two-stage, closed-loop
video-to-action policy:

1. **Video planner** (`vera.models.wan`, `vera.models.dfot`, `vera.planning`): a video generative model
   that predicts the future from the current observation and an optional language prompt. It never sees
   actions. The Wan2.1 planners are fine-tuned on robot video; the PushT planner is a small video
   diffusion model (about 2.4M parameters, 3D U-Net backbone) trained from scratch with the DFoT code.
2. **Jacobian IDM** (`vera.models.inverse_dynamics`, `vera.policy`): an embodiment-specific
   inverse-dynamics model that predicts the robot's Jacobian, the map from actions to image motion, and
   solves for the action that produces the motion of the predicted frames.

**Start here:** the [quick start](#quick-start) below, then
[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md), which covers the install, the downloads and every
task in detail. To see the planner alone, without a simulator or robot, run the
[DROID generation walkthrough](docs/GETTING_STARTED.md#droid-video-generation).

---

## This release

- **Allegro-Sim support.** The Allegro-Sim environment is now included (`allegro_env/`, MIT): the
  simulated Allegro hand, the cube and the three cameras, as a package of its own. Install it next to
  VERA with `pip install -e ".[allegro]" -c constraints.txt` and
  `pip install -e ./allegro_env -c constraints.txt`; `python -m vera.eval.allegro` then runs against
  it without further settings. No Allegro IDM or Allegro-only planner is hosted, and no trained model
  has been run on the environment in this release. See [docs/ALLEGRO.md](docs/ALLEGRO.md).
- **New package layout** (`vera.models`, `vera.training`, `vera.planning`, `vera.tracking`, `vera.eval`).
  Imports and pickled class paths from the previous layout keep working through `vera.compat`, except
  for the modules removed in this release ([docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md)).
- **Evaluation package** `vera.eval`: by default, seeded start states and the
  standard success rules; the paper's PushT protocol as an explicitly named preset; one log row per
  episode; per-episode sampler seeds sent to the server. See [docs/EVALUATION.md](docs/EVALUATION.md).
- **Install fixes**: pins that resolve on Python 3.10, robomimic and MimicGen from pinned git commits.
- **Corrected description** of the paper's PushT protocol, a description of the released MimicGen
  walkthrough's demonstration starts and 20-frame warm-up, and an erratum for the `pusht-packed`
  training data.
- CPU tests and CI.

[docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) lists the changes and the known differences from the
paper.

---

<a id="install"></a>
## Quick start

Tested with Python 3.10 and PyTorch 2.7 (CUDA 12.8 wheels, needed on Blackwell GPUs);
[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) lists the tested versions, the CUDA 12.4 option and
the tracker setup.

```bash
git clone https://github.com/sizhe-li/VERA.git && cd VERA
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install "cmake<4"                     # egl_probe (eval extra) does not build with CMake 4
pip install -e ".[idm,video,eval]"        # both stages + the PushT and MimicGen simulators
pip install --no-deps "robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@ae5799f0fae05c4559ee1f9645b0f77eb5251929"
```

robomimic is installed without its dependencies because its v0.5.0 release pins versions of diffusers,
transformers and huggingface_hub that conflict with the video planner's stack. Downloads need the
`huggingface_hub` 1.x CLI in its own environment ([Checkpoints and data](#checkpoints-and-data)).

<a id="run-vera"></a>
Each simulated task runs a policy server in one terminal and a client in another: a notebook for a
quick look, or `vera.eval` for success rates.

| Task | Server | Notebook | Evaluation |
|---|---|---|---|
| PushT, planar pushing | `--embodiment pusht` | `examples/pusht_dfot_stack.ipynb` | `python -m vera.eval.pusht` |
| MimicGen `stack_d0`, two-block stacking | `--embodiment mimicgen` | `examples/mimicgen_stack.ipynb` | `python -m vera.eval.mimicgen` |
| Allegro-Sim, in-hand cube rotation (environment in `allegro_env/`) | `--embodiment allegro`, with your own planner and IDM | | `python -m vera.eval.allegro` ([docs/ALLEGRO.md](docs/ALLEGRO.md)) |
| DROID, video generation from language | no server | `examples/droid_generation.ipynb` | |

For PushT, after downloading `pusht-dfot/` and `pusht-idm/`:

```bash
export VERA_PUSHT_PLANNER_CKPT=$PWD/vera-ckpts/pusht-dfot/model.ckpt
export VERA_PUSHT_DYNAMICS_CKPT=$PWD/vera-ckpts/pusht-idm/model.ckpt
python -m vera.server.start_vera_server --embodiment pusht --port 8820 --vis-port 8821
```

Then open `examples/pusht_dfot_stack.ipynb` and run all cells. The notebook rolls out one start state
three times to show the loop; that is not a success-rate estimate. The MimicGen and DROID commands and
the success-rate evaluations are in [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).
[docs/PUSHT_REPRODUCTION.md](docs/PUSHT_REPRODUCTION.md) describes the paper's PushT protocol: its 16
start states and how they were chosen, both success rules, the server settings and the two reruns
shipped in `examples/results/`. [docs/MIMICGEN_REPRODUCTION.md](docs/MIMICGEN_REPRODUCTION.md)
describes the MimicGen server settings, the tracker, the demonstration starts and their 20-frame
warm-up, and [docs/DROID_SERVING.md](docs/DROID_SERVING.md) covers serving the DROID policy on a
Franka FR3.

---

## The paper's simulation results

| Task | Paper (Table 1, J-IDM) | Checkpoints | In this repository |
|---|---|---|---|
| PushT-Sim | 92.5 ± 2.1 success (148 of 160 episodes) | `pusht-dfot`, `pusht-idm` | The protocol in [PUSHT_REPRODUCTION.md](docs/PUSHT_REPRODUCTION.md); two reruns with 144 and 143 of 160 in `examples/results/`. |
| Panda-Sim (MimicGen) | 94.0 ± 3.4 | `mimicgen-wan-1.3b` and IDM `idm-mimicgen-285ouq1q`, according to the model card | The model card points to the `stack_d0` task. The released code's protocol in [MIMICGEN_REPRODUCTION.md](docs/MIMICGEN_REPRODUCTION.md). The paper run's starts, n, horizon, tracker and IDM are not part of this repository. |
| Allegro-Sim | 70.0 ± 14.5 | no Allegro IDM or Allegro-only planner is hosted; `omni-wan` was trained with Allegro-Sim video | The environment in `allegro_env/`, and the runner and protocol in [ALLEGRO.md](docs/ALLEGRO.md). The paper run's settings are not part of this repository. |

The paper's PushT start states are not a random sample; how they were chosen is in
[PUSHT_REPRODUCTION.md](docs/PUSHT_REPRODUCTION.md#the-16-start-states). Success there means at least
73.8% overlap with the goal within 200 steps. The standard gym-pusht rule requires more than 95%
overlap, with a limit of 300 steps.

## How evaluation works

`vera.eval` evaluates from fixed seeded start states (a development set and a test set) and scores named
success rules. Each episode sends its own sampler seed to the
server, so a run can be repeated, and every episode is written as one row with its start, seed, rule
outcomes and the settings the server reports. `python -m vera.eval.report` prints `k of n (p% ± se)` with a Wilson
interval. The paper's PushT protocol is available as `--preset paper_v1`. Details:
[docs/EVALUATION.md](docs/EVALUATION.md). Every heuristic in the action path, with its default per
embodiment: [docs/ACTION_PATH.md](docs/ACTION_PATH.md).

---

## Live viewer

Pass `--vis-port` to any server and open `http://localhost:<vis-port>/` for a dashboard that streams both
stages while a rollout runs:

![VERA live viewer](docs/assets/viewer.png)

Each row is one camera view, read left to right:

| Panel | What it shows |
|---|---|
| **Current** | the robot's live observation |
| **Dream + tracks** | the video model's predicted future, with motion tracks overlaid |
| **Dream** | the decoded future frames |
| **Jacobian field** | the map that turns the dream into the next action |

The per-chunk player scrubs each dream chunk frame by frame. The notebooks inline the same composite via
`show_policy_vis()`; save it with `python -m vera.server.save_vis_video --output dream.mp4`.

---

## Checkpoints and data

Hosted at [`huggingface.co/sizhe-lester-li/VERA`](https://huggingface.co/sizhe-lester-li/VERA). VERA
hosts only the trained artifacts and training data; frozen upstream pieces are pulled from their original
homes.

| Group | Folder | Contents |
|---|---|---|
| **Planners** | `mimicgen-wan-1.3b/` | MimicGen WAN planner (DiT-only bf16, ~2.8 GB) + flow decoder + `algo_config.yaml` |
| | `pusht-dfot/` | PushT DFoT planner (~39 MB) + `run_config.yaml` |
| | `wan-droid-14b/` | DROID WAN planner (DiT-only bf16, ~31 GB) + `algo_config.yaml` |
| | `omni-wan/` | cross-embodiment WAN planner (DiT-only bf16, ~33 GB) |
| **Jacobian IDMs** | `pusht-idm/` | PushT IDM, DPT on DINOv2-small (~232 MB) |
| | `idm-mimicgen-285ouq1q/` | MimicGen IDM, VGGT-based (~11.3 GB), the serving default |
| | `idm-mimicgen/` | MimicGen IDM, DPT-VGGT fusion (~260 MB) |
| | `idm-droid/` | DROID IDM, VGGT-based (~5.1 GB) |
| **Training data** | `pusht-packed/` | 206 PushT demonstrations (~1.9 GB); see [TRAINING.md](TRAINING.md) |
| | `pusht-noise-packed/` | 18,685 PushT episodes from DINO-WM, expert trajectories replayed with added noise (~61 GB); see [TRAINING.md](TRAINING.md) |
| | `pusht-replay/` | unchanged Diffusion Policy `pusht.zip` (31 MB) with `SHA256SUMS.txt` |
| **Demo assets** | `droid-demo-clips/` | three-camera robot clips for the generation walkthrough (~100 MB) |
| **Upstream** | `Wan-AI/Wan2.1-T2V-1.3B` · `Wan-AI/Wan2.1-I2V-14B-480P` · `facebook/VGGT-1B` | WAN bases and IDM backbone, not re-hosted |

Downloads need the `huggingface_hub` 1.x CLI: older versions truncate this repository's file listing, so
`--include` patterns match nothing (`Fetching 0 files`). The runtime pins `huggingface_hub<1.0`, so keep
the CLI in its own environment:

```bash
python -m venv .hf-cli && .hf-cli/bin/pip install "huggingface_hub>=1.0,<2"

# MimicGen + PushT (~15 GB)
.hf-cli/bin/hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts \
  --include "mimicgen-wan-1.3b/*" "idm-mimicgen-285ouq1q/*" "idm-mimicgen/*" "pusht-dfot/*" "pusht-idm/*"

# DROID generation walkthrough (~31 GB)
.hf-cli/bin/hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts \
  --include "wan-droid-14b/*" "droid-demo-clips/*"
```

Then point the server or notebook at the downloaded paths (`--algo-config`, `VERA_PUSHT_*`,
`VERA_WAN_CKPT_ROOT`).

---

## Training

Both stages train through one Hydra entry point, `python -m vera.main`. See [TRAINING.md](TRAINING.md)
for the recipes (IDMs, WAN planners, the PushT DFoT planner, multi-GPU and FSDP) and
[docs/DATA_GENERATION.md](docs/DATA_GENERATION.md) for regenerating the packed PushT datasets.

---

## Code organization

| Package | Contents |
|---|---|
| `vera.models` | networks: WAN, DFoT, Jacobian and direct inverse-dynamics models; checkpoint readers in `vera.models.loading` |
| `vera.training` | training tasks, experiments, data modules and losses; entry point `python -m vera.main` |
| `vera.planning` | inference pipelines for the WAN planners |
| `vera.tracking` | point trackers: AllTracker, CoTracker, MegaFlow |
| `vera.policy` | the two-stage policy: planning, the Jacobian solve and action chunking |
| `vera.controller` | the Jacobian solver (`vera.controller.jacobian`), the real-robot controller and the simulator client |
| `vera.server` | websocket policy server, per-embodiment builders and the live viewer |
| `vera.env_runner` | simulator runners for PushT, MimicGen and Allegro-Sim |
| `vera.eval` | evaluation: start sets, success rules, episode logs and reports |
| `vera.datasets` | the dataset core shared by both stages |
| `vera.configurations` | Hydra configs |

Module paths of the previous layout (`vera.idm`, `vera.video_model`, `vera.experiments`,
`vera.policy.world_models`) resolve to the same modules through `vera.compat`, so existing imports,
notebooks and pickled class paths keep working, except for the modules removed in this release, which
[docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) lists.

`allegro_env/` is not part of the `vera` package. It holds the Allegro-Sim environment, a package
installed on its own, with its own README, tests and licence.

## Tests

```bash
pip install -e ".[idm,video,eval,dev]"
python -m pytest -q tests
```

The tests run on CPU with small synthetic fixtures and download nothing. `tests/test_allegro_boundary.py`
checks that no file under `vera/` imports a module of the Allegro-Sim environment package.
`tests/test_allegro_end_to_end.py` runs the Allegro runner against the real environment and is skipped
unless the environment package is installed and a display can be opened ([docs/ALLEGRO.md](docs/ALLEGRO.md)).

---

## Acknowledgements

This work was supported by the National Science Foundation under Grant No. 2211259, by the Intelligence
Advanced Research Projects Activity (IARPA) via Department of Interior/Interior Business Center (DOI/IBC)
under 140D0423C0075, by the Amazon Science Hub, by the MIT-Google Program for Computing Innovation, by
Advanced Micro Devices, Inc. under the AMD University Program's support of the MIT Hardware Consortium, and
by a 2025 MIT Office of Research Computing and Data Seed Grant.

## License and citation

Our code is released under the **MIT License** (see `LICENSE`). Code adapted from other projects keeps its
own licence; [NOTICE](NOTICE) lists every component and the files it covers, and `LICENSES/` holds the
licence texts. Some of that code is **not** MIT:

- the VGGT-derived DPT head and decoder are under the VGGT License;
- the WAN training and inference code comes from Large Video Planner, whose repository has no licence
  file; its licence is to be confirmed.

The Allegro-Sim environment package in `allegro_env/` is also under the MIT License; the text is in
`allegro_env/LICENSE`.

**Checkpoint licences:** the hosted weights are Apache-2.0, except `idm-droid/` and
`idm-mimicgen-285ouq1q/`, which bundle the **VGGT-1B** backbone weights
([CC-BY-NC-4.0](https://huggingface.co/facebook/VGGT-1B)) and are therefore **non-commercial**. CoTracker
and MimicGen, which some evaluations use, are non-commercial as well. Per-checkpoint details are on the
[HF model card](https://huggingface.co/sizhe-lester-li/VERA).

```bibtex
@article{li2026turningvideomodelsgeneralist,
      title={Turning Video Models into Generalist Robot Policies}, 
      author={Sizhe Lester Li and Evan Kim and Xingjian Bai and Tong Zhao and Tao Pang and Max Simchowitz and Vincent Sitzmann},
      year={2026},
      eprint={2605.27817},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2605.27817}, 
}
```

## Research template

This repo is using [Boyuan Chen](https://boyuan.space/)'s research template
[repo](https://github.com/buoyancy99/research-template). By its license, you must keep the above sentence
and this setence in `README.md` and the `LICENSE` file to credit the author.

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template
[repo](https://github.com/buoyancy99/research-template). By its license, you must keep the above sentence
in `README.md` and the `LICENSE` file to credit the author.

# Getting started

This guide installs VERA, downloads what each task needs, and runs the PushT, MimicGen and DROID
examples and evaluations. Allegro-Sim has its own guide, [ALLEGRO.md](ALLEGRO.md).

## Requirements

- Linux with an NVIDIA GPU and a driver that supports the CUDA build of PyTorch you install (CUDA 12.8
  wheels on Blackwell GPUs).
- GPU memory: the PushT planner and IDM are small and load in seconds; the MimicGen 1.3B planner runs on
  one GPU; the DROID 14B planner needs about 60 GB of free GPU memory in bf16.
- Disk: about 15 GB of VERA checkpoints for MimicGen and PushT and about 31 GB more for DROID
  generation, plus the Wan2.1 base models they need (the 14B base is about 16 GB), and 61 GB for the
  PushT noise pack (`pusht-noise-packed`) if you train the PushT IDM.
- A C compiler and CMake older than 4 for `egl_probe`, which MimicGen rendering needs.

## Environments

One Python environment runs the policy server, the notebooks and the PushT and MimicGen evaluations.
The Hugging Face download CLI lives in a second, small environment, because downloads need
`huggingface_hub` 1.x while the runtime needs `huggingface_hub<1.0` (diffusers 0.35 and
transformers 4.x).

The tested set is Python 3.10.19 with torch 2.7.1 (CUDA 12.8), torchvision 0.22.1, diffusers 0.35.2,
transformers 4.57.6, huggingface-hub 0.36.2, zarr 3.0.0a5, numpy 1.26.4, mujoco 3.5.0, robosuite 1.4.1,
robomimic at `ae5799f` (v0.5.0) and MimicGen at `c0fbff2`. On Python 3.11 the pins also resolve, with a
stable zarr 3 release; that combination has not been tested.
`constraints.txt` holds these versions; the install below passes it to pip.

## Install VERA

```bash
git clone https://github.com/sizhe-li/VERA.git && cd VERA
python3.10 -m venv .venv && source .venv/bin/activate

# PyTorch: CUDA 12.8 wheels (Blackwell GPUs and newer drivers) ...
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# ... or CUDA 12.4 wheels
# pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install "cmake<4"
pip install -e ".[idm,video,eval,dev]" -c constraints.txt
pip install --no-deps "robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@ae5799f0fae05c4559ee1f9645b0f77eb5251929"
pip install jupyterlab                    # for the notebooks

python -c "import vera, vera.policy, vera.planning, vera.server, vera.eval; print(vera.__file__)"
```

robomimic is installed without its dependencies because its v0.5.0 release pins `diffusers==0.11.1`,
`transformers==4.41.2` and `huggingface_hub==0.23.4`. The `eval` extra lists the packages robomimic
needs at import time. With [uv](https://docs.astral.sh/uv/), the same result comes from
`uv pip install --override` with a file that pins those three packages to the versions above.

flash-attn is optional. Without it the WAN attention falls back to PyTorch SDPA, which is about three
times slower for the 14B planner. flash-attn wheels must match the installed torch build.

## Download checkpoints and data

Create the download environment once:

```bash
python3 -m venv .hf-cli && .hf-cli/bin/pip install "huggingface_hub>=1.0,<2"
alias hf="$PWD/.hf-cli/bin/hf"
```

Older `huggingface_hub` releases truncate the file listing of the VERA repository, so `--include`
patterns match nothing and the download prints `Fetching 0 files`.

```bash
# PushT
hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts --include "pusht-dfot/*" "pusht-idm/*"
hf download sizhe-lester-li/VERA --revision 99fdfe7110b6365d21c392f05b3698851d019d6a \
    --include "pusht-replay/*" --local-dir ./vera-data
(cd vera-data/pusht-replay && sha256sum -c SHA256SUMS.txt)
unzip -n vera-data/pusht-replay/pusht.zip -d data      # data/pusht/pusht_cchi_v7_replay.zarr

# MimicGen
hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts \
    --include "mimicgen-wan-1.3b/*" "idm-mimicgen-285ouq1q/*"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir ./vera-ckpts/Wan2.1-T2V-1.3B
hf download amandlek/mimicgen_datasets --repo-type dataset --include "core/stack_d0.hdf5" \
    --local-dir ./vera-data/mimicgen

# DROID video generation
hf download sizhe-lester-li/VERA --local-dir ./vera-ckpts --include "wan-droid-14b/*" "droid-demo-clips/*"
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./vera-ckpts/Wan2.1-I2V-14B-480P
```

`pusht-replay/` is an unchanged copy of the Diffusion Policy `pusht.zip`. The pinned revision and
`SHA256SUMS.txt` make the PushT start states reproducible. Keep the `run_config.yaml` and `config.yaml`
files next to each PushT `model.ckpt`; the server needs them.

## Trackers

The WAN planners (MimicGen, DROID, Allegro-Sim) predict frames, and the policy runs a point tracker on
them to get the motion it solves for actions. The PushT DFoT planner predicts flow itself and uses no
tracker; its tracker setting has no effect. The server reports the tracker it built in its metadata
(`tracker_built`), and `vera.eval` writes it into every result row.

| Tracker | Setup | Licence |
|---|---|---|
| AllTracker | local checkout, weights downloaded on first use | MIT |
| CoTracker | `torch.hub` downloads the code and the CoTracker3 weights on first use | CC BY-NC 4.0, non-commercial |
| MegaFlow | `pip install git+https://github.com/cvg/megaflow.git` | Apache-2.0 |

AllTracker is not pip-installable. VERA imports it as the package `alltracker` from the directory in
`VERA_ALLTRACKER_ROOT`, and AllTracker's own modules import each other from the checkout's root, so both
directories must be on the path:

```bash
mkdir -p third_party
git clone https://github.com/aharley/alltracker.git third_party/alltracker
git -C third_party/alltracker checkout e7553135e7b361590dbccd10e2b274b024f41cd6   # tested commit
export VERA_ALLTRACKER_ROOT="$PWD/third_party"
export PYTHONPATH="$PWD/third_party/alltracker${PYTHONPATH:+:$PYTHONPATH}"
```

Instead of the variable, a settings file at `~/.config/vera/paths.json` (or `$VERA_PATHS_CONFIG`) can hold
`{"dependencies": {"alltracker": "/absolute/path/to/third_party"}}`.

## PushT

```bash
export VERA_PUSHT_PLANNER_CKPT=$PWD/vera-ckpts/pusht-dfot/model.ckpt
export VERA_PUSHT_DYNAMICS_CKPT=$PWD/vera-ckpts/pusht-idm/model.ckpt
python -m vera.server.start_vera_server --embodiment pusht --port 8820 --vis-port 8821
```

In a second terminal, open `examples/pusht_dfot_stack.ipynb`, set `ZARR_PATH` to the absolute path of
`data/pusht/pusht_cchi_v7_replay.zarr`, and run all cells. The notebook rolls out one start state, frame
3664 of the training demonstrations, three times. That shows the loop; it is not a success-rate
estimate.

Evaluate on the seeded test starts with the standard rule:

```bash
python -m vera.eval.pusht --server 127.0.0.1:8820 --starts test --rule pusht_standard \
    --repeats 1 --seed-base 0 --horizon 300 --out results/pusht_test.jsonl
python -m vera.eval.report results/pusht_test.jsonl
```

The server defaults predict three future frames per replan and execute two actions.
`VERA_PUSHT_ACTION_CHUNK_HORIZON`, `VERA_PUSHT_N_ACTION_STEPS` and `VERA_PUSHT_PLANNER_STEPS` (or
`--sample-steps`) change them. The paper's PushT protocol uses other settings and its own start states;
[PUSHT_REPRODUCTION.md](PUSHT_REPRODUCTION.md) describes it.

## MimicGen stack_d0

```bash
export VERA_WAN_CKPT_ROOT=$PWD/vera-ckpts/Wan2.1-T2V-1.3B
export VERA_MIMICGEN_CKPT_DIR=$PWD/vera-ckpts/mimicgen-wan-1.3b
export VERA_MIMICGEN_DYNAMICS_CKPT=$PWD/vera-ckpts/idm-mimicgen-285ouq1q/model.ckpt
python -m vera.server.start_vera_server --embodiment mimicgen --port 8800 --vis-port 8801 \
    --algo-config $VERA_MIMICGEN_CKPT_DIR/algo_config.yaml \
    --text "A robot arm stacks one block on top of another block"
```

Keep the AllTracker variables from [Trackers](#trackers) set in the server's shell if the server builds
AllTracker. Open `examples/mimicgen_stack.ipynb` and set `DATASET` to
`vera-data/mimicgen/core/stack_d0.hdf5`. The notebook rolls out one demonstration start; for success
rates:

```bash
python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset vera-data/mimicgen/core/stack_d0.hdf5 \
    --starts test --horizon 700 --out results/mimicgen_test.jsonl
```

Settings that change MimicGen results (sampling steps, TeaCache, executed steps per plan, the IDM, the
tracker and the demonstration warm-up) are listed in [MIMICGEN_REPRODUCTION.md](MIMICGEN_REPRODUCTION.md).
A value set with `client.configure(...)` stays on the server for every later client.

## Allegro-Sim

The Allegro-Sim environment is the package in `allegro_env/`. It is installed on its own, next to
VERA:

```bash
pip install -e ".[allegro,dev]" -c constraints.txt
pip install -e ./allegro_env -c constraints.txt
```

`.[allegro]` brings VERA's core dependencies, including torch, and `dev` brings pytest. The two
commands are enough for the Allegro evaluation client; the Allegro policy server needs the install
of [Install VERA](#install-vera) above.

[ALLEGRO.md](ALLEGRO.md) covers the display the cameras need, the task and its success rule, how to
start the server and the evaluation, rendering, and what the repository does not provide for
Allegro-Sim (no Allegro IDM is hosted).

## DROID video generation

```bash
export VERA_DROID_CKPT_DIR=$PWD/vera-ckpts/wan-droid-14b
export VERA_WAN14B_CKPT_ROOT=$PWD/vera-ckpts/Wan2.1-I2V-14B-480P
```

Open `examples/droid_generation.ipynb`. It reads the clips from `examples/droid_demo_videos/` if that
folder exists, otherwise from `vera-ckpts/droid-demo-clips/`. Its saved outputs use seed 11; change
`SEED` to see other samples. Replace the clips with three synchronized views of your own scene to see how the planner
handles it. To serve the DROID policy on a robot, follow [DROID_SERVING.md](DROID_SERVING.md).

## Live viewer

Pass `--vis-port` to the server and open `http://localhost:<vis-port>/`. The notebooks show the same
composite with `show_policy_vis()`; `python -m vera.server.save_vis_video --output dream.mp4` saves it.

## Reporting results

`vera.eval` writes one JSON line per episode with the start state, the sampler seed, the outcome under
each rule and the server's settings (planner, IDM, tracker, sampling steps, executed steps, TeaCache).
With a result, give:

- the commit, the checkpoints and the server command;
- the start set (`test`, `development` or `paper`), the rule, the horizon and the number of episodes;
- `k of n` with an interval: `python -m vera.eval.report FILE.jsonl` prints the binomial standard error
  and a Wilson interval.

When a start state is repeated, the episodes from it are not independent, so the interval over
episodes is too narrow.

## Troubleshooting

- **`Fetching 0 files`**: the `huggingface_hub` CLI is older than 1.0; use the download environment.
- **`TypeError: 'Blosc' object is not iterable`** on Python 3.10: zarr 3.0.0a5 misreads v2 Blosc arrays.
  `vera.datasets.core.pusht_zarr._patch_zarr_v2_codec_bug()` fixes it; the notebook and VERA's loaders
  call it. Python 3.11 with a stable zarr 3 does not need it.
- **`egl_probe` fails to build**: install `cmake<4` and a C compiler first.
- **MuJoCo rendering on a headless GPU**: set `MUJOCO_GL=egl` (the MimicGen notebook does) and make sure
  `libEGL.so.1` is installed.
- **Saving videos fails**: `mediapy` needs an `ffmpeg` binary on `PATH`; the one bundled with
  `imageio-ffmpeg` works (`python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`).
- **`No module named 'alltracker'`** or **`No module named 'utils'`**: set both AllTracker paths
  ([Trackers](#trackers)).
- **The WAN planner is slow**: check that `flash_attn` imports.
- **A client talks to the wrong server**: each server binds its own `--port` and `--vis-port`; use a
  dedicated pair per server.

## Next steps

- [TRAINING.md](../TRAINING.md): training the IDMs and planners.
- [DATA_GENERATION.md](DATA_GENERATION.md): regenerating the packed PushT datasets.
- [EVALUATION.md](EVALUATION.md): start sets, rules, seeds and reports.
- [ACTION_PATH.md](ACTION_PATH.md): every heuristic between the planner's output and the robot command.
- [RELEASE_NOTES.md](RELEASE_NOTES.md): what changed in this release.

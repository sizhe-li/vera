# Allegro Hand (Simulated)

Allegro-Sim is in-hand cube rotation: a 16-joint Allegro hand, palm up, turns a 6 cm cube a
quarter turn about the vertical axis, clockwise or counterclockwise. This page shows how to
install the environment, what the task is, and how to evaluate a policy on it.

The environment is the package in [`allegro_env/`](../allegro_env/README.md): a Drake simulation
behind a Gymnasium interface. It is installed on its own, and `vera` loads it by name when a
runner is built. The package is released under the MIT License
([`allegro_env/LICENSE`](../allegro_env/LICENSE)).

## Install

```bash
pip install -e ".[allegro,dev]" -c constraints.txt   # VERA, gymnasium 0.29.1 and pytest
pip install -e ./allegro_env -c constraints.txt      # the environment: Drake 1.34.0, Python 3.10 to 3.12, Linux x86_64
```

`.[allegro]` brings VERA's core dependencies, including torch, and `dev` brings pytest for the
check below. `constraints.txt` applies to both commands: it keeps torch and NumPy at the versions
of the tested environment ([GETTING_STARTED.md](GETTING_STARTED.md)).

These two commands are enough for the evaluation client. The policy server loads a planner and
an IDM and needs the full install of [GETTING_STARTED.md](GETTING_STARTED.md); it does not use
the environment package.

The environment's cameras need an X display, and the runner refuses to start when `DISPLAY` is
unset. On a machine without a display, run under Xvfb:

```bash
xvfb-run -a -s "-screen 0 1280x1024x24 +extension GLX +render -noreset" python ...
```

To check the install, run the end-to-end test. It plays a two-step episode per turn direction
with a policy that returns zero joint deltas, so it needs no checkpoint and no GPU:

```bash
xvfb-run -a -s "-screen 0 1280x1024x24 +extension GLX +render -noreset" \
    python -m pytest -q tests/test_allegro_end_to_end.py
```

Without the environment package or without a display the test is skipped.

## The task

**Views.** The scene has three cameras, each 480x480: `camera_0` looks straight down from
z = 0.35 m, and `camera_1` and `camera_2` look down at the hand from two opposite corners at
z = 0.30 m. The runner sets the poses at every reset from the environment's
`get_default_q_cameras()`, which returns the poses of the Allegro-Sim training videos;
`q_cameras` of `AllegroRunnerCfg` sets others. The policy gets each view resized to 128x128
(bicubic) and placed side by side in the order `camera_0`, `camera_1`, `camera_2` (128x384),
which is the layout of the training videos, together with the 16 measured hand joints.

**Turn directions.** There is one env config per direction, `eval_clockwise.yaml` and
`eval_counterclockwise.yaml` in `allegro_env/neural_jacobian_release/allegro/config/`. The goal
is a quarter turn of the cube about the world's vertical axis, clockwise or counterclockwise as
`camera_0` sees it. Run the two directions separately, each with the prompt of its direction.

**Seeds.** An env seed fixes the start and the goal. The start is a face-aligned cube
orientation with up to 0.1 rad of extra yaw, a cube centre within 1 cm of x = 0.065 m, y = 0 in
both axes, and hand joints between 0 and 0.1 rad. The goal is the start's face-aligned
orientation turned by 90 degrees, with up to 0.1 rad of extra yaw, at x = 0.065 m, y = 0. For a
given seed the start is the same in both directions. The comments in the config files give
every bound.

**Success.** After each env step the environment computes 0.5 x the rotation angle to the goal
(rad) + 0.5 x the distance between cube centre and goal (m). The episode succeeds when this is
below the config's `goal_threshold`, 0.06, which is 6.9 degrees for a pure rotation. An
episode's success is the environment's `has_reached_goal` flag when the episode first ends.

**Episode ends.** Each result says how the episode ended:

| `end_reason` | Meaning |
|---|---|
| `goal` | The success rule held. |
| `out_of_bounds` | The cube left the box x -0.1 to 0.3 m, y -0.2 to 0.2 m, z -0.1 to 0.3 m. |
| `timeout` | The horizon passed. |
| `sim_error` | The simulator failed. |

**Env step.** One env step plays 10 hand joint targets, 0.1 s apart, which is 1 s of
simulation. The policy sees the last frame of the step.

## Evaluate a policy

Start a policy server on a GPU. The server has no default planner or inverse dynamics model
(IDM): pass `--algo-config` and `--dynamics-run-id`, or set `VERA_ALLEGRO_DYNAMICS_CKPT` to a
local IDM `model.ckpt` with its `config.yaml` next to it. Its control views are `camera_0`,
`camera_1` and `camera_2`; `VERA_ALLEGRO_CONTROL_VIEWS` sets others, comma-separated.

```bash
python -m vera.server.start_vera_server --embodiment allegro --port 8767 \
    --algo-config /path/to/planner/algo_config.yaml --dynamics-run-id <IDM run id>
```

Then run the client, on CPU and under Xvfb where there is no display, once per direction. The
prompt must match the checkpoint's training captions for that direction; it is required because
a server keeps the last prompt it was sent.

```bash
python -m vera.eval.allegro --server localhost:8767 --direction clockwise \
    --prompt "<prompt for this direction>" --seeds 0:50 --horizon H --out allegro_clockwise.jsonl
python -m vera.eval.report allegro_clockwise.jsonl
```

`--seeds 0:50` runs the env seeds 0 to 49. Each row records the env config's file name and the
start of its sha256. [EVALUATION.md](EVALUATION.md) describes the evaluation package and its
report.

In Python, `policy` is any `vera.policy.base_policy.BasePolicy`:

```python
from vera.env_runner.allegro_runner import AllegroRunner, AllegroRunnerCfg

runner = AllegroRunner(AllegroRunnerCfg(env_name="allegro"))
result = runner.run_episode(policy, seed=0, horizon=20, direction="clockwise")
```

| Key | Meaning |
|---|---|
| `seed` | The env seed. |
| `success` | `has_reached_goal` when the episode ended. |
| `first_success_step` | Env steps taken when the goal was reached; null otherwise. |
| `end_reason` | `goal`, `out_of_bounds`, `timeout` or `sim_error`. |
| `steps` | Env steps taken. |
| `seconds` | Wall time, including the reset. |
| `start` | The sampled hand joints `q_a` (rad) and cube pose `q_u` (quaternion w, x, y, z, then centre x, y, z in m). |
| `goal` | The cube's goal pose `q_u`. |
| `goal_threshold` | The success threshold used. |
| `rgb_renderer` | The renderer of the policy's RGB. |

`run()` plays `num_envs` episodes at once in a gymnasium vector env from per-env `seeds` and
returns the same fields as lists (`env_successes`, `end_reasons`, `first_success_steps`,
`episode_steps`), together with videos and timing.

## Run parameters

Horizon and action timing are parameters of a run.

| Parameter | Setting | Default |
|---|---|---|
| Horizon, in env steps | `horizon` of `run_episode`, `--horizon` of `vera.eval.allegro`, `max_episode_steps` for `run()` | 20 for `run()`; none for the other two |
| Joint targets per env step | `env_n_action_steps` | the config's 10 |
| Scale of the policy's joint delta | `action_scale` | 1.0 |
| Joint reference update | `q_a_ref_obs_alpha`, `q_a_ref_target_alpha`, `q_a_ref_update_every` | 0.2, 1.0, 1 |
| Env steps per policy call | `n_repeat` | 1 |
| Success threshold | `env_goal_threshold` | the config's 0.06 |

At each env step the policy returns one 16-D joint delta. The runner keeps a joint reference,
which starts at the measured joints and moves a fraction `q_a_ref_obs_alpha` toward the
measured joints before each policy call. The target is the reference plus `action_scale` times
the delta. It is held for all joint targets of the env step and becomes the new reference. The
runner clips targets to the env's action space, which this environment leaves unbounded: the
joint limits in the env config bound the start joints only.

## Rendering

By default the policy sees the scene's own cameras, which Drake's OpenGL renderer draws
(`RenderEngineGl`). The RGB of the Allegro-Sim training videos was rendered in Blender instead,
and the two look different in lighting and shading. A planner or IDM trained on those videos
therefore sees images unlike its training data unless the views are re-rendered in Blender.

- With the URL of a [drake-blender](https://github.com/RobotLocomotion/drake-blender) server in
  `blender_base_url` or `blender_base_urls` of `AllegroRunnerCfg`, the runner re-renders the
  policy's views in Blender from each observation's plant state. It uses the environment
  package's Blender variant of the scenario and its `ScenarioRenderer`; `blender_scenario_path`
  and `blender_renderer` name others. `vera.eval.allegro` has no option for this.
- The repository holds no Blender scene and no Blender render settings. A drake-blender server
  with other settings than the training videos' renders differently. The tests do not start a
  Blender server.
- The Blender views are rendered at the scenario's camera size and then resized to 128x128.
  With `scale_blender_scenario_to_render_size` (default False) the runner renders from a copy
  of the scenario with the cameras scaled to 128x128.
- Every result records the renderer used, `rgb_renderer`: `blender` or `RenderEngineGl`.

## Other environment modules and configs

The runner takes `make_env`, `get_default_q_cameras`, `register_resolvers` and `load_hydra_cfg`
from the environment package's modules, and one env config file per turn direction from the
package. These settings name others:

| Setting | `AllegroRunnerCfg` field | Environment variable | `vera.eval.allegro` |
|---|---|---|---|
| The modules that provide the four functions | `env_modules` | `VERA_ALLEGRO_ENV_MODULES`, comma-separated | the environment variable |
| The env config of a turn direction | `env_configs`, `{direction: path}` | `VERA_ALLEGRO_ENV_CONFIGS`, `clockwise=PATH,counterclockwise=PATH` | `--env-config PATH`, the config of `--direction` |
| A scenario file that replaces the config's | `drake_scenario_path` | | |

A direction without a given config uses the package's. With other modules the package's files
are not used: give the env configs, and for Blender the scenario and the renderer.

## What is missing

- No Allegro IDM and no Allegro-only video planner is hosted.
- The settings of the run behind the paper's Allegro-Sim result are not in the repository.
- The Allegro-Sim training data is not released.

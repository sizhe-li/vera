# Allegro-Sim environment

The simulated Allegro hand and cube that VERA's Allegro-Sim evaluation runs against: a 16-joint
hand, palm up, turns a 6 cm cube a quarter turn about the vertical axis, clockwise or
counterclockwise. It is a Drake simulation behind a Gymnasium interface, with three RGB-D
cameras. It contains no contact planner, no quasistatic simulator code and no data-generation
code.

This directory is its own Python package. It is installed separately from `vera`, and `vera`
does not import it at import time. [docs/ALLEGRO.md](../docs/ALLEGRO.md) describes VERA's
evaluation.

## Licence

The code and the model files in this directory are released under the MIT License. The text is
in [LICENSE](LICENSE). Some files come from other projects and keep their own terms; see
"Third-party content" below.

## Install

Python 3.10 to 3.12 on Linux x86_64. The package pins Drake 1.34.0 and Gymnasium 0.29.1.

```bash
pip install -e ./allegro_env            # from the repository root; or: pip install ./allegro_env
pip install -e "./allegro_env[test]"    # with pytest
```

The installed distribution is named `neural-jacobian-release-allegro`. It provides four
top-level modules: `neural_jacobian_release`, `crm`, `scenarios` and `quasistatic_simulator`.

## Display requirement

The cameras render with Drake's RenderEngineGl, which needs an X display. Without one,
RenderEngineGl aborts the process. On a machine without a display, run under Xvfb with Mesa
GLX (`xvfb-run`; the Debian and Ubuntu packages are `xvfb` and `libgl1-mesa-dri`):

```bash
xvfb-run -a -s "-screen 0 1280x1024x24 +extension GLX +render -noreset" python your_script.py
```

An env built with `use_cameras=False` renders nothing and needs no display.

## Use

```python
import numpy as np

from neural_jacobian_release.allegro.env import get_default_q_cameras, make_env
from neural_jacobian_release.common.config import load_hydra_cfg, register_resolvers
from neural_jacobian_release.common.paths import NEURAL_JACOBIAN_DIR

register_resolvers()
cfg = load_hydra_cfg(path=NEURAL_JACOBIAN_DIR / "allegro" / "config" / "eval_clockwise.yaml")
env = make_env(cfg)

obs, info = env.reset(seed=0, q_cameras=get_default_q_cameras())
last = obs[-1]                       # a reset or a step returns the last n_obs_steps observations
image = last["color_image_camera_0"]  # 480x480 RGBA; also camera_1 and camera_2
q = last["q"]                        # 16 hand joints, then the cube pose (quaternion wxyz, xyz)
goal = last["q_u_goal"]              # the cube's goal pose

# One step plays n_action_steps hand joint targets. Here the hand holds its pose.
hold = np.tile(q[env.env.codec.q_a_indices], (int(cfg.env.n_action_steps), 1))
obs, reward, terminated, truncated, info = env.step(hold)
```

The config's comments give the start and goal draws, the bounds, the step timing and the
success rule. The configs are resolved with OmegaConf resolvers that include Python's `eval`.
Load only configs you trust.

## Tests

```bash
xvfb-run -a -s "-screen 0 1280x1024x24 +extension GLX +render -noreset" \
    python -m pytest -q -p no:cacheprovider --pyargs neural_jacobian_release.tests
```

This runs the 28 tests of the installed package. It needs pytest (the `test` extra) and works
from any directory, after an editable or a regular install. Without a display the 5 tests that
render are skipped.

## Contents

| Path | What it is |
|---|---|
| `neural_jacobian_release/common/` | The Drake Gymnasium env (`CommonEnv`), the config loader, the q codec, the collision checker, optical flow and visualization helpers, and `scenario_renderer.py`, which renders a recorded plant state `qv` with the cameras of another scenario, for example the Blender one. |
| `neural_jacobian_release/allegro/env/` | The Allegro env: construction from a config (`make_env`), the default camera poses (`get_default_q_cameras`), the reset sampling and the success check (`ops.py`), and the table of cube orientations that starts and goals are drawn from (`cube_discrete_planner.py`). |
| `neural_jacobian_release/allegro/config/eval_clockwise.yaml`, `eval_counterclockwise.yaml` | One env config per turn direction, with goal threshold 0.06. `relative_minus_ninety_yaw_from_start` is clockwise and `relative_plus_ninety_yaw_from_start` counterclockwise, as seen by the top camera. |
| `neural_jacobian_release/scenarios/allegro_hand_and_box_3cam.scenario.yaml` | The scene: hand, cube, ground and the cameras `camera_0`, `camera_1`, `camera_2` on floating bodies. Each is 480x480 with focal length 388.56 px and principal point (242.61, 242.01), rendered by RenderEngineGl. |
| `neural_jacobian_release/scenarios/allegro_hand_and_box_3cam_blender.scenario.yaml` | The same scene and cameras, rendered by a drake-blender server through RenderEngineGltfClient. No Blender scene or render settings are included. |
| `neural_jacobian_release/tests/` | Tests of the q codec, the collision checker, the configs and scenarios, seeded resets, the goal direction, the success threshold, re-rendering, and an env reset and step. |
| `crm/hardware_station/`, `crm/paths.py` | The station that builds the plant, the drivers and the cameras from a scenario file. Simulation only. |
| `scenarios/util/scenario_utils.py` | `get_default_package_xmls`, the path of the one model package. |
| `quasistatic_simulator/models/` | The 17 model files the scene loads: hand, cube, ground, camera body, meshes and textures. |

## Changes from the original files

- The station in `crm/hardware_station/` is simulation only: `MakeHardwareStation(hardware=True)`
  raises. `make_sim` and `ObservationPublisher` in `neural_jacobian_release/common/common_env.py`
  keep their `hardware` argument, and only `hardware=False`, the default, works.
- A scenario that sets `initial_position` raises on Drake 1.34.0, which lacks
  `ApplyNamedPositionsAsDefaults`. The two scenarios here do not set it.
- `get_default_q_cameras` puts `camera_0` at z = 0.35 m, its height in the Allegro-Sim training
  videos.
- `neural_jacobian_release/common/scenario_renderer.py`, the two scenario files, the two configs
  and `neural_jacobian_release/tests/test_allegro_eval.py` were added. Each config holds the env
  section only, with the turn direction fixed.

## Third-party content

The repository's [NOTICE](../NOTICE) lists these parts, and [LICENSES/](../LICENSES) holds their
licence texts.

- `quasistatic_simulator/models/package.xml` and `box_0.06m.sdf` come from Tao Pang's
  [quasistatic_simulator](https://github.com/pangtao22/quasistatic_simulator) (MIT License,
  Copyright (c) 2021 pangtao22). The cube's mass, inertia, mesh and contact properties were
  changed.
- `quasistatic_simulator/models/allegro_hand_description_right_curated_lowres_bigfinger.sdf`
  is an edit of the Allegro hand model of
  [Drake](https://github.com/RobotLocomotion/drake) (BSD 3-Clause License), which is converted
  from `allegro-hand-ros`. Its header keeps that attribution. Only primitive collision and
  visual shapes are active; the mesh references are commented out.
- `quasistatic_simulator/models/meshes/red_brick_diff_4k.png`, the ground texture, is the
  8-bit 4k diffuse map of "Red Brick" from Poly Haven (https://polyhaven.com/a/red_brick), by
  Rob Tuytel, under CC0.
- `crm/hardware_station/station.py` and `pd_controlled_driver.py` follow code of Russ Tedrake's
  [manipulation](https://github.com/RussTedrake/manipulation) (BSD 3-Clause License):
  `load_scenario` and `MakeHardwareStation` follow its `station.py`, and the port wiring of
  `apply_pd_controlled_driver_config_sim` follows its `scenarios.py`. `AddTriad`,
  `AddMultibodyTriad` and `AddMeshcatTriad` in `neural_jacobian_release/common/visualization.py`
  are taken from its `scenarios.py` and `meshcat_utils.py`.
- The `Scenario` class in `crm/hardware_station/station.py` follows Drake's
  `examples/hardware_sim/hardware_sim.py`, which Drake releases under the MIT-0 License.

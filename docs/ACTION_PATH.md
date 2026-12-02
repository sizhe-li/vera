# Action path

This page lists every step between the planner's output and the command a robot or
simulator receives, with its default for each embodiment and the file that implements it.
The served path is

```
context frames -> planner (WAN or DFoT) -> planned motion (tracks or flow)
  -> Jacobian solve -> per-embodiment post-processing -> adapter options -> client
```

The paper describes the action solve as λ-regularized least squares on the planned
motion. Apart from the planner's sampling steps and context length, the steps below are not
described in the paper, among them flow compensation, the adaptive translation gain, the
static-context annealer and the robot client's clamps, chunk budget, z-score gate, rotation
lock, phase-dependent plan scale and settle frames. This repository does not record which of
them were active in the runs behind the paper's numbers.

Unless a step says otherwise it is on by default. The builders' settings that change how the
server samples or solves, including those set by environment variables, are reported in the
server's handshake metadata (§8); the per-embodiment constants of the MimicGen and DROID
policies (gripper gate, column masks, view weights, unit scaling) are not.

## 1. Embodiments

| Embodiment | Builder | Planner | Motion fed to the solve | Tracker |
|---|---|---|---|---|
| DROID (FR3) | `vera/server/start_server_droid.py` | WAN | point tracks on the dreamed video | AllTracker |
| MimicGen (sim) | `vera/server/start_server_mimicgen.py` | WAN | point tracks on the dreamed video | CoTracker (`VERA_TRACKER_BACKEND`) |
| PushT (sim) | `vera/server/start_server_pusht.py` | DFoT | the planner's own dense flow channel | none |
| Allegro (sim) | `vera/server/start_server_allegro.py` | WAN | see [ALLEGRO.md](ALLEGRO.md) | see [ALLEGRO.md](ALLEGRO.md) |

All builders are served by `vera/server/start_vera_server.py` through the adapter in
`vera/server/protocol/vera_policy_adapter.py`. The solve and post-processing live in
`vera/policy/motion_policy.py` and its subclasses `motion_policy_droid_native.py`
(DROID), `motion_policy_gripper.py` (MimicGen) and `motion_policy_allegro.py`; the solver
itself is `vera/controller/jacobian.py`.

## 2. Planner sampling

| Step | What it does | Default | File |
|---|---|---|---|
| Sampling steps | Denoising steps per planned chunk. `--sample-steps` overrides the builder value. A `reload` request without `sample_steps` uses the launch `--sample-steps`, or 10 when none was given. | DROID and MimicGen: the algo config's `sample_steps` (40 if absent); PushT: 100 (`VERA_PUSHT_PLANNER_STEPS`) | builders, `start_vera_server.py` |
| TeaCache | Skips the WAN DiT block loop and reuses its cached residual on denoising steps whose timestep modulation changed by less than a relative-L1 threshold since the last computed step, so sampling is approximate. At the default 0.10, sampling measured about 1.4x faster at PSNR 46 / LPIPS 0.09 against uncached samples; quality dropped sharply above 0.15. | On at 0.10 for WAN planners (DROID, MimicGen, Allegro); `--no-teacache` turns it off, `--teacache-thresh` sets it. Not applied to the PushT DFoT planner. | `start_vera_server.py`, `vera/models/wan/dit_cache.py` |
| Context length | The WAN context is trimmed to the largest `k * stride + 1` frames by dropping the oldest frames, never padded by repeating a frame. The first request of an episode passes the short context as is. | WAN planners | `motion_policy.py` (`_compute_plan_joint`), `vera_policy_adapter.py` |
| Static-context annealer | While the mean absolute difference between the last 8 context frames is below 1.0 (0-255 scale), the chunk is sampled with `hist_guidance=0`; the planner's own value is restored once the context moves. A per-request `hist_guidance` takes precedence. | Off; `--static-context-anneal` turns it on. Only WAN planners have history guidance. | `vera_policy_adapter.py` |

## 3. Motion fed to the solve

| Step | What it does | Default | File |
|---|---|---|---|
| `motion_plan_scale` | Multiplies the planned track displacements (or flow) before the solve. The solve is linear in the planned motion, so every action dimension, including MimicGen's gripper intent, scales by the same factor. | DROID 3.0 (`MOTION_PLAN_SCALE`), MimicGen 1.0 (`VERA_MOTION_PLAN_SCALE`), PushT 30.0 (`VERA_PUSHT_MOTION_PLAN_SCALE`); runtime-settable through `configure` | builders, `motion_policy.py` |
| Track validity | Tracks that are not visible in both frames, non-finite, or outside the image in either frame get weight 0. | All track paths (DROID, MimicGen, Allegro) | `motion_policy.py` (`_resize_track_frame`) |
| Track outlier drop | Tracks whose raw displacement has `abs(dx)` or norm of at least the widest view's width minus 1 pixel get weight 0. The test uses the displacement before `motion_plan_scale`. | All track paths; `max_track_abs_dx` / `max_track_disp_norm` override the limits | `motion_policy.py` (`_track_outlier_mask`) |
| Tracker | Which point tracker runs on the dreamed video. CoTracker loads `cotracker3_offline` from `torch.hub` (`facebookresearch/co-tracker`, not pinned to a revision) with a 15x15 query grid; AllTracker needs a checkout set by `VERA_ALLTRACKER_ROOT`. Releases before this one built AllTracker for every WAN planner whatever this setting said (the WAN pipeline's config names the field `backend`), so MimicGen results produced with them used AllTracker. The handshake field `tracker_built` names the tracker actually built. | DROID AllTracker, MimicGen CoTracker, PushT none | `vera/tracking/tracker_backends.py`, builders |
| PushT flow | The DFoT planner predicts flow together with RGB and the solve uses that flow at every pixel; no tracker runs, and `VERA_PUSHT_TRACKER_BACKEND` does not change the actions. | PushT | `motion_policy.py` (`_flow_rgb_chunk_to_actions`), `start_server_pusht.py` |

## 4. The solve

`tikhonov_solve` solves `(JᵀJ + (lam² + 1e-12) I) du = Jᵀy` per batch row, after weighting
the rows of `J` and `y`. `lam` enters squared.

| Step | What it does | Default | File |
|---|---|---|---|
| Ridge | `lam=0` is plain least squares. | DROID `lam=0`, MimicGen `lam=0`, PushT `lam=5` (a ridge of 25, `VERA_PUSHT_LAM`) | `vera/controller/jacobian.py`, builders |
| DROID view weights | Jacobian rows and flow of the two exterior cameras are weighted 10, the wrist camera 1. Exterior Jacobians and flows are much smaller than the wrist's, and a view's share of `JᵀW²y` grows with `w²·‖J‖·‖y‖`, so with equal weights the wrist view decides the solve. | DROID; `configure(view_solve_weights=...)` overrides | `motion_policy_droid_native.py` (`_DROID_VIEW_SOLVE_WEIGHTS`) |
| DROID column and flow options | Zero chosen action columns of `J` for all views or per view; normalize each view's flow to unit norm. | Off; `configure(jacobian_zero_action_dims=..., per_view_jacobian_zero_action_dims=..., per_view_flow_normalize=...)` | `motion_policy_droid_native.py` |
| MimicGen column masks | Action layout `[x, y, z, roll, pitch, yaw, gripper]`. The roll and pitch columns are zeroed for every view. On the agent-view camera the gripper, yaw, pitch and roll columns are zeroed, so that view only informs translation. | MimicGen (`jacobian_zero_channels=(3, 4)`, `gripper_jacobian_exclude_view_keys=["agentview_image"]`) | `motion_policy_gripper.py` (`_mask_jacobian`) |
| MimicGen gripper column | On the wrist view, the gripper column's bottom 8.98 % of image rows (23 of 256) is zeroed and the column is multiplied by -10. With `lam=0` this is the same as solving the gripper value from the wrist view without those rows, flipping its sign and dividing it by 10, before the gripper gate (§5). | MimicGen (`gripper_jacobian_focus_gain=-10`, `gripper_jacobian_focus_bottom_margin_ratio=0.08984375`) | `motion_policy_gripper.py`, `start_server_mimicgen.py` |
| Control views | Restrict the solve to the listed views while the planner still dreams all of them. | All views; `configure(control_view_keys=[...])` | `vera/policy/multiview.py` |
| Smoothing and flow threshold | EMA over consecutive solves; drop pixels with small planned motion. | Off (`smoothing=0`, `weight_flow_thresh=0`) in every builder | `vera/controller/jacobian.py`, `motion_policy.py` |

## 5. After the solve

| Step | What it does | Default | File |
|---|---|---|---|
| Action scale and clip | `du` is multiplied by `action_scale`, then clipped to `±clip_du`. | PushT `action_scale=8` (`VERA_PUSHT_ACTION_SCALE`); DROID and MimicGen 1.0; `clip_du=10000` everywhere, which does not clip | `motion_policy.py`, `motion_policy_adaptive.py` |
| DROID units | The Jacobian is denormalized before the solve, so `du` is in physical units and is sent unchanged (`actions_already_metric=True`). The gripper value is sent raw; the client closes the gripper when it exceeds 0.5. | DROID | `motion_policy_droid_native.py`, `vera/controller/action_player.py` |
| MimicGen unit scaling | Translation x 0.12, rotation x 1/45, roll and pitch commands set to 0. | MimicGen (`action_scale_translation=0.12`, `action_scale_yaw=1/45`, `action_zero_channels=(3, 4)`) | `motion_policy_gripper.py` (`get_final_action`), `start_server_mimicgen.py` |
| MimicGen gripper gate | The raw gripper value is smoothed by an EMA (weight 0.5 on the previous value). Values with absolute value below 0.12 are ignored. The gripper closes when the filtered value exceeds 0.18 and opens when it falls below -0.18; after a close, opening is blocked for 15 steps. The output is +1 (close) or -1 (open). | MimicGen (the class defaults are close 0.05, open 0.1, no deadband, 3 steps) | `motion_policy_gripper.py` (`_apply_gripper_gate`), `start_server_mimicgen.py` |
| MimicGen adaptive channel gains | After each step, realized translation and rotation are compared with the dreamed ones. When the arm under-delivers, a group's target gain is current / ratio but at most 8 % above the current gain; when it over-delivers, the target is current / ratio divided by 1 + 0.18 x overshoot. Gains move toward the target with an EMA of 0.18 and stay within [0.45, 1.2]. They only update when a runner reports the realized motion through `observe_rollout_feedback`, which the in-process `MimicgenRunner` does and the websocket protocol does not, so served MimicGen rollouts keep the gains at 1.0. | Enabled in the MimicGen config; effective only in-process | `motion_policy_gripper.py`, `motion_policy_adaptive.py`, `start_server_mimicgen.py` |
| PushT execution | The planner predicts 3 future frames per replan and 2 of the solved steps are executed. The PushT runner multiplies `du` by `actions_vel_scale=25` to get the environment's pixel velocity, which the environment clips to 512. | PushT (`VERA_PUSHT_ACTION_CHUNK_HORIZON`, `VERA_PUSHT_N_ACTION_STEPS`) | `start_server_pusht.py`, `vera/env_runner/pusht_runner.py` |

How the evaluation scripts start episodes and score them is described in
[EVALUATION.md](EVALUATION.md).

## 6. Adapter options

These change the actions after the policy returns them. Both are off unless a request
turns them on, and no client in this repository does. Once on, they stay on for later
episodes and clients, and later handshakes report them as `flow_comp` and `adaptive_gains`.

| Step | What it does | Turned on by | File |
|---|---|---|---|
| Flow compensation | Expected chunk translation = `flow_comp_klin` (default 0.005) x mean planned-flow magnitude in pixels. If the solved translation is smaller, the chunk's translation is scaled up to the expected value, by at most 2.5x. | request field `flow_comp=true` | `vera_policy_adapter.py` |
| Adaptive translation gain | From the `eef_pos` the client sends, the gain moves toward commanded / realized translation of the previous chunk (EMA weight 0.15, clamped to [0.5, 2.2]) and scales the translation of each outgoing chunk. Skipped when the client reports `rails_bound`; the gain persists across episodes. | request field `adaptive_gains=true` | `vera_policy_adapter.py` |
| Collapse warning | Logs a warning when a chunk's mean absolute action is below 1e-3; actions are not changed. | always | `vera_policy_adapter.py` |

The static-context annealer (§2) also lives in the adapter.

## 7. Robot client (DROID)

`vera/controller` drives a DROID robot (or a replay or MimicGen backend) from the server.

| Step | What it does | Default | File |
|---|---|---|---|
| Per-step clamps | Non-finite actions are rejected and the robot holds its pose. For `se3_delta` actions, translation is clipped to 3 cm and rotation to 3 degrees per step. | On | `robot_iface.py` |
| Downward-step limit | A tighter limit on downward z only. | Off (`max_descent_step=None`) | `robot_iface.py` |
| Chunk translation budget | If a chunk's summed translation path exceeds the budget, its translation is scaled down uniformly. | Off (`max_chunk_trans=None`) | `action_player.py` |
| Gripper | Close when the raw gripper value exceeds 0.5. | On | `action_player.py` |
| z-score gripper gate | Close and open from a running z-score of the raw gripper value, optionally only once the commanded descent has slowed (`arrival_dz`). | Off (`enable_z_gate`) | `action_player.py` |
| Rotation lock | P-control holds chosen rotation dimensions at the episode-start orientation. | Off (`rot_lock_dims=[]`) | `robot_iface.py` |
| Phase-dependent plan scale | Different `motion_plan_scale` with the gripper open and closed, sent through `configure`. | Off (`set_phase_mps`) | `controller.py` |
| Settle frames | After each chunk, 5 steps are waited out at the control rate; their frames are read but not added to the planner context. | On in `run_sync` (`settle_steps=5`) | `controller.py` |
| Cold start | The first request of an episode carries one real frame; the context then fills from frames captured during playback. | On (`warmup_frames=1`, `prefill=False`) | `controller.py`, `obs_builder.py` |

## 8. Reproducibility settings

| Setting | What it does | Default |
|---|---|---|
| `sampler_seed` in the reset message | The adapter seeds `random`, `numpy` and `torch` (CPU and CUDA) after resetting the policy, so an episode's sampling noise depends only on the seed (up to nondeterministic GPU kernels). The seed is logged and returned in each chunk's `info`. | No seed |
| `--deterministic` | Deterministic cuDNN and torch algorithms where available, with a warning for ops that have none; sets `CUBLAS_WORKSPACE_CONFIG`. Slower. | Off |
| Handshake metadata | Besides the model labels, the server reports `planner` and `idm` (the checkpoints or wandb runs it loaded), `tracker_built`, `sample_steps`, `n_action_steps`, `action_chunk_horizon`, `context_frames`, `lang_guidance` and `hist_guidance` (None for planners without guidance), `motion_plan_scale`, `control_view_keys`, the solve's `lam`, `action_scale`, `clip_du`, `smoothing` and `weight_flow_thresh`, `teacache`, `static_context_anneal`, `deterministic`, `flow_comp` and `adaptive_gains`. `configure` calls and per-request guidance that change these update what later connections receive. | |

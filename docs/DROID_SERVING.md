# DROID Policy Serving

## 1. What you get

This walkthrough serves the two-stage DROID policy on real hardware (Franka FR3 on a
DROID rig): a fine-tuned WAN 2.1 I2V 14B video planner (`wan-droid-14b`) generates a
language-conditioned multi-view future on a 128×576 three-camera canvas, and a
VGGT-based Jacobian IDM (`idm-droid`) turns that predicted video into actions.
The server exposes the whole stack over a websocket; the client sends camera context +
proprioception, gets back a chunk of 10 SE(3)-delta actions (`(tx,ty,tz,rx,ry,rz,gripper)`),
and plays them at 15 Hz through the robot's impedance controller. Everything up to and
including §4 runs without a robot: the replay backend feeds recorded camera clips through
the same wire path, so you can check the full stack on the server first.

> **Research code — no safety certification.** VERA is an experimental research policy.
> It has not been tested for functional safety, carries no certification (ISO 10218 /
> ISO/TS 15066 or otherwise), and can command arbitrary, unpredictable motions at any
> time — including after many successful chunks. It must never be run near people, on
> hardware without a hardware e-stop, or in any setting where an unexpected full-speed
> motion could cause injury or damage. You are solely responsible for safe operation of
> your robot. Read §6 (Safety) in full before connecting any hardware.

## 2. Prerequisites

### Checkpoints

All VERA checkpoints are hosted at
[huggingface.co/sizhe-lester-li/VERA](https://huggingface.co/sizhe-lester-li/VERA):

```bash
# hf: the huggingface_hub 1.x CLI in its own environment (see GETTING_STARTED.md); older CLIs
# truncate this repo's file listing and print "Fetching 0 files"
hf download sizhe-lester-li/VERA --include "wan-droid-14b/*"     --local-dir vera-ckpts   # ~31 GB: DiT-only bf16 + algo_config.yaml
hf download sizhe-lester-li/VERA --include "idm-droid/*"         --local-dir vera-ckpts   # ~5.1 GB: model.ckpt + config.yaml
hf download sizhe-lester-li/VERA --include "droid-demo-clips/*"  --local-dir vera-ckpts   # ~100 MB: 3-camera test clips
```

You also need the frozen Wan2.1 base components (UMT5 text encoder, WAN VAE, CLIP), which
come from Wan-AI and are not re-hosted here:

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir /path/to/Wan2.1-I2V-14B-480P
```

License caveat: `idm-droid/` bundles VGGT-1B backbone weights and is therefore
CC-BY-NC-4.0 (non-commercial); the other weights used here are Apache-2.0. The code is MIT
except the parts listed in [NOTICE](../NOTICE).

### Environment variables

The hosted `algo_config.yaml` resolves all base-model paths through two environment
variables (with `${oc.env:...}` in the yaml), so no paths need editing:

```bash
export VERA_DROID_CKPT_DIR=./vera-ckpts/wan-droid-14b          # tuned DiT + algo_config.yaml
export VERA_WAN14B_CKPT_ROOT=/path/to/Wan2.1-I2V-14B-480P      # frozen text encoder / VAE / CLIP
```

Optional: `VERA_DROID_DYNAMICS_CKPT` (path to the IDM `model.ckpt`; defaults to
`<repo>/vera-ckpts/idm-droid/model.ckpt`, which the download above already satisfies —
see known-gap #1 below), `VERA_DEBUG_DUMP_DIR` (fallback per-chunk dump dir, see §3),
`VERA_ALLTRACKER_ROOT` (the directory that contains a clone of the
[AllTracker](https://github.com/aharley/alltracker) repo named `alltracker` — it is not
pip-installable, and DROID uses the `alltracker` tracker backend by default; the clone itself
must also be on `PYTHONPATH`, see [GETTING_STARTED.md](GETTING_STARTED.md#trackers)),
`XDG_CACHE_HOME` (fallback checkpoint cache when `<repo>/outputs/downloaded` is
unwritable).

### GPU

One ~80 GB card (A100-80GB or H200) holds the 16.39B-param stack in bf16. Build + load
takes ~3 min. Install `flash_attn`: without it the WAN attention falls back to SDPA with no
warning, which is ~3× slower (~47 s vs ~15 s per generation). If serving is slow, first
check that `flash_attn` imports.

### Known gaps in the released code (read before filing issues)

1. IDM checkpoint resolution: the local file first, then wandb.
   `vera/server/start_server_droid.py` loads the local checkpoint at
   `<repo>/vera-ckpts/idm-droid/model.ckpt` (with the `config.yaml` sidecar next to
   it, which is the layout the §2 download produces) whenever that file exists; no
   patching or flags are needed. Override the path with the `VERA_DROID_DYNAMICS_CKPT`
   env var. When no local checkpoint is found, the server stops with an error unless
   `--dynamics-run-id` names a wandb run to load instead, against the placeholder entity
   placeholder (`your-wandb-entity`), which will not resolve on machines without wandb
   access. Note that `--dynamics-run-id` is ignored without a warning whenever the
   local checkpoint exists (the local file takes precedence).

## 3. Start the server

```bash
export CUDA_VISIBLE_DEVICES=0
python -m vera.server.start_vera_server --embodiment droid --port 8800 \
    --algo-config ./vera-ckpts/wan-droid-14b/algo_config.yaml \
    --sample-steps 10 \
    --debug-dump-dir ./droid_dumps
```

Healthy startup (~3 min):

```
WanModel loaded ... 16.39B params ...
[teacache] enabled rel_l1_thresh=0.100 on WanModel
vera policy server on 0.0.0.0:8800 | ... | H=10 dt=0.0667 | host=<gpu-node> git=<sha>
server listening on 0.0.0.0:8800
```

The main options:

| Option | Effect |
|---|---|
| `--sample-steps` | Diffusion steps per generation; latency scales ~linearly. Use 10 for fast iteration and 25 as a starting point on a robot; 40 (the yaml quality default) adds about 9 s per chunk without a clear gain in behavior. |
| `--teacache-thresh` / `--no-teacache` | DiT step-skipping cache, on by default at 0.10 (~1.4× on top of flash_attn, close to lossless: PSNR 46.5 / SSIM 0.851). 0.10–0.15 is safe; do not go above ~0.15: at 0.25+ quality collapses (SSIM 0.85→0.40). |
| `--debug-dump-dir` / `--no-debug-dump` | Per-chunk npz rollout dumps (dream / jacobian / flow / actions), written on a background thread (no latency cost; uses disk and one CPU thread). On by default for DROID, so robot sessions are recorded, in `./outputs/droid_debug_dumps` under the folder the server is started from. Precedence: `--no-debug-dump` > `--debug-dump-dir` > `$VERA_DEBUG_DUMP_DIR`. Cap disk with `configure_runtime(debug_dump_max_bytes=...)`. |
| `--vis-port N` | MJPEG live dashboard (`/policy.mjpg`, `/input.mjpg`, ...): predicted vs executed frames per chunk. `0` (default) disables it entirely, including the per-infer frame copy on the hot path. |
| `--text "..."` | Default task prompt (also overridable per-request). |
| `--dynamics-run-id` | Loads the IDM checkpoint of this wandb run when no local IDM checkpoint exists; ignored without a warning when the local `./vera-ckpts/idm-droid/model.ckpt` exists (the local file takes precedence; see §2 known gap 1). |
| `--host` / `--port` | Websocket bind; server binds `0.0.0.0`. Use a port no other policy server uses: a client on the wrong port gets answers from a different policy with no error. |

Runtime `configure` endpoint (no restart): `sample_steps`, `lang_guidance` /
`hist_guidance`, `motion_plan_scale`, `n_action_steps`, `control_view_keys`,
debug-dump toggles. (Gripper-gate settings cannot be configured on the DROID
server: sending `gripper_thresh` etc. returns `configure failed: TypeError`; they
exist only on the mimicgen policy. The DROID gripper z-gate is client-side, configured
via `ActionPlayer.enable_z_gate()`; see §5.) **Warning:** `motion_plan_scale` defaults
to 3.0, which is too large for first contact; **set it to 1.0 via `configure` before any
robot motion** (§6). A `reload` endpoint hot-swaps the WAN ckpt,
IDM ckpt, or whole embodiment from the client (~3–4 min rebuild; process and port stay
up; `configure` state is cached and replayed onto the new policy). After any reload,
re-read `get_server_metadata()`: `context_frames`, horizon budget, and action scales
change per checkpoint. Never `reload` or change `motion_plan_scale` upward while a robot
episode is running — stop playback, finish the episode, reload, re-read
`get_server_metadata()`, and re-validate with a single supervised `--max-steps 1` chunk
before resuming (checkpoint swaps change action scales and gripper statistics, §8).

Guidance defaults: the yaml ships `lang_guidance: 3.0` / `hist_guidance: 2.0`. On a robot,
start from 5.0 / 1.5: with 3.0 the predicted video of the cold-start chunk often shows a full
grasp sequence, and 5.0 suppresses it.

Networking: from the robot workstation, `ssh -N -L 8800:localhost:8800 <user>@<gpu-node>`
and connect the client to `127.0.0.1:8800`, or connect directly to the node IP.

## 4. Validate without a robot

Run the full stack against the bundled demo clips (one mp4 per view, in
`view_keys` order) before any hardware is involved:

```bash
python -m vera.controller.run_controller --mode sync --backend replay --host 127.0.0.1 --port 8800 \
    --videos vera-ckpts/droid-demo-clips/second_set/varied_camera_1.mp4 \
             vera-ckpts/droid-demo-clips/second_set/varied_camera_2.mp4 \
             vera-ckpts/droid-demo-clips/second_set/hand_camera.mp4 \
    --prompt "pick up the object" --max-steps 3
```

(`vera/server/example_client.py` — `python -m vera.server.example_client` — is a
minimal raw-websocket demo client that streams the same three `droid-demo-clips`;
`run_controller --backend replay` is the full-featured hardware-free path, and
`vera/server/protocol/websocket_policy_client.py` is the thin ws client underneath
both. Since the clips replay open-loop — observations never follow the returned
actions — expect a healthy cold-start chunk and then near-zero chunks with
`[collapse-canary]` warnings: that is the documented static-context behavior
(troubleshooting #2/#4), not a broken install. Round-trips completing with
`action chunk shape=(10, 7)` is the success signal here.)

Expected handshake (available via `client.get_server_metadata()` after connect):
`view_keys=["varied_1","varied_2","hand"]`, `proprio_keys=["q_robot","eef_pos","eef_quat","gripper_qpos"]`,
`action_space=se3_delta` (the server advertises the IDM's `action_mode`; the hosted
`idm-droid` is SE(3)-delta),
`action_horizon=10`, `action_dim=7`, `context_frames=9`,
`control_dt=1/15`, `gripper_is_raw=True`, `actions_already_metric=True`,
`action_abs_scale` (per-dim), plus provenance (`git_head`, `hostname`, `argv`). The
client warns on CODE DRIFT if the server git sha differs from the client's. The client of
the first release cannot read this release's handshake (it stops with a `TypeError` on the
first key it does not know), so update the robot machine together with the server; this
release's client logs keys it does not know and ignores them.

Expected result: 3 chunks, each `action=(10, 7)`, `|mean| ~ 0.02`. A healthy
per-chunk log shows infer latency, the action shape, the action abs-mean, and (on the
server side) the context count (`ctx=9` once the rolling window is full). Client-side
(`vera/controller/controller.py`):

```
infer 5.20s action=(10, 7) |mean|=0.0210
```

Server-side (`vera/server/protocol/vera_policy_adapter.py`):

```
[infer #1] 5.20s H=10 chunk=24 ctx=9 |mean|=0.0210 cold_start
```

`|mean|` below `1e-3` fires the `[collapse-canary]` warning: a near-frozen chunk (see §8).

Expected latency (as measured on the authors' setup: n=20 cycles after warmup,
full 3-view stack; one cycle = 10 actions):

| Config | GPU | steps | teacache | full cycle | per-action |
|---|---|---|---|---|---|
| Default (quality) | H200 | 40 | off | 26.5 s | 2.65 s |
| Deployed | H200 | 10 | 0.10 | 5.2 s | 0.52 s |
| Default (quality) | A100 | 40 | off | 55.6 s | 5.56 s |
| Deployed | A100 | 10 | 0.10 | 10.4 s | 1.04 s |

If your numbers are ~3× worse than the table, your env is missing `flash_attn` (§2).

## 5. Connect a real robot

> **Before wiring anything to a real arm, read §6 (Safety) in full.** Do not proceed
> past this point without: a hardware e-stop within reach, a second person or your own
> full attention on the robot, client-side delta clamps enabled, and workspace limits
> enforced in your robot env.

The only robot-specific glue you write is a `RobotBackend` (`vera/controller/robot_iface.py`)
returning a state dict with per-view frames under `varied_1` / `varied_2` / `hand`
plus `joint_position`, `cartesian_position` (`[xyz, euler]`), and gripper position.
`ObsBuilder` (`vera/controller/obs_builder.py`) does the rest: resizes each view to
128×192 RGB, width-concatenates in `view_keys` order, maintains the rolling context
window, and emits the wire dict.

### Obs sent per `infer`

| wire key | content | shape / dtype |
|---|---|---|
| `context_rgb` | last `context_frames` frames, per-view resized then width-concatenated in `view_keys` order | `[T, 128, ΣWᵢ, 3]` uint8 |
| `view_keys` / `view_widths` | `["varied_1","varied_2","hand"]` + per-view widths (summing to ΣW) | lists |
| `q_robot` | joint positions (7) | float32 |
| `cartesian_position` | eef pose `[xyz, euler]` (6) | float32 |
| `gripper_position` | (1) | float32 |
| `session_id` | uuid, one per episode | str |
| `prompt` | task text (re-conditioned on change, ~50 ms) | str |

Cold start: the first infer of an episode sends a single frame (T=1), never a repeated
window. The server pads internally; the client must not repeat the seed frame itself (a
perfectly static context makes the planner predict no motion; see §8). Then append one
frame at every executed control step and send the most recent `context_frames` each
infer.

### Actions returned

`{"action": float32 (10, 7)}` — SE(3) deltas plus a raw gripper channel.

SE(3) delta convention (the one the training loader uses): `dT = T1 @ inv(T0)` in the
world/base frame (left-multiplied); translation in meters (not eef-projected, not divided
by dt); rotation = axis-angle rotvec of `R1·R0ᵀ` in radians; gripper = raw delta. The
DROID server sets `actions_already_metric=True` in the handshake: the actions arrive in
physical units and the client must not rescale them; `ActionPlayer`
(`vera/controller/action_player.py`) enforces this. Do not add extra scale factors; the
denormalization must match training.

Gripper: raw float, last dim. Simple binarize is `>0.5 → close` (position-mode
bang-bang), but the z-score gate (`GripperZGate` in `action_player.py`: Welford
z-score with arrival gating, which commits a close only once the descent has slowed) is
strongly recommended: raw gripper statistics vary wildly across IDM checkpoints and absolute
thresholds do not transfer (§8). Enable it via
`ActionPlayer.enable_z_gate(k, arrival_dz)`; `arrival_dz` has no default and must be
passed explicitly (e.g. `0.002` m/step). Optionally, a multi-vote open debounce is
available by constructing `GripperZGate(..., open_steps=2)` yourself; the default is
`open_steps=1` and `enable_z_gate()` does not expose it. Make sure your robot env uses
`gripper_action_space="position"`.

Playback: `control_dt = 1/15 s`. The client applies each of the 10 actions at 15 Hz
via a non-blocking robot command; the low-level 1 kHz impedance controller interpolates
between the 15 Hz setpoints. One chunk = 0.67 s of motion.

### Controller modes and lifecycle

`VeraController` (`vera/controller/controller.py`) runs two modes:

- `sync_hold` — obs → infer → play chunk → repeat; robot frozen during infer.
  Default and the right mode for first contact.
- `async_pipeline` — infer for chunk N+1 runs on the obs snapshot from the start of
  chunk N (1-chunk stale); robot holds last pose on underrun. Necessary for smooth
  motion: chunk playback is 0.67 s vs 5–20 s infer, so the sync loop is ≥87% frozen.
  Switch to `async_pipeline` only after multiple clean, fully supervised `sync_hold`
  episodes at reduced `motion_plan_scale`. Async does not relax any safety
  requirement — the operator must remain at the e-stop for every episode; there is no
  unattended mode.

Episode lifecycle: new episode → new uuid → `client.reset({"session_id", "reason"})`;
the server also resets on its own when the `session_id` changes. On
stop/SIGTERM: stop playback, send one final `reset` (flushes server-side artifacts),
close the socket.

Bring-up order: clean server log → replay smoke (§4) → wire your camera reader →
**dry run: run the full loop with robot commands disabled (log actions, send nothing)
and check magnitudes against `action_abs_scale`** → set `motion_plan_scale=1.0`
via `configure` (§6) → `sync` mode with `--max-steps 1`, hand on the e-stop, and watch a
single chunk → raise `--max-steps` under continuous supervision → switch to async only
after several clean supervised sync episodes.

## 6. Safety

**Research code — no safety certification.** VERA is an experimental research policy
with no functional-safety testing or certification; it can command arbitrary,
unpredictable motions at any time (see the disclaimer in §1).

**This stack commands a real arm. Always:**

- **E-stop within reach at all times. Never leave the robot unattended** while the
  controller is running.
- **Keep client-side clamps on; they are the main safeguard:** clip / rate-limit deltas
  before sending (recommended starting values: 1–3 cm and 3° per step), plus a per-chunk
  translation budget of 0.12–0.15 m with uniform scaling (preserves direction). Verify
  the clamps are live before the first commanded chunk: in the dry-run (§5), inject a synthetic
  oversized action (e.g. 0.3 m tz) through your playback path and confirm the logged
  post-clip command respects the 1–3 cm/step and 0.12–0.15 m/chunk rails. If your
  integration constructs `ActionPlayer` yourself, confirm the clip/rate-limit/budget
  parameters are set; they are your responsibility, not the server's.
- **Start with reduced action scaling.** `motion_plan_scale` is runtime-settable via
  the `configure` endpoint. Before the first commanded chunk, set the scale down
  explicitly; do not rely on the builder default:
  `client.configure(motion_plan_scale=1.0)` (or patch the `MOTION_PLAN_SCALE`
  constant in `start_server_droid.py`). The shipped default of 3.0 is not a recommended
  starting point: values from 2.5 up tend to overshoot, and 1.0–1.5 is the recommended
  range. Begin low and raise it step by step, and if the robot moves far less than the
  predicted video shows, check this setting *before* raising your clamp limits (§8).
- **Enforce workspace limits in your robot env** independently of anything the policy
  sends; the server knows nothing about your table. For first sessions: set
  conservative virtual walls (a box a few cm above the table surface and well inside
  the rig), clear the workspace of anything fragile or rigid the arm could crash into,
  and start from a home pose with margin below and around it: the planner tends to move
  down sharply on the first chunk (§8).
- **Validate open-loop first:** run §4's replay smoke, then a single chunk
  (`--max-steps 1`) with your hand on the e-stop, before any closed-loop episode.
- Keep debug dumps on for robot sessions: analysing a bad chunk afterwards needs the
  predicted video / jacobian / action npz.

## 7. Performance expectations

Beyond the latency table in §4:

- flash_attn gives the largest speedup (3×) over the SDPA fallback.
- teacache 0.10 adds ~1.4× on top. At the deployed 10-step setting it stays close to the
  uncached output (PSNR 46.5 / SSIM 0.851 / LPIPS 0.087, 33% of DiT steps skipped). ≥0.25
  destroys quality (SSIM → 0.40).
- Per-DiT-step cost ≈ 0.64 s (H200) / 0.52 s (A100) at 3 forward passes per step.
  Denoise dominates the cycle (~4.3 s of the 5.2 s H200 deployed cycle); tracker
  ~0.28 s, Jacobian IDM ~0.22 s, action solve ~0.02 s.
- Context length does not change latency in the benchmark (the DiT pads to a fixed latent
  budget), but it changes behavior a lot; see §8 on ctx=9 vs ctx=21.
- Duty-cycle math: 0.67 s of motion per chunk vs 5–20 s infer means `sync` mode is
  mostly frozen. Levers: async pipelining (§5), fewer steps, a longer horizon (the WAN
  predicts up to 24 future frames = 1.6 s), or accept stop-and-go.

## 8. Troubleshooting

Symptom → cause → fix on a real robot:

1. Chunk-boundary jump / discontinuous first action of each chunk → client sent 1–2
   context frames instead of the full window, so each plan is ungrounded relative to
   the last → maintain the rolling per-step context buffer; verify `ctx=<expected>` in
   the log on every infer.
2. `[collapse-canary]` / frozen chunks (`|mean| < 1e-3`) → too few or *static*
   context frames → fix context plumbing; never pad with repeated frames.
3. Temporal state wiped every chunk → client created a new `session_id` per infer
   (e.g. by looping the `--max-steps 1` first-contact recipe) → ONE session id per
   episode, exactly one reset pair, `cold_start` at most once per episode.
4. Robot freezes after a padded cold start → prefilling the context with held (static)
   frames makes the predicted video stop moving within ~2 chunks → use a true 1-frame cold
   start, or give the context real inter-frame signal: a short scripted real motion before
   infer #1, or settle-capture of ~9 *real* (sensor-noisy) frames.
5. First-chunk prediction weak or wrong → 1-frame cold start (not teacache —
   teacache resets per generation) → execute only 1–2 actions of the first chunk then
   replan; `lang_guidance=5.0` suppresses the spurious cold-start grasp that 3.0
   tends to produce.
6. Freezing near contact with long context → a 21-frame context acts as a static
   attractor near contact → use a 9-frame context; with it the policy also retries after a
   missed grasp (close → reopen → re-close).
7. Robot moves far less than the predicted video shows → planner-side scale interacting with
   client clamps (commanded steps far above `action_abs_scale` are mostly clipped by a tight
   clamp) → check `motion_plan_scale` first (1.0 instead of the default 3.0), then relax
   clamps step by step; keep the per-chunk budget as the main safeguard.
8. Adaptive-gain windup → an achieved-vs-desired gain estimator integrating against
   the clip rails climbs monotonically to its cap → make gain updates rails-aware (skip
   updates on clamped chunks) or feed back post-clip executed translation (the
   `rails_bound` / `executed_trans` infer extras exist for this).
9. Gripper never re-opens → robot env defaulted the gripper to *velocity* mode, so a
   binarized 0.0 "open" was a zero-velocity no-op → pass
   `gripper_action_space="position"` to match binarize semantics.
10. Gripper never closes (|raw| < 0.1 vs a 0.5 threshold) → weak raw gripper channel
    + naive absolute threshold → use the z-score gate with arrival gating and open
    debounce (§5).
11. Gripper thresholds don't transfer across IDM checkpoints → gripper-delta
    statistics differ between checkpoints, so thresholds set for one can sit inside the
    noise of another → after any IDM swap, recalibrate: measure the gripper delta
    distribution from the first debug dumps BEFORE trusting any gate.
12. EEF orientation drifts on rotation-zeroed dims → the cartesian impedance
    controller drifts pitch open-loop → client-side rot-lock: P-control
    to the episode-start orientation snapshot (~3.0 rad/s per rad) on the zeroed dims.
13. Early release / early close / carry undershoot → the task progress in the predicted
    video runs ahead of reality (monocular geometry + generated content: the video already
    shows the goal reached), and the gate executes what the video shows; the depth at which
    the gripper commits to closing differs between checkpoints → arrival gating, an optional proprio z-floor on close commits,
    or scene finetuning.
14. Weak vertical (tz) actions → world-vertical motion lies near the wrist camera's
    optical axis → near-zero pixel flow → weakly observed tz Jacobian column, shrunk by
    ridge regularization (normalization scales are NOT the culprit) → diagnose with the
    planner-flow vs J-column vs solved-tz numbers in the debug dump; consider view
    weighting.
15. Last context frame blurred on gripper-transition chunks → fingers still moving
    when the last context frame is captured → settle-capture (wait until two consecutive
    frames differ below threshold) instead of a fixed frame count.
16. Unexpected behavior after `reload` → stale client-side metadata → always re-read
    `get_server_metadata()` after a reload or restart (`context_frames`, horizon budget,
    and action scales change per checkpoint). Ctrl-C triggers a final reset so dump
    artifacts flush; a mid-infer crash can leave one half-written npz (known, tolerated).
17. Client dies mid-inference with `keepalive ping timeout` (close code 1011) →
    the server's event loop blocks for the full planner inference (tens of seconds on
    cold start), so it cannot answer websocket keepalive pings and the client hangs up
    before the action arrives → disable client-side keepalive (`ping_interval=None` in
    `websockets`' connect, as `example_client.py` does) or raise the ping timeout well
    above your worst-case inference latency.

Recommended starting values on a robot:
`sample_steps=25`, `lang/hist guidance = 5.0/1.5`, `motion_plan_scale=1.0–1.5`,
context 9 frames, horizon 12–16 (context lengths must satisfy `k·4+1` — the latent
stride). A slightly lower episode home pose shortens the planner's
first-chunk downward move.

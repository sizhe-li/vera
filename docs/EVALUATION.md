# Evaluation

`vera.eval` evaluates a running policy server in simulation. A client per benchmark runs the
episodes, writes one JSON line per episode, and prints a summary; `python -m vera.eval.report`
summarizes a file again later or compares two files.

By default every number comes from seeded start states, scored with the
benchmark's standard success rule, one episode per start, with a recorded sampler seed per
episode. The protocol of the paper's PushT number is available as the named preset `paper_v1`.

| Benchmark | Client | Default starts | Rule |
|---|---|---|---|
| PushT | `python -m vera.eval.pusht` | 100 seeded test starts | `pusht_standard` |
| MimicGen stack_d0 | `python -m vera.eval.mimicgen` | 100 seeded test starts | `mimicgen_task` |
| Allegro cube rotation | `python -m vera.eval.allegro` | the env seeds given with `--seeds` | `allegro_goal` |

## Running the benchmarks

Start the server for the task as described in the [README](../README.md), then point the client
at it with `--server HOST:PORT`. Every client takes `--out FILE.jsonl` (the episode file),
`--repeats N` (episodes per start, default 1) and `--seed-base S` (default 0).

### PushT

```bash
python -m vera.server.start_vera_server --embodiment pusht --port 8820
python -m vera.eval.pusht --server 127.0.0.1:8820 --out pusht_test.jsonl
```

Each episode resets the env to a stored start state and runs up to `--horizon` env steps
(default 300). The env ends an episode early only when goal coverage exceeds 0.95, the
strictest PushT rule, so every PushT rule is read from the same rollouts. `--starts` picks
`test` (default), `development` or `paper`; `--rule` picks the rule of the printed summary
(every rule that fits in the horizon is recorded); `--video-dir` saves rollout videos.

### MimicGen stack_d0

```bash
python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset /path/to/stack_d0.hdf5 --out mimicgen_test.jsonl
```

`--dataset` is the MimicGen `stack_d0.hdf5` release file; it sets up the environment and its
observations, and its sha256 prefix is recorded. A seeded start loads a stored simulator state
into the environment's own model. The env then takes `context_frames - 1` steps with a zero
action (20 for the released planner, which uses 21 context frames); these steps fill the
planner's context and do not count against the horizon (`--horizon`, default 700 policy steps).

Starting from dataset demonstrations is a separate option:

```bash
python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset /path/to/stack_d0.hdf5 \
    --demos demo_0,demo_1,demo_2 --out mimicgen_demos.jsonl
```

With `--demos`, the first `context_frames - 1` recorded states of each demonstration are
replayed into the planner's context and the policy acts from the demonstration's state
`context_frames - 1`, that is after 20 steps of the demonstrator for the released planner.
This is how the released walkthrough notebook starts its episodes. These demonstrations may be
in the training data of the released planner and IDM.

Before the first episode the client sets `n_action_steps` on the server (`--n-action-steps`,
default 8, the server's default and the walkthrough's value), and sets the server's previous value back when it finishes or
stops with an error. The prompt (`--prompt`) defaults to the walkthrough's prompt.

### Allegro

```bash
python -m vera.eval.allegro --server 127.0.0.1:8001 --direction clockwise \
    --prompt TEXT --seeds FIRST:STOP --horizon STEPS --out allegro_cw.jsonl
```

The client runs the Allegro-Sim environment package in `allegro_env/`, which is installed with
`pip install -e ./allegro_env`, and uses the package's env config for the direction;
`--env-config` names another file. See [ALLEGRO.md](ALLEGRO.md). Each start is an env seed from
`--seeds` (`FIRST:STOP` runs the seeds FIRST to STOP - 1), from which the env draws the cube's
start and goal. There are no shipped Allegro start sets. Clockwise and counterclockwise are
separate runs. `--prompt` is required, since a server keeps the last prompt it was sent; pass the
one that matches the direction. `--horizon` has no default.

## Success rules

A rule reads the per-step trace of one episode, the task's metric after each env step (step 1
is the state after the first action). An episode counts as a success from the first step that
passes the test.

| Rule | Success |
|---|---|
| `pusht_standard` | goal coverage > 0.95 within 300 steps, the success test of gym-pusht. The report adds the mean over episodes of the highest coverage within 300 steps. |
| `pusht_paper_v1` | goal coverage >= 0.738 within 200 steps. The env normalizes its reward by 0.82, `reward = min(coverage / 0.82, 1)`, and the paper's PushT number counted an episode as a success when the highest reward reached 0.9, which is coverage >= 0.9 x 0.82 = 0.738. |
| `mimicgen_task` | the env's own success test (`_check_success()`: cube A is more than 4 cm above the table, touches cube B and is not held by the gripper) at any step within the horizon. |
| `allegro_goal` | the env's `has_reached_goal` at the first termination of the episode. Rows also keep whether the episode ended at the goal, at the horizon or with the cube out of bounds. |

A rule with a step window longer than `--horizon` cannot be decided and is not recorded; with
`--horizon 200`, PushT episodes record `pusht_paper_v1` only.

## Start splits

PushT and MimicGen each have a development set and a test set of seeded starts. They are fixed
files in `vera/eval/data`, checked against `vera/eval/data/SHA256SUMS` every time they are loaded.

- PushT (`pusht_starts.json`). Development is seeds 100000-100049 and test is seeds
  100050-100149 of the env's seeded reset (gym-pusht draws the start from
  `np.random.RandomState(seed)`). The state after the reset is stored and evaluation resets
  with `reset_to_state`. A start whose coverage was already at least 0.738 would have been
  replaced by the next unused seed from 100150 up; none was. As in gym-pusht's own seeded
  resets, in a few starts the T overlaps the pusher or a wall, and the physics pushes it out in
  the first steps. The `paper` set holds the 16 start states of the `paper_v1` preset.
- MimicGen stack_d0 (`mimicgen_stack_starts.json`). Development is seeds 200000-200049 and
  test is seeds 200050-200149: `np.random.seed(seed)`, then `env.reset()` with the dataset's
  env arguments, so the task's own sampler places the cubes. The full simulator state is
  stored. A start that already counted as a success would have been replaced by the next
  unused seed from 200150 up; none was. `model_sha` is a sha256 prefix of the model XML on the
  machine that made the file; the XML itself is not stored, since it holds that machine's
  asset paths, and resets use the environment's own model.

`vera.eval.starts` holds the generators. With the original data and the same package versions
they rebuild the shipped files; `model_sha` changes with the location of the installed packages:

```bash
python -m vera.eval.starts pusht /path/to/pusht_cchi_v7_replay.zarr pusht_starts.json
python -m vera.eval.starts mimicgen /path/to/stack_d0.hdf5 mimicgen_stack_starts.json
```

## Sampler seeds and determinism

Each episode sends a sampler seed with its reset, `seed_base + 1000 * start_index + repeat`,
and the server seeds `random`, `numpy` and `torch` with it before the episode. An episode run
again with the same seed draws the same sampling noise. Start the server with
`--deterministic` to also make cuDNN and torch use deterministic algorithms, which is slower;
without it, GPU kernels can still make two runs of the same episode differ slightly.

## The paper's PushT protocol: `--preset paper_v1`

How the preset's 16 start states were chosen is in
[PUSHT_REPRODUCTION.md](PUSHT_REPRODUCTION.md#the-16-start-states). Success under the preset means
at least 73.8% overlap with the goal within 200 steps.

The preset runs each of the 16 states 10 times (160 episodes) and summarizes with
`pusht_paper_v1`. It needs a server started with the recipe of
[PUSHT_REPRODUCTION.md](PUSHT_REPRODUCTION.md):

```bash
export VERA_PUSHT_N_ACTION_STEPS=3
python -m vera.server.start_vera_server --embodiment pusht --port 8820 --sample-steps 70
python -m vera.eval.pusht --server 127.0.0.1:8820 --preset paper_v1 --out pusht_paper_v1.jsonl
```

The client stops if the server does not report the settings of that recipe: 70 sample steps, 3
executed steps and 3 planned steps per replan, `motion_plan_scale` 30, `action_scale` 8, `lam` 5,
`clip_du` 10000 and `smoothing` 0.
`--starts`, `--rule` and `--repeats` cannot be changed under the preset; run without
`--preset` to vary them.

Differences from the previously released driver for this protocol
(`examples/pusht_reproduce_headless.py`):

- The server's sampler is seeded per episode; the driver left it unseeded. The preset
  reproduces the protocol, not any earlier run's individual episodes.
- The env ends an episode at coverage > 0.95 instead of 0.82. A rollout is the same up to the
  step where coverage first exceeds 0.82, so the `pusht_paper_v1` outcome does not change.
- The driver compared the reward `clip(coverage / 0.82, 0, 1)`, rounded to float32, with 0.9,
  which puts its threshold at a coverage of about 0.738000005; `pusht_paper_v1` compares the
  coverage with 0.738. An episode whose peak coverage lies between the two counts as a success
  only under `pusht_paper_v1`.
- Episodes run 300 steps by default, so that `pusht_standard` is recorded on the same episodes;
  `pusht_paper_v1` reads only the first 200 steps. `--horizon 200` stops at 200 steps.
- Rows store the raw coverage at every step; the driver logged a coverage capped at 0.82.

There is no MimicGen or Allegro preset. `--demos` keeps the released walkthrough's way of starting
MimicGen episodes.

## Episode files

Each line of an episode file is one episode with:

- `schema_version`; `git_commit` and `git_dirty` of the evaluating checkout (null outside a git
  checkout);
- `config` and `config_hash`: the task, split, horizon, seed base, recorded rules, client
  settings and the server metadata;
- `server`: the server's planner, IDM, the tracker it built, sample steps, executed steps per
  plan, planned steps per replan (`action_chunk_horizon`), context frames, the planner's
  guidance scales (`lang_guidance`, `hist_guidance`), the plan scale (`motion_plan_scale`), the
  control views, the solve's `lam`, `action_scale`, `clip_du`, `smoothing` and
  `weight_flow_thresh`, TeaCache, the static-context annealer, `--deterministic`, and whether a
  request has turned on flow compensation or the adaptive translation gain. These include every
  builder setting of [ACTION_PATH.md](ACTION_PATH.md) that an environment variable sets, such as
  `VERA_PUSHT_LAM` or `VERA_MOTION_PLAN_SCALE`;
- `split`, `start_id`, `start_index`, `repeat`, `sampler_seed`;
- `metric` and `trace`: the per-step metric (PushT goal coverage, MimicGen success test; Allegro
  rows have no trace);
- `outcomes`: `{"success", "first_step"}` for every recorded rule;
- `steps` and `seconds`;
- Allegro rows also have `env_seed`, `end_reason`, `start`, `goal`, `goal_threshold` and
  `rgb_renderer` (the renderer of the policy's views, see [ALLEGRO.md](ALLEGRO.md)), and their
  client settings name the env config file and the start of its sha256; rows of runs with
  `--video-dir` have `video_dir`.

Values that an earlier client set through the server's `configure` endpoint or with the
per-request `prompt`, `lang_guidance` and `hist_guidance` fields stay on the server. Of these,
the rows record the settings of the `server` list above and the prompt the evaluation itself
sends. Settings that only the MimicGen and DROID policies take through `configure` (the
gripper gate, the column masks and view weights of the solve) are not recorded, so start a new
server for each configuration you report.

An existing file is resumed only by a run with the same configuration hash, and its finished
(start, repeat) pairs are skipped. A run with any other configuration stops and asks for
another file. `--repeats` is not part of the configuration, so a file can be extended with
more repeats.

## Reports

```bash
python -m vera.eval.report pusht_test.jsonl [--rule NAME]
```

Each rule is printed as `k of n (p% ± se)`, where se is the binomial standard error
`sqrt(p (1 - p) / n)`, next to a Wilson 95% interval, which stays informative at 0 of n.
Episodes on the same start are not independent; when a file has several episodes per start,
the report adds a 95% interval from resampling starts (10,000 resamples with a fixed seed) and
a per-start table.

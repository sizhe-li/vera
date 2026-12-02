# Release notes

## This release

### Package layout

- Networks are in `vera.models`, training tasks, experiments, data modules and losses in
  `vera.training`, the WAN planning pipelines in `vera.planning`, the point trackers in `vera.tracking`
  and the evaluation tools in `vera.eval`.
- Importing `vera` installs aliases, so module paths of the previous layout (`vera.idm`,
  `vera.video_model`, `vera.experiments`, `vera.policy.world_models`, ...) resolve to the same module
  objects, and class paths pickled in existing checkpoints load. `vera.enable_legacy_ckpt_loading()`
  also resolves class paths from the codebase's earlier package name. Modules that were removed rather
  than moved have no alias: `vera.utils.flow`, `vera.env_runner.iiwa_runner`,
  `vera.env_runner.env_wrappers.iiwa_wrapper` and `vera.server.server_utils` (see Fixes), and the
  modules listed under Removed modules.
- The task and model registries are lazy, so a missing optional dependency of one model family no longer
  blocks the others.
- Serving and checkpoint loading no longer import the Lightning training tasks: the WAN planners run
  through inference runtimes in `vera.models.wan`, and the IDMs are built by
  `vera.models.inverse_dynamics.loading` with the same state-dict keys. Batch preparation, training
  window sampling and training noise (`prepare_embeds`, `add_training_noise`) are methods of the
  training tasks `WanTextToVideo` and `WanImageToVideo`, not of the inference runtimes.
- `vera.utils.video` is folded into `vera.utils`: `write_numpy_to_mp4` and `numpy_to_mp4_bytes` are in
  `vera.utils.video_utils`, `extract_flow_decoder_vae_state_dict` is in `vera.utils.ckpt_utils`, and the
  WAN tasks use `is_rank_zero` from `vera.utils.distributed_utils`, which reads the rank
  each time it is checked; the copy in `vera.utils.video` fixed it when the module was imported.
  `vera.utils.video.*` and `vera.video_model.utils.*` are aliases of the `vera.utils` modules for this
  release. The unused checkpoint helpers of the previous `vera.video_model.utils.ckpt_utils`
  (`resolve_load_dir`, `consolidate_sharded_checkpoint`, `strip_optimizer_states` and
  `download_latest_checkpoint`) are removed.
- The training tasks share one Lightning base class, `vera.training.base.BaseLightningAlgo`. The IDM,
  Jacobian and DFoT tasks use its subclass `vera.training.base.BasePytorchAlgo`, and the WAN tasks use
  `vera.training.tasks.wan.base.BasePytorchAlgo`
  (`vera.video_model.algorithms.common.base_pytorch_algo` in the previous layout). `log_video` takes an
  optional `caption` and `step` in every task and accepts bfloat16 videos.
- `MotionPolicy` is split into mixins (model loading, multi-view helpers, diagnostics); the Jacobian
  solver is in `vera.controller.jacobian`.
- `RemotePolicy`, the policy the evaluation clients run inside the env runners, is in
  `vera.eval.remote_policy`; `vera.controller.run_mimicgen_eval` still exports it. The track drawing
  helper is in `vera.tracking.track_drawing` (previously `vera.utils.alltracker_utils`), the Drake camera
  scenario and MimicGen playback helpers are next to their runners in `vera.env_runner`, and the WAN
  training panels are in `vera.training.tasks.wan.flow_panels`
  (`vera.video_model.algorithms.wan.utils.vis_utils`). The old module paths are aliases.
- The live viewer is the package `vera.server.vis` (frame rendering, `VisHub`, the HTTP server, and the
  dashboard page as a package file); `vera.server.vis_server` still exports `VisHub` and
  `start_vis_server`. The Allegro runner's Blender re-render client is in
  `vera.env_runner.allegro_blender`.
- The policy server runs in one process on one GPU. The multi-GPU FSDP inference path is removed:
  `WanPipeline` no longer shards the WAN model when `torch.distributed` is initialized, and
  `MotionPolicy` no longer has a worker-rank mode that skipped the IDM. Nothing in the repository
  started those worker processes.
- The MimicGen, DROID and Allegro server builders read the WAN planner config and build the planner,
  IDM and controller configs through `vera.server.builder_utils`; each builder keeps its own defaults.
- Packaged configurations and optional checkouts such as AllTracker are found through
  `vera.utils.paths` (`VERA_<NAME>_ROOT` or a `paths.json` settings file) instead of paths relative to
  the source tree.
- Four environment variables are renamed: `OKTO_FORCE_TMPDIR_FOR_WANDB`, `OKTO_TORCH_SHARING_STRATEGY`,
  `OKTO_FAIL_ON_COLLATE_ERROR` and `OKTO_PYTHON_CMDLINE` are now `VERA_FORCE_TMPDIR_FOR_WANDB`,
  `VERA_TORCH_SHARING_STRATEGY`, `VERA_FAIL_ON_COLLATE_ERROR` and `VERA_PYTHON_CMDLINE`. In this
  release the old names are still read when the new name is not set. The fallback checkpoint cache is
  now `~/.cache/vera/checkpoints`, so checkpoints in the previous cache folder are downloaded again,
  and the temporary folder that `VERA_FORCE_TMPDIR_FOR_WANDB` sets up is named `vera_tmp_<job id>`.

### Removed modules

148 of the 333 modules of the previous layout were removed rather than moved: the four named under
Package layout and the ones below. Their old paths no longer resolve; the other 185 resolve through
`vera.compat`. Each entry below says why the modules were removed.

- WAN: the upstream config tables (`vera.models.wan.configs`), the sequence-parallel helpers
  (`vera.models.wan.distributed`), the prompt extender with its Qwen-VL helper, and
  `vera.models.wan.utils.utils`. The WAN runtime builds the model from its yaml and `config.json`.
- `vera.models.components.layers`, small MLP and CNN layers (previously
  `vera.video_model.algorithms.common.models`).
- `vera.models.dfot.diffusion.feature_diffusion`.
- Older copies of helpers that are kept elsewhere: `vera.utils.jacobian`, `vera.utils.wandb`,
  `vera.utils.logging` (use `vera.utils.print_utils`) and `vera.utils.geometry_utils`. The
  `wandb_utils` and `print_utils` copies in `vera.video_model.utils` are also gone, but their old
  paths lead to the `vera.utils` modules of the same names. These have the same functions, except
  `OfflineWandbLogger`, which is removed from `vera.utils.wandb_utils` (see the Slurm launcher below).
- `vera.video_model.utils.tf_utils`, `detector_utils` and `gemini_utils`.
- `vera.utils.camera_utils`, `file_utils`, `numerics`, `pixel_aligned_features`, `pos_encoding` and
  `convention`. `vera.utils.geometry` keeps the world-to-camera projection helpers;
  `deprecated_project` is renamed `project_camera_points`, and `denormalize_intrinsics` moved there
  from `vera.utils.convention`.
- `vera.datasets.action` and `vera.datasets.sources`, whose cache settings had no effect.
- The two `BaseAlgo` modules, `vera.idm.common.base_algo` and
  `vera.video_model.algorithms.common.base_algo`, which nothing subclassed, and the data modules `val_data_module`, `resumable_data_module` and `utils` of
  `vera.training.data_modules` (`vera.experiments.data_modules.*`). The experiments use
  `BaseDataModule`, as before.
- `vera.env_runner.real_world.video_recorder`.
- `vera.env_runner.robomimic_runner`, the robomimic runner with its image wrapper and test policies.
  The MimicGen runner, which evaluates the released Panda-Sim planner, does not use it; its results
  wrapper is now in `vera.env_runner.results`.
- The CogVideoX models and training tasks (`vera.video_model.algorithms.cogvideo` in the previous
  layout). No recipe, registry entry or released checkpoint used them.
- The image and video VAEs with their trainers and losses (`vera.idm.vae` in the previous layout), and
  the latent video-action DFoT task with its experiment (`vera.idm.dfot.dfot_video_action_latent` and
  `vera.experiments.video_action_latent`). No recipe could select them, and no released checkpoint is
  a VAE.
- The video metrics package (`vera.idm.common.metrics` in the previous layout): FVD, FID, LPIPS, FVMD,
  Inception Score and the VBench dimensions, with the AMT, RAFT, IFRNet, PIPs++, I3D, CLIP, DINO,
  MUSIQ and LAION models they loaded. No training task or script used it. It held the only
  non-commercial AMT code and needed `pyiqa`, which was never a declared dependency; the `openai-clip`
  dependency is removed with it.
- The DFoT tasks `dfot_motion_policy` (flow only) and `dfot_motion_jacobian_joint`, with the
  `joint_motion_jacobian_learning` experiment (`vera.idm.dfot.dfot_motion_policy`,
  `vera.idm.dfot.dfot_motion_jacobian_joint` and `vera.experiments.joint_motion_jacobian_learning` in
  the previous layout). No recipe or released checkpoint used them; the PushT planner is
  `dfot_motion_policy_joint`. A run config that names one of the two removed tasks no longer loads.
  `MotionPolicy` now needs a joint planner (`dfot_motion_policy_joint`, `wan_t2v` or `wan_i2v`), and
  its flow-only planning path, which only `dfot_motion_policy` used, is removed.
- The DiT and U-ViT backbones of the DFoT planner (`vera.idm.dfot.backbones.dit` and
  `vera.idm.dfot.backbones.u_vit` in the previous layout), the EDM2 Fourier noise embedding, and the
  helpers only they used: `vera.idm.dfot.backbones.modules.normalization` (RMSNorm),
  `vera.idm.dfot.backbones.modules.zero_module`, and the N-d rotary and patch embeddings in
  `vera.models.dfot.backbones.modules.embeddings`. The released PushT planner uses the 3D U-Net
  backbone (`u_net3d`), and its run config does not turn on the Fourier embedding. A backbone other
  than `u_net3d`, or `use_fourier_noise_embedding: true`, now stops with an error. This was all of
  the non-commercial (CC BY-NC 4.0 and CC BY-NC-SA 4.0) code in the repository, and the DiT, MAE,
  EDM2, Llama 2 and timm notices and licence texts are removed with it.
- The direct IDMs `idm_transformer` and `pure_transformer_dino_action`, models and training tasks
  (`vera.idm.inverse_dynamics.idm_transformer`, `vera.idm.inverse_dynamics.pure_transformer_dino_action`
  and their `models` modules in the previous layout). No recipe or released checkpoint used them.
  `pure_transformer_action`, the small CPU test model, stays, and
  `DynamicsModel.sample_action` no longer takes `view_ids`, which only `idm_transformer` read.
- The pooled-action PushT IDM: the recipes `config_dpt_vggt_pooled_action_{image,rgb_flow,flow}_pusht`,
  their model configs, and the `dpt_vggt_pooled_action` model and training task
  (`vera.idm.inverse_dynamics.dpt_vggt_pooled_action` and
  `vera.idm.inverse_dynamics.models.dpt_vggt_pooled_action_model` in the previous layout). No
  released checkpoint used them.
- The PushT inverse-diffusion IDM (`vera.idm.inverse_dynamics.pusht_inverse_diffusion` in the
  previous layout) is removed. No recipe or released checkpoint used it.
- The Slurm launcher: `vera.main.run_slurm`, `vera.utils.cluster_utils` (also
  `vera.video_model.utils.cluster_utils`), `vera.utils.slurm_requeue`, the `cluster` entry of
  `config.yaml`, and `OfflineWandbLogger`, the W&B logger that synced offline runs through
  `wandb-osh`, which is no longer a dependency. The repository ships no cluster config, so
  `vera.main` always runs in the current process. `+requeue=<run id>` still resumes the named W&B run
  when it has a checkpoint.
- `examples/flatten_pusht_videos.py`, which read folders that are not released, and the template README
  files of the old packages. The notes on the latent Jacobian losses are now next to their code, in
  `vera/training/tasks/inverse_dynamics/jacobian/LATENT_JACOBIAN_LOSSES.md`.

Some unused names were also removed from modules that stay:

- `vera.datasets.core.flow_codec` (`vera.utils.droid_packed_format` in the previous layout):
  `DEFAULT_FLOW_CODEC`, `DEFAULT_MOTION_CODEC`, `DEFAULT_FLOW_SPATIAL_DOWNSAMPLE`,
  `PackedMotionTrackChunkMeta`, `bytes_from_np_uint8`, `motion_track_entry_key` and
  `iter_index_manifest_entries`.
- `vera.datasets.core.packed.packed_entry_key`, which is the same as
  `vera.datasets.core.flow_codec.trajectory_entry_key`. The packed reader now takes all its entry keys
  from `flow_codec`.
- `_pose_to_matrix` and `_matrix_to_twist` in `vera.datasets.base` and `vera.datasets.core.actions`;
  use `pose_to_matrix` and `matrix_to_twist` from `vera.datasets.core.actions`.
- `render_one_episode_to_memory` and `MimicGenPlaybackWrapper` in the MimicGen playback helpers, which
  now keep only what `build_initial_state` needs.
- `vera.tracking.visualization` (`vera.utils.alltracker` in the previous layout) keeps `meshgrid2d`,
  `gridcloud2d` and `ColorMap2d`; the other AllTracker helpers in it were not used, and the module no
  longer imports scikit-learn and matplotlib when it is loaded.
- `WIRE_CONTRACT_VERSION` in `vera.server.start_server_droid` and `vera.server.start_server_allegro`,
  which nothing read.
- `TYPE_HOOKS` and `separate_multiple_defaults` in `vera.utils.config.tools`, which nothing used.
- `flatten_time_view_dim` in the DFoT task modules (`b t v ... -> (b v) t ...`) is renamed
  `flatten_batch_view_dim`, so it no longer shares a name with the helper that also flattens time.
  Both now live in `vera.training.tensor_formatting`.

### Fixes

- **Install.** torch 2.6 or 2.7 (CUDA 12.8 wheels for Blackwell GPUs), torchvision to match,
  `diffusers==0.35.2`, `transformers<5` and `huggingface-hub<1.0`, which resolve together. zarr is
  pinned to `3.0.0a5` on Python 3.10, the only zarr 3 build available there. MimicGen and VGGT are
  pinned to git commits. robomimic 0.5.0 is not on PyPI and pins old diffusers, transformers and
  huggingface-hub releases, so it is installed separately without its dependencies (README). The unused
  `deepspeed` and `pytorchvideo` dependencies are removed. Wheels now include the Hydra configs, the
  AllTracker colour map and the evaluation start sets.
- **Dependencies.** Packages that no code imports are removed: timm, roma, plotly, easydict, requests,
  transforms3d, pandas, scikit-learn, pyzmq, pytorch-lightning (the code imports `lightning`),
  pyyaml (omegaconf requires it) and proglog (moviepy requires it), as is the `setuptools<81` pin,
  which nothing needs any more. Packages that both stages import are listed once, in the core
  dependencies: wandb, moviepy and imageio (which `wandb.Video` needs), mediapy, zarr, opencv-python
  and scipy. The `video` extra adds ftfy and rotary-embedding-torch, which the WAN tokenizer and the
  DFoT U-Net import. The `idm` extra adds lightning and transformers, which the IDM training tasks and
  the DPT IDMs import. h5py moves to the `eval` extra. `constraints.txt` pins the tested versions
  (docs/GETTING_STARTED.md).
- **PushT planner import.** With the pinned torchmetrics 1.4.0.post0 the video metrics imported LPIPS
  internals from a module that does not define them, so no DFoT algorithm could be imported and the
  PushT server stopped with `KeyError: ... 'dfot_motion_policy_joint'`. The DFoT tasks no longer
  import the video metrics, which are removed (see Removed modules).
- **Sampler seeding.** The first release seeded only the client; the planner sampled on the server with
  an unseeded generator, so repeated runs gave different numbers. The client's reset message now
  carries an optional `sampler_seed`, and the server seeds Python, NumPy and PyTorch with it. The server
  flag `--deterministic` also turns on deterministic cuDNN and PyTorch kernels.
- **Server metadata.** The server reports the planner, the IDM, the tracker it actually built
  (`tracker_built`), the sampling steps, the executed and planned steps per plan, the context frames,
  the planner's guidance scales, the plan scale, the control views, the solve's `lam`, `action_scale`,
  `clip_du`, `smoothing` and `weight_flow_thresh`, TeaCache, the static-context annealer,
  `--deterministic`, and the flow compensation and adaptive translation gain once a
  request turns them on. Evaluation rows record all of these, so runs that differ in a builder
  setting such as `VERA_PUSHT_LAM` have different configuration hashes. `--preset paper_v1` checks
  the PushT recipe's values of these settings. In the first release the MimicGen server logged `tracker=cotracker`
  while the WAN pipeline always built AllTracker, and the IDM label could name a W&B run id. The robot
  client of the first release (`vera.controller`, used by `run_controller` with the robot and replay
  backends) cannot read this release's handshake: it stops with a `TypeError` on the first key it
  does not know. Update it together with the server. This release's client logs handshake keys it
  does not know and ignores them.
- **Tracker.** The WAN pipeline now builds the tracker named in its configuration. The MimicGen server
  therefore builds CoTracker, its configured tracker, where the first release built AllTracker, so
  MimicGen results of the two releases are not directly comparable. Tracker changes made through the DROID
  server's `configure` endpoint now also reach the planner's tracker. The tracker is built when the server
  starts, so a missing AllTracker checkout, or no network access to download CoTracker, stops the server
  at startup.
- **Allegro-Sim success.** The first-release runner counted every finished episode as a success,
  including time-outs and episodes in which the cube left the workspace. Success is now the
  environment's `has_reached_goal`, latched at the episode's first termination, and time-outs and
  out-of-bounds endings are reported separately (`end_reason`).
- **DFoT training.** Training with `config_pusht_dfot_planner` stopped at the first training step: the
  task reads its profiling settings from the algorithm config, which had none. The settings moved from
  `experiment.profiling`, which nothing read, to `algorithm.profiling`, and a config without them uses
  the defaults (profiling off).
- **FlashAttention 3.** Importing the training experiments, which every `vera.main` run does, switched
  off FlashAttention 3 in the WAN attention for the whole process. Only the WAN video training
  experiment (`video_generation`) does so now, when it is built; `VERA_ENABLE_FA3=1` still keeps it on.
- **Checkpoint downloads.** `vera.main` with `load=<run id>` or `resume=<run id>` saved the W&B
  checkpoint in an `outputs/downloaded` folder one level above the repository. It now saves it in
  `<repo>/outputs/downloaded`, as the docs say. When that folder is not writable, the checkpoint goes
  to the user cache `$XDG_CACHE_HOME/vera/checkpoints` (by default `~/.cache/vera/checkpoints`), and
  the run now loads it from there; before, the run looked for it in the repository folder. A W&B run with no committed model
  checkpoint now stops with an error that says so.
- **W&B network check.** Every `vera.main` run that logged to W&B first opened a connection to
  `api.wandb.ai`, and logged no model checkpoints to W&B when that failed. The run now opens no
  connection of its own: offline runs log no model checkpoints, and online runs use `wandb.log_model`
  (default `all`).
- **W&B entity.** An online run, or a run that loads a W&B checkpoint, with the entity left at the
  placeholder `your-wandb-entity` failed inside wandb. It now stops at once and asks for
  `wandb.entity`. Runs with `wandb.mode` set to `offline`, `dryrun` or `disabled` that load no W&B
  checkpoint need no entity.
- **Command-line shortcuts.** `algorithm/backbone=<name>` read the backbone yaml from a path relative
  to the current folder, so it failed when `vera.main` was run from the repository root; it now reads
  it from the packaged configurations. The per-dataset files of an `@shortcut` are now picked for the
  dataset of the `--config-name` recipe; before, they always followed the dataset of `config.yaml`.
- **Server defaults.** Without `--algo-config`, the MimicGen and DROID servers read the planner
  config of the hosted folders, `<repo>/vera-ckpts/mimicgen-wan-1.3b/algo_config.yaml` and
  `<repo>/vera-ckpts/wan-droid-14b/algo_config.yaml`; before, they pointed at placeholder paths.
  Relative checkpoint paths in a planner config are read against the config's own folder, or against
  the current folder when the file is there, instead of a placeholder data folder, so the
  `DEFAULT_FLOW_PLANNER_DATA_ROOT` constants are gone. When the local IDM checkpoint is missing, the
  two servers now stop with an error that names the variable to set; they load an IDM from W&B only
  when `--dynamics-run-id` (or `VERA_DYNAMICS_RUN_ID` for MimicGen) names a run. DROID debug dumps go
  to `./outputs/droid_debug_dumps` by default, `MotionPolicyCfg.debug_dump_dir` defaults to None (no
  dumps until a folder is set), and MimicGen and DROID dumps are labelled with the planner config's file
  name, or with its folder name, such as `mimicgen-wan-1.3b`, when the file is a checkpoint's
  `algo_config.yaml`.
- **Allegro server.** The server's control views and the views it advertises are the simulated
  hand's three cameras, `camera_0`, `camera_1` and `camera_2`, which the runner sends; before, they
  were twelve camera names, so `VERA_ALLEGRO_CONTROL_VIEWS` had to be set. The server has no default
  planner config or IDM run any more: `--algo-config` is required, and so is `--dynamics-run-id`
  unless `VERA_ALLEGRO_DYNAMICS_CKPT` points at a local IDM checkpoint with its `config.yaml`, as
  the MimicGen and DROID servers allow.
- **Example client port.** `vera.server.example_client` now connects to port 8800 by default, the
  port of the DROID server commands in DROID_SERVING.md; before, it used 8765.
- **Robot controller cameras.** `run_controller --backend robot` gave the robot backend no camera
  reader, so no camera frames reached the server. It now passes the reader named by
  `--camera-reader module:function`, by default `vera.controller.droid_camera_reader:camera_reader`;
  set your camera serials in that module or pass your own reader. The module was renamed to
  `droid_camera_reader`, and its previous path still resolves.
- **Message encoding.** Numpy scalars from an openpi-client based client, which tags them
  `__npgeneric__`, reached the server as raw maps. The server's codec,
  `vera.server.protocol._msgpack_numpy`, now reads that tag as well as `__npscalar__`, the tag the
  first release wrote, and writes numpy scalars with `__npgeneric__`, as openpi-client does. A client
  of the first release reads numpy scalars in this release's replies as raw maps, so update it
  together with the server. `vera.server.example_client` now uses the same codec, and the second
  codec it used, `vera.server.server_utils`, is removed.
- **Run summaries.** `format_run_results` showed a fixed list of metrics, so the MimicGen summary left
  out the success flag `env_successes`. The runners now share one
  `RunResults` in `vera.env_runner.results`, which shows every metric in the results dict (videos,
  per-step traces and the final step's raw state are left out). The MimicGen and Allegro runner
  modules still export `format_run_results` and `RunResults`.
- **Runner logging and observation spaces.** The PushT, MimicGen and Allegro runners no longer
  print a line per control step by default; pass `log_step_debug=True` to see them. The PushT image
  wrapper declares its `state` observation as float32, the type it returns, and the MimicGen image
  wrapper declares its low-dimensional observations unbounded instead of in [-1, 1], a range the
  end-effector position leaves. gymnasium's `check_env` now passes on both wrappers.
- **Dataset sources.** `build_dataset` picks the arguments for a dataset's source by the source's
  class. Before, it called each source with one set of arguments after another until none raised a
  `TypeError`, so a `TypeError` from inside a source was hidden behind the next attempt.
- **Video samples.** The WAN video datasets (tiled layout) no longer return a second `[0, 1]` copy of
  the frames (`rgb`) with `frame_indices` and `episode_id` next to `videos`. The WAN tasks never read
  them, and the copy doubled the image memory of each batch. `video_frame_indices` and `video_path`
  are unchanged.
- **MimicGen success.** `MimicgenRunner` no longer has the relaxed stack-three success test
  (`relaxed_stack_three_success`, on by default), which checked a third cube and so never applied
  to the two-block `stack_d0` task. Its results no longer include `relaxed_successes`, and the run's
  `config.json` no longer includes `relaxed_success_per_demo`. `vera.eval.mimicgen` already turned
  the test off, so its results do not change.
- **MimicGen evaluation settings.** `vera.eval.mimicgen` sets `n_action_steps` on the server for its
  run and now sets the server's previous value back when it finishes or stops with an error; before,
  its value stayed on the server for every later client.
- **MimicGen executed steps per plan.** The MimicGen server's default (`VERA_N_ACTION_STEPS`) is now 8,
  the value the notebook and `vera.eval.mimicgen` use; it was 10.
- **Skipped mixture samples.** `MixtureDataset` still skips a sample that fails to load, and now counts
  the skipped samples per subset. It prints the counts every `skip_log_every` draws (1000 by default)
  once a sample was skipped, and again when a new pass over the mixture starts.
- **Removed** `vera/utils/flow.py` and the IIWA runner and wrapper, which nothing in the release
  uses; unused planner hooks; and debug-session logging and emoji in code and log messages.

### Evaluation defaults

`vera.eval` (see [EVALUATION.md](EVALUATION.md)) evaluates PushT, MimicGen and Allegro-Sim with:

- fixed seeded start states, in development and test sets, for PushT and MimicGen; Allegro-Sim runs
  the environment seeds given with `--seeds`;
- named success rules, for PushT the standard gym-pusht rule (`pusht_standard`) and the paper's rule
  (`pusht_paper_v1`);
- a sampler seed per episode, `seed_base + 1000 * start_index + repeat`;
- one JSON line per episode with the server metadata, and resuming only into a file with the same
  configuration;
- reports as `k of n (p% ± se)` with a Wilson interval.

The paper's PushT protocol is available as `--preset paper_v1` (start set `paper`). `--demos` keeps the
released walkthrough's MimicGen starts.

### Allegro-Sim

- New: the Allegro-Sim environment in `allegro_env/`, a package of its own that is installed with
  `pip install -e ./allegro_env`: the simulated hand and cube behind a Gymnasium interface, the scene
  with its three cameras, one env config per turn direction, and its tests. Its README lists the
  contents. The package is released under the MIT License (`allegro_env/LICENSE`).
- `vera.eval.allegro` and the Allegro runner use that package without further settings: the runner
  loads the package's modules by name when it is built and takes the package's env config for each
  turn direction. `VERA_ALLEGRO_ENV_MODULES`, `VERA_ALLEGRO_ENV_CONFIGS`, the `AllegroRunnerCfg`
  fields `env_modules` and `env_configs`, and `--env-config` name others.
  [ALLEGRO.md](ALLEGRO.md) describes the installation, the task and the evaluation.
- `tests/test_allegro_end_to_end.py` runs the runner and the evaluation client against the real
  environment, with a policy that returns zero joint deltas. It is skipped unless the environment
  package is installed and a display can be opened.
- No Allegro IDM and no Allegro-only planner checkpoint is hosted. `omni-wan` was trained with
  Allegro-Sim video, but there is no hosted IDM to pair it with.

### Configurations

- New: `algorithm/wan_decoder.yaml` selects the WAN flow decoder task (`WanDecoder`), which had no
  registry entry or config before and could not be started from `vera.main`.
- Renamed: the recipe `config_jacobian_mimicgen_vggt_v3_taskbalanced` is
  `config_mimicgen_vggt_jacobian`, and the model configs `algorithm/model/droid_vggt_jacobian` and
  `algorithm/model/pusht` are `algorithm/model/vggt_jacobian` and `algorithm/model/pusht_dpt`. Pass the
  new names to `--config-name` and `algorithm/model=`; the composed configs are unchanged.
- The PushT IDM recipe `config_pusht_vggt_fusion_jacobian` now writes its runs to Hydra's default run
  folder, `outputs/<date>/<time>` under the folder `vera.main` is started from; before, it wrote to a
  folder under `${VERA_DATA_PREFIX}/datasets/jacobian/wandb_runs/`. Pass `hydra.run.dir=<folder>` to choose another.
- The `combined_4env` subsets read `allegro_sim`, `allegro_real`, `mimicgen` and `droid` under
  `${oc.env:VERA_DATA_PREFIX}`, like the other datasets. The `allegro_sim`, `mimicgen` and `droid` subsets
  name their CSV in that folder, with the same file names as before, and `allegro_real` takes the
  first `allegro_real*.csv` in its folder; the Allegro and MimicGen sources now read a
  relative `metadata_path` under `data_root`, as the DROID source already did.
- `algorithm/wan_t2v` and `algorithm/wan_i2v` read the Wan2.1 base weights from
  `VERA_WAN_CKPT_ROOT` (T2V 1.3B) and `VERA_WAN14B_CKPT_ROOT` (I2V 14B), by default
  `./vera-ckpts/Wan2.1-T2V-1.3B` and `./vera-ckpts/Wan2.1-I2V-14B-480P`. `wan_i2v` fine-tunes from
  the checkpoint file named by `VERA_WAN_TUNED_CKPT`, which has no default; training stops with an
  error when it is unset, unless `algorithm.model.require_tuned_ckpt=false` starts it from the
  Wan2.1 I2V base weights.
- Removed keys that no code read: `dataset_type`, `sample_mode`, `env_name`, `metadata_cache_mode`,
  `force_rebuild`, `perf_log_every_n_samples`, `save_dir` and `load_motion_tracks` in the dataset
  configs, `max_text_tokens`, `logging.loss_freq`, `training_context_latents` and
  `validation_vis_context_latents` in the WAN algorithm configs, `replacement`, `vae`,
  `tasks.interpolation` and the `logging` keys `metrics`, `metrics_batch_size`, `n_metrics_frames`,
  `raw_dir` and `sanity_generation` in `algorithm/dfot_motion_policy_joint.yaml`, and the
  `optional validation_dataset` and `optional dataset_experiment` entries of `config.yaml`, whose folders
  do not exist. Run configs that still carry these keys load as before.
- `config_mimicgen_vggt_jacobian` and `config_wan_combined_4env` no longer add fixed tags, such as a
  hardware tag, to their W&B runs.
- `iiwa` is no longer a dataset name: the dataset registry, the source frame rates, the experiment
  classes and the Jacobian colour map no longer list it. No IIWA data or checkpoint is released.
- The Jacobian colour map `vera.utils.jacobian_utils.JACOBIAN_COLORMAP` keeps only the robots of the
  released datasets and checkpoints: `pusher`, `eef_gripper`, `panda`, `allegro` and `drake_allegro`.
- `algorithm/image_jacobian.yaml` names the AdamW betas `optimizer.beta`, the field the task reads; the
  value is the task default, so training is unchanged.

### Documentation and examples

- New: [GETTING_STARTED.md](GETTING_STARTED.md), [EVALUATION.md](EVALUATION.md),
  [ALLEGRO.md](ALLEGRO.md), [ACTION_PATH.md](ACTION_PATH.md) (every heuristic in the action path) and
  [MIMICGEN_REPRODUCTION.md](MIMICGEN_REPRODUCTION.md).
- [PUSHT_REPRODUCTION.md](PUSHT_REPRODUCTION.md) now says how the paper's 16 start states were chosen,
  gives both success rules and the seeding, and corrects the statement that the PushT recipe needs the
  MegaFlow tracker.
- [DATA_GENERATION.md](DATA_GENERATION.md) has an erratum: in `pusht-packed`, RGB frame `t` shows replay
  state `t+1`.
- NOTICE lists every vendored component with its licence, marks the non-commercial and unconfirmed
  parts, and `LICENSES/` holds the licence texts.
- LICENSE now also carries the two research-template credit paragraphs, which the licences of the
  research template, DFoT and Diffusion Forcing ask to keep in both `README.md` and `LICENSE`.
- The PushT viewer describes the paper's start states plainly and names both shipped reruns. The three
  example notebooks were run again with this release's code. Their saved outputs show one start state,
  one demonstration and DROID seed 11; the MimicGen outputs come from the default IDM
  `idm-mimicgen-285ouq1q` with CoTracker.
- Removed `examples/sbatch_pusht_reproduce.sh`, a Slurm job script.
- Removed `examples/pusht_reproduce_headless.py` and the command line of
  `vera/controller/run_mimicgen_eval.py`; `python -m vera.eval.pusht --preset paper_v1` and
  `python -m vera.eval.mimicgen --demos` replace them. `python -m vera.controller.run_mimicgen_eval`
  now stops with a message that names `vera.eval.mimicgen`.
- Removed `vera/configurations/dataset/FLOW_NORMALIZATION_STATS.md`, which gave commands of the earlier
  codebase for datasets that are not released. `vera/configurations/README.md` now describes the
  shipped recipes.

## Known differences from the paper

1. **PushT start states and success rule.** How the paper's 16 PushT start states were chosen is in
   [PUSHT_REPRODUCTION.md](PUSHT_REPRODUCTION.md#the-16-start-states). Success there means at
   least 73.8% overlap with the goal within 200 steps. The paper describes this as the
   standard PushT criterion and says the evaluation uses fresh initializations; the standard gym-pusht
   rule requires more than 95% overlap, with a limit of 300 steps.
2. **PushT reruns.** The paper reports 148 of 160 episodes. The two reruns in `examples/results/` gave
   144 and 143 of 160 with the released checkpoints. The planner's sampler was not seeded in any of
   these runs.
3. **MimicGen starts.** The released walkthrough notebook and `--demos` start each episode from a
   recorded demonstration and replay its first 20 frames as the planner's context, so the policy acts
   from frame 20; the default `--starts test` uses seeded starts. For the paper's 94.0, the model card
   points to `stack_d0` and the `mimicgen-wan-1.3b` planner
   ([MIMICGEN_REPRODUCTION.md](MIMICGEN_REPRODUCTION.md)).
4. **Planners.** The PushT planner is a small video diffusion model (about 2.4M parameters, 3D U-Net
   backbone) trained from scratch with the DFoT code, not a pretrained Wan model. The model card
   points to a Wan2.1 1.3B model (`mimicgen-wan-1.3b`) as the Panda-Sim planner. The paper says that
   all main-result planners start from pretrained video checkpoints and that the 14B model is used
   for the main experiments.
5. **Motion estimator.** The paper says the flow is extracted at inference with the motion estimator
   used in training. The released DROID IDM and `idm-mimicgen-285ouq1q` were trained on MegaFlow flow,
   while the DROID server defaults to AllTracker, the MimicGen server builds CoTracker (the first-release
   MimicGen server always built AllTracker), and the PushT pipeline uses the flow its planner predicts.
6. **IDMs.** The paper's experiments section describes the J-IDM as initialized from VGGT, and its
   PushT data section names only the 206 demonstrations. The released PushT IDM is a DPT head on a
   DINOv2-small backbone, trained on 18,685 PushT episodes from the DINO-WM dataset, which replays
   expert trajectories with added noise.
7. **Uncertainties in Table 1.** The paper does not define ±. The success-rate values are consistent
   with a binomial standard error over episodes, with n = 160 for PushT and an unknown n for Panda-Sim
   and Allegro-Sim; the task-progress ± is not a binomial standard error. Repeats from
   the same start state are not independent, so a standard error over episodes understates the
   uncertainty.
8. **Training data.** In the released `pusht-packed`, frames are one step ahead of the stored states and
   actions ([DATA_GENERATION.md](DATA_GENERATION.md)).

"""Module boundaries of the package layout and compatibility with the previous layout."""
import ast
import importlib
import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import vera
from vera.compat.imports import _LegacyFinder

PREVIOUS_MODULES = Path(__file__).parent / "fixtures" / "previous_layout_modules.txt"
# Removed rather than moved: an unused copy of another project's visualization code,
# the IIWA runner and wrapper, which are not part of this repository, and the unused
# modules listed in docs/RELEASE_NOTES.md.
REMOVED_MODULES = {
    "vera.utils.flow",
    "vera.env_runner.iiwa_runner",
    "vera.env_runner.env_wrappers.iiwa_wrapper",
    "vera.datasets.action",
    "vera.datasets.action.loaders",
    "vera.datasets.action.loaders.action_loader",
    "vera.datasets.action.loaders.cache_io_helper",
    "vera.datasets.sources",
    "vera.env_runner.real_world.video_recorder",
    "vera.env_runner.robomimic_runner",
    "vera.experiments.data_modules.resumable_data_module",
    "vera.experiments.data_modules.utils",
    "vera.experiments.data_modules.val_data_module",
    "vera.idm.common.base_algo",
    "vera.idm.dfot.backbones.modules.normalization",
    "vera.idm.dfot.backbones.modules.zero_module",
    "vera.idm.dfot.diffusion.feature_diffusion",
    "vera.server.server_utils",
    "vera.utils.camera_utils",
    "vera.utils.cluster_utils",
    "vera.utils.convention",
    "vera.utils.file_utils",
    "vera.utils.geometry_utils",
    "vera.utils.jacobian",
    "vera.utils.logging",
    "vera.utils.numerics",
    "vera.utils.pixel_aligned_features",
    "vera.utils.pos_encoding",
    "vera.utils.slurm_requeue",
    "vera.utils.wandb",
    "vera.video_model.algorithms.cogvideo",
    "vera.video_model.algorithms.cogvideo.cogvideox_i2v",
    "vera.video_model.algorithms.cogvideo.cogvideox_vae",
    "vera.video_model.algorithms.cogvideo.pos_embed",
    "vera.video_model.algorithms.cogvideo.t5",
    "vera.video_model.algorithms.cogvideo.text_encoder",
    "vera.video_model.algorithms.cogvideo.text_encoder.text_encoder",
    "vera.video_model.algorithms.common.base_algo",
    "vera.video_model.algorithms.common.models",
    "vera.video_model.algorithms.common.models.cnn",
    "vera.video_model.algorithms.common.models.mlp",
    "vera.video_model.algorithms.wan.configs",
    "vera.video_model.algorithms.wan.configs.shared_config",
    "vera.video_model.algorithms.wan.configs.wan_i2v_14B",
    "vera.video_model.algorithms.wan.configs.wan_t2v_14B",
    "vera.video_model.algorithms.wan.configs.wan_t2v_1_3B",
    "vera.video_model.algorithms.wan.distributed",
    "vera.video_model.algorithms.wan.distributed.fsdp",
    "vera.video_model.algorithms.wan.distributed.xdit_context_parallel",
    "vera.video_model.algorithms.wan.utils.prompt_extend",
    "vera.video_model.algorithms.wan.utils.qwen_vl_utils",
    "vera.video_model.algorithms.wan.utils.utils",
    "vera.video_model.utils.cluster_utils",
    "vera.video_model.utils.detector_utils",
    "vera.video_model.utils.gemini_utils",
    "vera.video_model.utils.tf_utils",
    "vera.experiments.video_action_latent",
    "vera.idm.dfot.dfot_video_action_latent",
    "vera.experiments.joint_motion_jacobian_learning",
    "vera.idm.dfot.dfot_motion_jacobian_joint",
    "vera.idm.dfot.dfot_motion_policy",
    "vera.idm.inverse_dynamics.dpt_vggt_pooled_action",
    "vera.idm.inverse_dynamics.idm_transformer",
    "vera.idm.inverse_dynamics.models.dpt_vggt_pooled_action_model",
    "vera.idm.inverse_dynamics.models.idm_transformer_model",
    "vera.idm.inverse_dynamics.models.pure_transformer_dino_action_model",
    "vera.idm.inverse_dynamics.pure_transformer_dino_action",
    "vera.idm.inverse_dynamics.pusht_inverse_diffusion",
}
# Removed packages: every module under these prefixes is removed.
REMOVED_PACKAGES = {
    "vera.idm.common.metrics",
    "vera.idm.dfot.backbones.dit",
    "vera.idm.dfot.backbones.u_vit",
    "vera.idm.vae",
}


def _is_removed(module):
    return module in REMOVED_MODULES or any(
        module == package or module.startswith(package + ".") for package in REMOVED_PACKAGES
    )


@pytest.mark.parametrize(
    "old,new,attribute",
    [
        ("vera.idm.jacobian.models.base", "vera.models.inverse_dynamics.jacobian.base", "BaseModelCfg"),
        (
            "vera.idm.inverse_dynamics.models.pure_transformer_action_model",
            "vera.models.inverse_dynamics.direct.pure_transformer_action_model",
            "PureTransformerActionModel",
        ),
        (
            "vera.idm.common.pure_transformer",
            "vera.models.components.backbones.pure_transformer",
            "PureTransformerBackbone",
        ),
        ("vera.idm.registry", "vera.training.registry", "ALGO_REGISTRY"),
        ("vera.policy.world_models.tracker_backends", "vera.tracking.tracker_backends", None),
        ("vera.video_model.link.wan_pipeline", "vera.planning.wan_pipeline", "WanPipeline"),
        ("vera.utils.droid_packed_format", "vera.datasets.core.flow_codec", None),
        ("vera.utils.alltracker_utils", "vera.tracking.track_drawing", "draw_pts_gpu"),
        (
            "vera.utils.drake_scenario_utils",
            "vera.env_runner.drake_scenario_utils",
            "maybe_make_scaled_camera_scenario",
        ),
        ("vera.utils.mimicgen_playback_utils", "vera.env_runner.mimicgen_playback_utils", "build_initial_state"),
        ("vera.video_model.algorithms.wan.utils.vis_utils", "vera.training.tasks.wan.flow_panels", "pad_temporal"),
        ("vera.models.wan.utils.vis_utils", "vera.training.tasks.wan.flow_panels", "pad_temporal"),
        ("vera.training.callbacks.profiling", "vera.training.profiling", "ProfilingHooks"),
        (
            "vera.training.diagnostics.tensor_formatting",
            "vera.training.tensor_formatting",
            "flow_to_image_with_denom",
        ),
        ("vera.video_model.algorithms.common.base_pytorch_algo", "vera.training.tasks.wan.base", "BasePytorchAlgo"),
        ("vera.training.backends.wan.base_pytorch_algo", "vera.training.tasks.wan.base", "BasePytorchAlgo"),
        ("vera.video_model.utils.video_utils", "vera.utils.video_utils", "write_numpy_to_mp4"),
        ("vera.video_model.utils.distributed_utils", "vera.utils.distributed_utils", "is_rank_zero"),
        (
            "vera.video_model.utils.ckpt_utils",
            "vera.utils.ckpt_utils",
            "extract_flow_decoder_vae_state_dict",
        ),
        ("vera.video_model.utils.print_utils", "vera.utils.print_utils", "cyan"),
        ("vera.utils.video.video_utils", "vera.utils.video_utils", "write_numpy_to_mp4"),
    ],
)
def test_old_import_and_pickle_globals_resolve_to_canonical_object(old, new, attribute):
    canonical = importlib.import_module(new)
    alias = importlib.import_module(old)
    assert alias is canonical
    assert canonical.__spec__.name == new
    if attribute:
        expected = getattr(canonical, attribute)
        historical_global = f"c{old}\n{attribute}\n.".encode()
        assert pickle.loads(historical_global) is expected


def test_every_previous_module_has_a_target():
    finder = _LegacyFinder()
    missing = []
    for old in PREVIOUS_MODULES.read_text().split():
        if _is_removed(old):
            continue
        target = finder.target_for(old) or old
        if importlib.util.find_spec(target) is None:
            missing.append(f"{old} -> {target}")
    assert not missing, "\n".join(missing)


def test_okto_checkpoint_namespace_is_explicit_and_identity_preserving():
    vera.enable_legacy_ckpt_loading()
    old = importlib.import_module("okto.algorithms.jacobian.models.base")
    canonical = importlib.import_module("vera.models.inverse_dynamics.jacobian.base")
    assert old is canonical


def test_registry_discovery_imports_no_task_or_optional_model():
    code = """
import sys
from vera.training.registry import list_algorithms
from vera.models.inverse_dynamics.jacobian.registry import list_models
assert {"image_jacobian", "pure_transformer_action", "wan_t2v"} <= set(list_algorithms())
assert {"pure_transformer_jacobian", "dpt", "dpt_vggt_fusion"} <= set(list_models())
assert not any(n.startswith(("lightning", "pytorch_lightning", "vera.training.tasks.")) for n in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ.copy())


def test_registry_lazy_resolution_and_duplicate_checks(tmp_path, monkeypatch):
    from vera.utils.registry import Registry

    (tmp_path / "architecture_fake_plugin.py").write_text("class Impl: pass\nclass Config: pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = Registry("test", name_aliases={"old": "new"})
    registry.declare("new", "architecture_fake_plugin", "Impl", "Config")
    assert "architecture_fake_plugin" not in sys.modules
    assert registry.list() == ["new"]
    assert registry.get_impl("old").__name__ == "Impl"
    assert registry.get_cfg("new").__name__ == "Config"
    with pytest.raises(KeyError, match="already registered"):
        registry.register("new")(type("Duplicate", (), {}))
    with pytest.raises(KeyError, match="already declared"):
        registry.declare("new", "architecture_fake_plugin", "Different")
    with pytest.raises(KeyError, match="Available"):
        registry.get_impl("missing")


def _import_or_skip(module):
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith(("vera", "okto")):
            pytest.skip(f"optional dependency {exc.name} is not installed")
        raise


@pytest.mark.parametrize(
    "module,names",
    [
        ("vera.video_model.link.wan_pipeline", ["GenerationConfig", "VideoCondition", "WanPipeline"]),
        ("vera.video_model.utils.video_utils", ["write_numpy_to_mp4"]),
        ("vera.utils.video.video_utils", ["write_numpy_to_mp4"]),
        ("vera.utils.droid_packed_format", []),
        ("vera.datasets.core.pusht_zarr", ["_patch_zarr_v2_codec_bug"]),
        ("vera.server.protocol.websocket_policy_client", ["WebsocketClientPolicy"]),
        ("vera.controller.run_mimicgen_eval", ["RemotePolicy"]),
        ("vera.eval.remote_policy", ["RemotePolicy"]),
        ("vera.server.vis_server", ["VisHub", "start_vis_server"]),
        ("vera.server.vis", ["VisHub", "start_vis_server"]),
        ("vera.env_runner.allegro_runner", ["rerender_rgbs_in_blender"]),
        ("vera.env_runner.pusht_runner", ["PushTRunner", "PushtRunnerCfg"]),
        ("vera.env_runner.mimicgen_runner", ["MimicgenRunner", "MimicgenRunnerCfg", "format_run_results"]),
    ],
)
def test_example_imports_resolve(module, names):
    imported = _import_or_skip(module)
    for name in names:
        assert hasattr(imported, name), f"{module}.{name}"


def test_every_declared_algorithm_and_model_imports():
    from vera.models.inverse_dynamics.jacobian.registry import MODEL_REGISTRY
    from vera.training.registry import ALGO_REGISTRY

    for registry in (ALGO_REGISTRY, MODEL_REGISTRY):
        for name in registry.list():
            try:
                registry.get_impl(name)
            except ImportError as exc:
                missing = getattr(exc.__cause__, "name", None) or ""
                if missing and not missing.startswith("vera"):
                    continue
                raise


def test_models_do_not_depend_on_training_at_runtime():
    # Package re-exports of training classes stay lazy; numerical modules must
    # not import trainers. Type-only imports are permitted.
    failures = []
    root = Path(vera.__file__).parent
    for path in (root / "models").rglob("*.py"):
        tree = ast.parse(path.read_text())

        def visit(nodes):
            for node in nodes:
                if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                    continue
                imports = []
                if isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                for name in imports:
                    if name.startswith(("vera.training", "lightning", "pytorch_lightning")):
                        failures.append(f"{path.relative_to(root)}:{node.lineno}: {name}")
                visit(list(ast.iter_child_nodes(node)))

        visit(tree.body)
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    "recipe",
    [
        "config_pusht_vggt_fusion_jacobian",
        "config_mimicgen_vggt_jacobian",
        "config_wan_combined_4env",
        "config_pusht_dfot_planner",
        "config_pusht_dpt_jacobian",
    ],
)
def test_hydra_recipes_compose(recipe):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        cfg = compose(config_name=recipe)
    assert cfg.algorithm
    assert cfg.dataset
    assert cfg.experiment
    # A saved run config is read without Hydra, where ${hydra:...} does not resolve.
    assert "${hydra:" not in OmegaConf.to_yaml(cfg)

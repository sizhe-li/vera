"""Rerender Allegro observations on Blender render servers.

The environment's renderer (``AllegroRunnerCfg.blender_renderer``, given as "module:attribute")
draws recorded plant states. A step's cameras are spread over the configured servers; a camera
batch whose server fails is retried on the others, and a failed parallel fan-out is retried
sequentially.
"""

import atexit
import collections
import concurrent.futures
import importlib
import multiprocessing
import os
import socket
import threading
import urllib.parse
import warnings
from pathlib import Path
from typing import Any

import numpy as np

RenderObsKey = str | list[str]

_BLENDER_RERENDER_CACHE: dict[tuple[str, str, str], Any] = {}
_BLENDER_PROCESS_POOLS: dict[int, concurrent.futures.ProcessPoolExecutor] = {}
_BLENDER_PROCESS_POOLS_LOCK = threading.Lock()


def _color_image_key(camera_name: str) -> str:
    """Observation key of a camera's RGB image."""
    return f"color_image_{camera_name}"


def _renderer_class(spec: str) -> Any:
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"blender_renderer must be 'module:attribute', got {spec!r}")
    return getattr(importlib.import_module(module_name), attribute)


def _normalize_base_urls(
    *,
    base_url: str | None = None,
    base_urls: list[str] | None = None,
) -> list[str]:
    urls = [url for url in (base_urls or []) if str(url).strip()]
    if not urls and base_url:
        urls = [base_url]
    if not urls:
        raise ValueError("At least one Blender base URL is required.")
    return urls


def _check_blender_server_reachable(
    base_url: str,
    timeout_s: float = 3.0,
) -> None:
    address = urllib.parse.urlsplit(base_url)
    try:
        socket.create_connection(
            (address.hostname, address.port or 80), timeout=timeout_s
        ).close()
    except OSError as exc:
        raise RuntimeError(f"No Blender server is listening at {base_url}") from exc


def _camera_names_from_render_obs_key(
    render_obs_key: RenderObsKey,
    *,
    available_camera_names: list[str],
) -> list[str]:
    keys = [render_obs_key] if isinstance(render_obs_key, str) else list(render_obs_key)
    out: list[str] = []
    for key in keys:
        if key in available_camera_names:
            out.append(key)
            continue
        prefix = "color_image_"
        if key.startswith(prefix):
            camera_name = key[len(prefix) :]
            if camera_name in available_camera_names:
                out.append(camera_name)
                continue
        raise KeyError(
            f"Expected camera name or color image key for Blender rerender, got: {key}"
        )
    return out


def _get_blender_renderer(
    *,
    scenario_path: Path,
    base_url: str,
    renderer: str,
) -> Any:
    """The environment's renderer of recorded plant states (``renderer`` is "module:attribute").

    It is built as ``cls(scenario_path, base_url=base_url)``; ``camera_names`` lists the
    scenario's cameras and ``render(qv, time=..., camera_names=[...])`` returns an image per
    camera.
    """
    resolved_scenario_path = scenario_path.expanduser().resolve()
    cache_key = (str(resolved_scenario_path), base_url, renderer)
    if cache_key not in _BLENDER_RERENDER_CACHE:
        _BLENDER_RERENDER_CACHE[cache_key] = _renderer_class(renderer)(
            resolved_scenario_path, base_url=base_url
        )
    return _BLENDER_RERENDER_CACHE[cache_key]


def _rerender_camera_batch_on_url(
    *,
    obs: dict[str, Any],
    scenario_path: Path,
    renderer: str,
    base_url: str,
    camera_names: list[str],
) -> dict[str, np.ndarray]:
    _check_blender_server_reachable(base_url)
    scenario_renderer = _get_blender_renderer(
        scenario_path=scenario_path,
        base_url=base_url,
        renderer=renderer,
    )
    images = scenario_renderer.render(
        obs["qv"],
        time=obs.get("time"),
        camera_names=camera_names,
    )
    return {
        _color_image_key(camera_name): image
        for camera_name, image in images.items()
    }


def _candidate_blender_urls(
    *,
    urls: list[str],
    preferred_url: str,
) -> list[str]:
    ordered_urls = [preferred_url]
    ordered_urls.extend(url for url in urls if url != preferred_url)
    return ordered_urls


def _camera_batches_for_urls(
    *,
    requested_camera_names: list[str],
    urls: list[str],
    url_index: int,
) -> collections.OrderedDict[str, list[str]]:
    camera_batches_by_url: collections.OrderedDict[str, list[str]] = (
        collections.OrderedDict()
    )
    for camera_offset, camera_name in enumerate(requested_camera_names):
        assigned_url = urls[(url_index + camera_offset) % len(urls)]
        camera_batches_by_url.setdefault(assigned_url, []).append(camera_name)
    return camera_batches_by_url


def _rerender_camera_batch_with_failover(
    *,
    obs: dict[str, Any],
    scenario_path: Path,
    renderer: str,
    candidate_urls: list[str],
    camera_names: list[str],
) -> dict[str, np.ndarray]:
    render_errors: list[tuple[str, Exception]] = []
    for candidate_url in candidate_urls:
        try:
            return _rerender_camera_batch_on_url(
                obs=obs,
                scenario_path=scenario_path,
                renderer=renderer,
                base_url=candidate_url,
                camera_names=camera_names,
            )
        except Exception as exc:
            _BLENDER_RERENDER_CACHE.clear()
            render_errors.append((candidate_url, exc))
            if len(candidate_urls) > 1:
                warnings.warn(
                    "Blender rerender via "
                    f"{candidate_url} failed for cameras {camera_names}; "
                    "retrying on another server.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    tried_urls = [url for url, _ in render_errors]
    last_url, last_error = render_errors[-1]
    raise RuntimeError(
        "Blender RGB rerender failed after trying "
        f"{tried_urls} for cameras {camera_names}. "
        f"Last failing URL: {last_url}."
    ) from last_error


def _rerender_camera_batch_with_failover_subprocess(
    *,
    obs: dict[str, Any],
    scenario_path: str,
    renderer: str,
    candidate_urls: list[str],
    camera_names: list[str],
) -> dict[str, np.ndarray]:
    return _rerender_camera_batch_with_failover(
        obs=obs,
        scenario_path=Path(scenario_path),
        renderer=renderer,
        candidate_urls=candidate_urls,
        camera_names=camera_names,
    )


def _rerender_camera_batches_sequentially(
    *,
    obs: dict[str, Any],
    scenario_path: Path,
    renderer: str,
    camera_batches_by_url: collections.OrderedDict[str, list[str]],
    urls: list[str],
) -> dict[str, np.ndarray]:
    rerendered_images: dict[str, np.ndarray] = {}
    for assigned_url, assigned_camera_names in camera_batches_by_url.items():
        rerendered_images.update(
            _rerender_camera_batch_with_failover(
                obs=obs,
                scenario_path=scenario_path,
                renderer=renderer,
                candidate_urls=_candidate_blender_urls(
                    urls=urls,
                    preferred_url=assigned_url,
                ),
                camera_names=assigned_camera_names,
            )
        )
    return rerendered_images


def _multiview_parallel_backend() -> str:
    backend = os.environ.get("ALLEGRO_BLENDER_MULTIVIEW_BACKEND", "process")
    normalized = backend.strip().lower()
    if normalized not in {"process", "thread", "sequential"}:
        warnings.warn(
            "Unknown ALLEGRO_BLENDER_MULTIVIEW_BACKEND="
            f"{backend!r}; falling back to 'process'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "process"
    return normalized


def _get_blender_process_pool(
    worker_count: int,
) -> concurrent.futures.ProcessPoolExecutor:
    with _BLENDER_PROCESS_POOLS_LOCK:
        pool = _BLENDER_PROCESS_POOLS.get(worker_count)
        if pool is None:
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=multiprocessing.get_context("spawn"),
            )
            _BLENDER_PROCESS_POOLS[worker_count] = pool
        return pool


def _shutdown_blender_process_pools() -> None:
    with _BLENDER_PROCESS_POOLS_LOCK:
        pools = list(_BLENDER_PROCESS_POOLS.values())
        _BLENDER_PROCESS_POOLS.clear()
    for pool in pools:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_blender_process_pools)


def rerender_rgbs_in_blender(
    obs: dict[str, Any],
    *,
    render_obs_key: RenderObsKey,
    scenario_path: Path,
    renderer: str,
    base_url: str | None = None,
    base_urls: list[str] | None = None,
    camera_names: list[str] | None = None,
    url_index: int = 0,
) -> dict[str, Any]:
    urls = _normalize_base_urls(base_url=base_url, base_urls=base_urls)
    resolved_base_url = urls[url_index % len(urls)]
    _check_blender_server_reachable(resolved_base_url)
    scenario_renderer = _get_blender_renderer(
        scenario_path=scenario_path,
        base_url=resolved_base_url,
        renderer=renderer,
    )
    requested_camera_names = (
        camera_names
        if camera_names is not None
        else _camera_names_from_render_obs_key(
            render_obs_key,
            available_camera_names=scenario_renderer.camera_names,
        )
    )

    rerendered_obs = dict(obs)
    if len(urls) == 1 or len(requested_camera_names) <= 1:
        rerendered_obs.update(
            _rerender_camera_batch_with_failover(
                obs=obs,
                scenario_path=scenario_path,
                renderer=renderer,
                candidate_urls=_candidate_blender_urls(
                    urls=urls,
                    preferred_url=resolved_base_url,
                ),
                camera_names=requested_camera_names,
            )
        )
        return rerendered_obs

    camera_batches_by_url = _camera_batches_for_urls(
        requested_camera_names=requested_camera_names,
        urls=urls,
        url_index=url_index,
    )
    worker_count = min(len(camera_batches_by_url), len(requested_camera_names))
    parallel_backend = _multiview_parallel_backend()
    if parallel_backend == "sequential":
        rerendered_obs.update(
            _rerender_camera_batches_sequentially(
                obs=obs,
                scenario_path=scenario_path,
                renderer=renderer,
                camera_batches_by_url=camera_batches_by_url,
                urls=urls,
            )
        )
        return rerendered_obs
    try:
        if parallel_backend == "thread":
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=worker_count
            ) as pool:
                future_to_url = {
                    pool.submit(
                        _rerender_camera_batch_with_failover,
                        obs=obs,
                        scenario_path=scenario_path,
                        renderer=renderer,
                        candidate_urls=_candidate_blender_urls(
                            urls=urls,
                            preferred_url=assigned_url,
                        ),
                        camera_names=assigned_camera_names,
                    ): assigned_url
                    for assigned_url, assigned_camera_names in camera_batches_by_url.items()
                }
                for future in concurrent.futures.as_completed(future_to_url):
                    rerendered_obs.update(future.result())
        else:
            pool = _get_blender_process_pool(worker_count)
            future_to_url = {
                pool.submit(
                    _rerender_camera_batch_with_failover_subprocess,
                    obs=obs,
                    scenario_path=str(scenario_path),
                    renderer=renderer,
                    candidate_urls=_candidate_blender_urls(
                        urls=urls,
                        preferred_url=assigned_url,
                    ),
                    camera_names=assigned_camera_names,
                ): assigned_url
                for assigned_url, assigned_camera_names in camera_batches_by_url.items()
            }
            for future in concurrent.futures.as_completed(future_to_url):
                rerendered_obs.update(future.result())
    except Exception as exc:
        # GPU-backed drake-blender can intermittently fail when multiple render
        # requests race at the same time. Clear the cached rerender bundles and
        # retry the same fanout sequentially instead of aborting the notebook.
        _BLENDER_RERENDER_CACHE.clear()
        warnings.warn(
            "Parallel multiview Blender rerender "
            f"(backend={parallel_backend}) failed; retrying sequentially. "
            f"Original error: {exc!r}",
            RuntimeWarning,
            stacklevel=2,
        )
        rerendered_obs.update(
            _rerender_camera_batches_sequentially(
                obs=obs,
                scenario_path=scenario_path,
                renderer=renderer,
                camera_batches_by_url=camera_batches_by_url,
                urls=urls,
            )
        )
    return rerendered_obs

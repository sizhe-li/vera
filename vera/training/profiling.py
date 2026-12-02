"""torch.profiler windows driven by the training loop, configured by cfg.profiling."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT


@dataclass
class ProfilingCfg:
    enable: bool = False
    step_unit: Literal["optimizer", "batch"] = "optimizer"
    start_after_k_steps: Optional[int] = None
    every_k_steps: Optional[int] = None
    max_windows: int = 1
    warmup: int = 10
    active: int = 4
    wait: Optional[int] = None
    skip_first: int = 0
    with_stack: bool = True
    record_shapes: bool = False
    profile_memory: bool = False
    export_to_chrome: bool = True
    trace_dir: str = "profiles"
    filename_prefix: str = "fit"


class ProfilingHooks:
    @property
    def _profiling_cfg(self):
        """cfg.profiling, or the ProfilingCfg defaults for a config without that key."""
        profiling_cfg = getattr(self.cfg, "profiling", None)
        return ProfilingCfg() if profiling_cfg is None else profiling_cfg

    def _get_profiling_start_step(self) -> Optional[int]:
        profiling_cfg = self._profiling_cfg
        if profiling_cfg.start_after_k_steps is not None:
            return int(profiling_cfg.start_after_k_steps)
        if profiling_cfg.every_k_steps is not None:
            return int(profiling_cfg.every_k_steps)
        if profiling_cfg.wait is not None:
            return int(profiling_cfg.wait) + int(profiling_cfg.skip_first)
        return None

    def _get_trace_root(self) -> pathlib.Path:
        log_dir = getattr(self.trainer, "log_dir", None) or getattr(
            self.trainer, "default_root_dir", "."
        )
        trace_root = pathlib.Path(str(log_dir)) / str(self._profiling_cfg.trace_dir)
        trace_root.mkdir(parents=True, exist_ok=True)
        return trace_root

    def _get_trace_name(self, window_index: int) -> str:
        rank = int(getattr(self, "global_rank", 0))
        world_size = int(getattr(self.trainer, "world_size", 1))
        prefix = str(self._profiling_cfg.filename_prefix)
        return f"{prefix}-rank{rank:02d}-of{world_size:02d}-window{window_index:02d}"

    def on_trace_ready(self, prof: torch.profiler.profile) -> None:
        if not self._profiling_cfg.export_to_chrome:
            return
        handler = torch.profiler.tensorboard_trace_handler(
            str(self._get_trace_root()),
            worker_name=self._get_trace_name(self._profiling_current_window_index),
            use_gzip=False,
        )
        handler(prof)

    def _build_profiler(self) -> torch.profiler.profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        return torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=0,
                warmup=int(self._profiling_cfg.warmup),
                active=int(self._profiling_cfg.active),
                repeat=1,
            ),
            on_trace_ready=self.on_trace_ready,
            profile_memory=bool(self._profiling_cfg.profile_memory),
            with_stack=bool(self._profiling_cfg.with_stack),
            record_shapes=bool(self._profiling_cfg.record_shapes),
        )

    def _reset_profiling_state(self) -> None:
        self._profiler = None
        self._profiling_step_count = 0
        self._profiling_windows_started = 0
        self._profiling_window_active = False
        self._profiling_window_steps = 0
        self._profiling_current_window_index = 0
        self._profiling_state = "idle"

    def _profiling_is_enabled(self) -> bool:
        profiling_cfg = self._profiling_cfg
        if not profiling_cfg.enable:
            return False
        return int(profiling_cfg.active) > 0 and int(profiling_cfg.max_windows) > 0

    def _should_open_profile_window(self) -> bool:
        if not self._profiling_is_enabled():
            return False
        if self._profiling_window_active or self._profiler is not None:
            return False
        if self._profiling_state == "done":
            return False

        max_windows = int(self._profiling_cfg.max_windows)
        if max_windows > 0 and self._profiling_windows_started >= max_windows:
            self._profiling_state = "done"
            return False

        start_step = self._get_profiling_start_step()
        current_step = self._profiling_step_count
        if start_step is None:
            start_step = 0
        if current_step < start_step:
            return False

        every_k_steps = self._profiling_cfg.every_k_steps
        if every_k_steps is None:
            return self._profiling_windows_started == 0 and current_step == start_step

        period = int(every_k_steps)
        if period <= 0:
            return False
        return (current_step - start_step) % period == 0

    def _open_profile_window(self) -> None:
        if self._profiling_window_active:
            return
        self._profiling_windows_started += 1
        self._profiling_current_window_index = self._profiling_windows_started
        self._profiler = self._build_profiler()
        self._profiler.__enter__()
        self._profiling_window_active = True
        self._profiling_window_steps = 0
        self._profiling_state = "window_open"

    def _close_profile_window(self) -> None:
        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            self._profiler = None
        self._profiling_window_active = False
        self._profiling_window_steps = 0
        max_windows = int(self._profiling_cfg.max_windows)
        if max_windows > 0 and self._profiling_windows_started >= max_windows:
            self._profiling_state = "done"
        else:
            self._profiling_state = "idle"

    def _run_manual_profiler_step(self, step_unit: Literal["optimizer", "batch"]) -> None:
        if not self._profiling_is_enabled():
            return
        if self._profiling_cfg.step_unit != step_unit:
            return
        if self._should_open_profile_window():
            self._open_profile_window()

        if self._profiling_window_active and self._profiler is not None:
            self._profiler.step()
            self._profiling_window_steps += 1
            total_steps = int(self._profiling_cfg.warmup) + int(self._profiling_cfg.active)
            if self._profiling_window_steps >= total_steps:
                self._close_profile_window()

        self._profiling_step_count += 1

    def on_fit_start(self) -> None:
        super().on_fit_start()
        self._reset_profiling_state()

    def on_fit_end(self) -> None:
        self._close_profile_window()
        super().on_fit_end()

    def on_exception(self, exception: BaseException) -> None:
        self._close_profile_window()
        super().on_exception(exception)

    def on_train_batch_end(
        self,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._run_manual_profiler_step("batch")
        return super().on_train_batch_end(outputs, batch, batch_idx)

    def optimizer_step(self, *args: Any, **kwargs: Any) -> Any:
        out = super().optimizer_step(*args, **kwargs)
        self._run_manual_profiler_step("optimizer")
        return out

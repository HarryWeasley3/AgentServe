"""Opt-in P3.3 wall/thread-CPU spans for the existing Mini-SGLang path.

Default is OFF. ``stages`` measures scheduler/engine/trunk/FlashInfer plan;
``layers`` adds transformer layers; ``ops`` adds the twelve trunk calls per
layer. No GPU synchronisation or device-to-host read is introduced. Records
are buffered in memory and flushed by the worker's finally block or SIGTERM.
Nested spans overlap by construction and MUST NOT be summed as a decomposition.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import json
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

ENV_LEVEL = "AGENTSERVE_P33_PROFILE"
ENV_OUTPUT = "AGENTSERVE_P33_OUTPUT"
ENV_NVTX = "AGENTSERVE_P33_NVTX"
ENV_CONTROL = "AGENTSERVE_P33_CONTROL"
LEVELS = ("off", "stages", "layers", "ops")


def level_from_env(env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    level = source.get(ENV_LEVEL, "off").strip().lower()
    if level not in LEVELS:
        raise ValueError(f"unknown {ENV_LEVEL}={level!r}; choose {LEVELS}")
    return level


def batch_fields(batch: Any) -> dict[str, Any]:
    reqs = list(batch.reqs)
    return {
        "batch_seq": int(getattr(batch, "p2_batch_seq", -1)),
        "tokens": sum(int(req.extend_len) for req in reqs),
        "context": max((int(req.cached_len) for req in reqs), default=0),
        "phase": str(batch.phase),
    }


class SpanRecorder:
    """Numeric, scheduler-thread-confined spans; never inspects GPU tensors."""

    def __init__(self, output: str | None = None) -> None:
        self.output = output
        self.rows: list[dict[str, Any]] = []
        self.current: dict[str, Any] = {}
        self.forward_id = 0
        self._closed = False
        self._lock = threading.Lock()

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        wall_start = time.perf_counter_ns()
        cpu_start = time.thread_time_ns()
        try:
            yield
        finally:
            wall_end = time.perf_counter_ns()
            cpu_end = time.thread_time_ns()
            self.rows.append({
                **self.current,
                "name": name,
                "start_perf_ns": wall_start,
                "wall_ns": wall_end - wall_start,
                "thread_cpu_ns": cpu_end - cpu_start,
            })

    @contextmanager
    def forward(self, batch: Any) -> Iterator[None]:
        # Start before the Python metadata work; forward.dt remains the inner
        # original v02 probe boundary and is therefore still comparable.
        with self.span("p33.forward_outer_v02"):
            self.current = {**batch_fields(batch), "forward_id": self.forward_id}
            self.forward_id += 1
            yield

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if not self.output:
                return
            self._write()

    def _write(self) -> None:
        path = Path(self.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                # The scheduler owns the list. A diagnostic snapshot is made
                # between forwards (not concurrently with an append) by the
                # control-file hook, so this shallow copy is sufficient.
                json.dump({"rows": list(self.rows)}, handle, separators=(",", ":"))
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def snapshot(self) -> None:
        with self._lock:
            if not self._closed and self.output:
                self._write()


def install(scheduler: Any, recorder: SpanRecorder, *, level: str,
            with_nvtx: bool = False, control: str | None = None) -> dict[str, Any]:
    """Wrap bound methods without changing selection, stream order or results."""
    if level not in LEVELS[1:]:
        raise ValueError("install requires stages, layers or ops")
    import torch
    engine = scheduler.engine
    model = engine.model.model
    nvtx = torch.cuda.nvtx if with_nvtx else None
    control_path = Path(control) if control else None
    control_generation = 0
    control_counter = 0

    wrapped_methods: list[tuple[Any, str, Any]] = []

    def wrap(obj: Any, attr: str, name: str) -> None:
        original = getattr(obj, attr)
        wrapped_methods.append((obj, attr, original))
        def timed(*args: Any, **kwargs: Any) -> Any:
            with recorder.span(name):
                return original(*args, **kwargs)
        setattr(obj, attr, timed)

    original_forward = scheduler._forward
    wrapped_methods.append((scheduler, "_forward", original_forward))

    def forward(forward_input: Any) -> Any:
        nonlocal control_counter, control_generation
        batch = forward_input.batch
        if nvtx is None:
            with recorder.forward(batch):
                output = original_forward(forward_input)
        else:
            with nvtx.range(
                    f"p33.forward.seq={getattr(batch, 'p2_batch_seq', -1)}"
                    f".n={sum(req.extend_len for req in batch.reqs)}"):
                with recorder.forward(batch):
                    output = original_forward(forward_input)
        if control_path is not None:
            control_counter += 1
            if control_counter % 64 == 0 and control_path.exists():
                try:
                    requested = int(json.loads(
                        control_path.read_text(encoding="utf-8"))["flush_id"])
                except (OSError, ValueError, KeyError, TypeError):
                    requested = control_generation
                if requested > control_generation:
                    control_generation = requested
                    recorder.snapshot()
        return output
    scheduler._forward = forward

    # prepare_batch is outside v02's forward.dt but inside its schedule.dt.
    original_prepare = scheduler._prepare_batch
    wrapped_methods.append((scheduler, "_prepare_batch", original_prepare))
    def prepare(batch: Any) -> Any:
        old = recorder.current
        recorder.current = batch_fields(batch)
        try:
            with recorder.span("scheduler.prepare_batch"):
                return original_prepare(batch)
        finally:
            recorder.current = old
    scheduler._prepare_batch = prepare

    wrap(engine, "forward_batch", "engine_and_p1_finalize")
    wrap(model, "forward", "model_trunk")
    wrap(scheduler.decode_manager, "filter_reqs", "p1.filter_reqs")
    wrap(engine.attn_backend, "_initialize_metadata_once", "fi.initialize_and_wait")
    if level in ("layers", "ops"):
        for index, layer in enumerate(model.layers.op_list):
            wrap(layer, "forward", f"layer.{index:02d}")
    if level == "ops":
        wrap(model.embed_tokens, "forward", "op.embedding")
        wrap(model.norm, "forward", "op.final_norm")
        # Shared objects must only be wrapped once.  The layer id is already
        # an argument in both signatures, so no Python-side tensor read occurs.
        wrap(engine.kv_cache, "store_kv", "op.kv_store")
        wrap(engine.attn_backend, "forward", "op.fi_run")
        for index, layer in enumerate(model.layers.op_list):
            attn = layer.self_attn
            mlp = layer.mlp
            for obj, attr, name in (
                (layer.input_layernorm, "forward", "op.input_norm"),
                (attn.qkv_proj, "forward", "op.qkv"),
                (attn.q_norm, "forward_inplace", "op.q_norm"),
                (attn.k_norm, "forward_inplace", "op.k_norm"),
                (attn.rotary, "forward", "op.rope"),
                (attn.o_proj, "forward", "op.o_proj"),
                (layer.post_attention_layernorm, "forward", "op.post_norm"),
                (mlp.gate_up_proj, "forward", "op.gate_up"),
                (mlp, "act_fn", "op.silu"),
                (mlp.down_proj, "forward", "op.down"),
            ):
                wrap(obj, attr, f"{name}.{index:02d}")
    scheduler._p33_restore = wrapped_methods
    return {"level": level, "nvtx": with_nvtx, "pid": os.getpid(),
            "output": recorder.output, "num_layers": len(model.layers.op_list)}


def restore(scheduler: Any) -> None:
    """Undo wrappers installed by ``install``; used by benchmarking."""
    for obj, attr, original in reversed(getattr(scheduler, "_p33_restore", [])):
        setattr(obj, attr, original)
    scheduler._p33_restore = []


def install_from_env(scheduler: Any) -> SpanRecorder | None:
    level = level_from_env()
    if level == "off":
        return None
    recorder = SpanRecorder(os.environ.get(ENV_OUTPUT))
    facts = install(scheduler, recorder, level=level,
                    with_nvtx=os.environ.get(ENV_NVTX, "0") == "1",
                    control=os.environ.get(ENV_CONTROL))
    scheduler._p33_profile_facts = facts
    # P1Scheduler._forward consults this optional instance attribute.  The
    # default repository path does not set it and therefore executes the
    # original expression unchanged.
    scheduler._p33_recorder = recorder
    if recorder.output:
        from v02_probe import write_ready
        write_ready(str(recorder.output) + ".meta.json", **facts,
                    env_level=os.environ.get(ENV_LEVEL),
                    control=os.environ.get(ENV_CONTROL))
    atexit.register(recorder.close)
    # The experiment harness terminates its own process group with SIGTERM.
    # Flush before exiting; without this diagnostic-only handler Python would
    # not execute the worker's finally block and buffered spans would be lost.
    def flush_and_exit(signum: int, frame: Any) -> None:
        recorder.close()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, flush_and_exit)
    return recorder


__all__ = ["ENV_LEVEL", "ENV_NVTX", "ENV_OUTPUT", "LEVELS", "SpanRecorder",
           "batch_fields", "install", "install_from_env", "level_from_env",
           "restore"]

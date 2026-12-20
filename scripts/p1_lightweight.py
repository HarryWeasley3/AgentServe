"""P1: lightweight execution for pure intermediate chunked-prefill batches.

This module is a runtime patch installed only in the scheduler process when
``AGENTSERVE_P1_MODE`` is not ``off``.  The pinned Mini-SGLang checkout is not
edited; the original engine and scheduler remain the fallback for every batch
that is not a pure, greedy intermediate-prefill batch.

Modes:
- ``skip_sampling``: compute the trunk and LM head as before, but skip sampling,
  GPU-to-CPU token transfer, CUDA-event wait, and result post-processing.
- ``skip_output``: additionally call only the Qwen3 transformer trunk, skipping
  the LM head, sampling, copy, and wait.

Only batches where every request is a ``ChunkedReq`` (an unfinished prefill
chunk) and every request uses greedy sampling are eligible.  Non-greedy requests
fall back so their sampling RNG stream is not changed.  Final prefill chunks,
decode batches, mixed batches, Cuda-graph decode batches, and unsupported model
families also fall back to the original path.
"""

from __future__ import annotations

import os
from typing import Any, Callable

MODE_ENV = "AGENTSERVE_P1_MODE"
MODE_OFF = "off"
MODE_SKIP_SAMPLING = "skip_sampling"
MODE_SKIP_OUTPUT = "skip_output"
P1_MODES = (MODE_OFF, MODE_SKIP_SAMPLING, MODE_SKIP_OUTPUT)


def mode_from_env(env: dict[str, str] | None = None) -> str:
    """Read and validate the P1 mode from the environment."""
    source = os.environ if env is None else env
    mode = source.get(MODE_ENV, MODE_OFF).strip().lower()
    if mode not in P1_MODES:
        raise ValueError(f"未知 {MODE_ENV}={mode!r}，允许：{', '.join(P1_MODES)}")
    return mode


def skip_decision(
    batch: Any,
    mode: str,
    *,
    supports_hidden_only: bool,
    is_chunked: Callable[[Any], bool],
    overlap_scheduling: bool = True,
) -> tuple[bool, bool]:
    """Return (skip_result_handling, skip_lm_head) for a scheduled batch.

    The returned first flag means the caller may omit sampling, copy/event
    synchronization and result processing.  The second flag additionally asks
    the engine to run only the transformer trunk.  Greedy-only gating is
    deliberate: skipping a random sampler would consume a different RNG stream
    for a request whose intermediate sample is discarded.
    """
    if mode not in (MODE_SKIP_SAMPLING, MODE_SKIP_OUTPUT):
        return False, False
    if not overlap_scheduling:
        return False, False
    if not getattr(batch, "is_prefill", False):
        return False, False
    reqs = list(getattr(batch, "reqs", ()))
    if not reqs or not all(is_chunked(req) for req in reqs):
        return False, False
    if not all(
        getattr(getattr(req, "sampling_params", None), "is_greedy", False)
        for req in reqs
    ):
        return False, False
    if not supports_hidden_only:
        return False, False
    if mode == MODE_SKIP_OUTPUT:
        return True, True
    return True, False


_INSTALLED: Any = None


def install() -> Any:
    """Install the P1 Engine/Scheduler subclass pair and return the Scheduler."""
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED["scheduler"]

    from minisgl.engine import Engine as OriginalEngine
    from minisgl.engine import engine as engine_module
    from minisgl.env import ENV
    from minisgl.scheduler.prefill import ChunkedReq
    from minisgl.scheduler.scheduler import Scheduler
    import torch

    class P1Engine(OriginalEngine):
        @property
        def supports_hidden_only(self) -> bool:
            return (
                type(self.model).__name__ == "Qwen3ForCausalLM"
                and hasattr(self.model, "model")
                and hasattr(self.model, "lm_head")
            )

        def forward_batch(self, batch: Any, args: Any) -> Any:
            if not getattr(batch, "p1_skip_output", False):
                return super().forward_batch(batch, args)

            assert batch.is_prefill, "P1 only skips unfinished prefill batches"
            assert torch.cuda.current_stream() == self.stream
            with self.ctx.forward_batch(batch):
                if getattr(batch, "p1_skip_head", False):
                    # Qwen3's trunk performs embedding, all transformer layers,
                    # KV-cache writes and final norm.  Only the vocabulary
                    # projection (and downstream sampler/copy) is unnecessary.
                    self.model.model.forward(batch.input_ids)
                else:
                    # Ablation: keep the LM head, but stop before sampling and
                    # all result transfer.  The logits are intentionally dropped.
                    self.model.forward()

            # Preserve the exact state transition used by the original engine:
            # cached_len <- device_len, then device_len <- device_len + 1.
            # The scheduler stream must not release/reuse this batch's
            # metadata tensors while the engine stream is still reading them.
            # Record a GPU-only completion event; `_process_last_data` makes
            # the scheduler stream wait on it without blocking the CPU.
            done_event = torch.cuda.Event()
            done_event.record(self.stream)
            batch.p1_done_event = done_event
            for req in batch.reqs:
                req.complete_one()
            return None

    class P1Scheduler(Scheduler):
        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.p1_mode = mode_from_env()
            self.p1_overlap_scheduling = not bool(ENV.DISABLE_OVERLAP_SCHEDULING)

        def _schedule_next_batch(self) -> Any:
            forward_input = self._select_next_batch()
            if forward_input is not None:
                batch = forward_input.batch
                skip, skip_head = skip_decision(
                    batch,
                    self.p1_mode,
                    supports_hidden_only=bool(
                        getattr(self.engine, "supports_hidden_only", False)),
                    is_chunked=lambda req: isinstance(req, ChunkedReq),
                    overlap_scheduling=self.p1_overlap_scheduling,
                )
                if skip:
                    batch.p1_skip_output = True
                    batch.p1_skip_head = skip_head
            return forward_input

        def _select_next_batch(self) -> Any:
            # Keep the default prefill-first choice as a separate hook so a
            # scheduler policy can replace only selection while this class
            # still applies the P1 post-processing.
            return super()._schedule_next_batch()

        def _forward(self, forward_input: Any) -> Any:
            batch, sample_args, input_mapping, output_mapping = forward_input
            p33 = getattr(self, "_p33_recorder", None)
            if p33 is None:
                batch.input_ids = self.token_pool[input_mapping]
            else:
                with p33.span("p1.token_pool_input_index"):
                    batch.input_ids = self.token_pool[input_mapping]
            forward_output = self.engine.forward_batch(batch, sample_args)
            if not getattr(batch, "p1_skip_output", False):
                self.token_pool[output_mapping] = forward_output.next_tokens_gpu
            self.decode_manager.filter_reqs(batch.reqs)
            return forward_output

        def _process_last_data(self, last_data: Any) -> Any:
            if last_data is None:
                return super()._process_last_data(last_data)
            batch = last_data[0].batch
            if getattr(batch, "p1_skip_output", False):
                # Mirrors the original loop for an all-ChunkedReq batch: no
                # detokenize replies, no cache insert/free, and finished_reqs is
                # reset to the empty set for the next overlap iteration.
                done_event = getattr(batch, "p1_done_event", None)
                if done_event is None:
                    raise RuntimeError("P1 skipped batch has no completion event")
                self.stream.wait_event(done_event)
                self.finished_reqs = set()
                self.send_result([])
                return None
            return super()._process_last_data(last_data)

    # Scheduler.__init__ imports Engine from the package at construction time,
    # so patching both names routes it to the P1 engine while leaving every
    # other call path untouched.
    engine_module.Engine = P1Engine
    import minisgl.engine as engine_package

    engine_package.Engine = P1Engine
    _INSTALLED = {"engine": P1Engine, "scheduler": P1Scheduler}
    return P1Scheduler


__all__ = [
    "MODE_ENV",
    "MODE_OFF",
    "MODE_SKIP_SAMPLING",
    "MODE_SKIP_OUTPUT",
    "P1_MODES",
    "install",
    "mode_from_env",
    "skip_decision",
]

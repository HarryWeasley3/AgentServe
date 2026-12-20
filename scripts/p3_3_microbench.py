"""P3.3 controlled eager-trunk microbenchmark on one explicitly selected GPU.

This is a diagnostic path, not an overlap scheduler benchmark. It reuses the
real P1Engine, Qwen3 trunk, metadata preparation and FlashInfer plan. Every
iteration has a fresh request/cache handle and fixed shapes. ``drained`` waits
for prior work before CPU timing; ``queued`` deliberately leaves the selected
number of already-timed GPU batches in flight. Synchronisation occurs only at
these declared diagnostic boundaries, never in the scheduler hot path.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

from minisgl.core import Req, SamplingParams
from minisgl.engine.config import EngineConfig
from minisgl.kvcache.base import BaseCacheHandle
from minisgl.scheduler.scheduler import _make_input_tuple, _make_positions
from minisgl.scheduler.table import TableManager

import p1_lightweight
from p3_3_profile import SpanRecorder, batch_fields


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0}
    data = sorted(values)
    def q(fraction: float) -> float:
        return data[round((len(data) - 1) * fraction)]
    return {"n": len(data), "p50": q(0.5), "p90": q(0.9),
            "p95": q(0.95), "max": data[-1], "mean": sum(data) / len(data)}


def percentile_inc(values: list[float], fraction: float) -> float:
    """Nearest-rank-like interpolated percentile for reproducible small cells."""
    if not values:
        raise ValueError("empty data")
    data = sorted(values)
    pos = (len(data) - 1) * fraction
    lower = int(pos)
    upper = min(lower + 1, len(data) - 1)
    return data[lower] + (data[upper] - data[lower]) * (pos - lower)


def distribution(values: list[float]) -> dict[str, Any]:
    return {"n": len(values), "p50": percentile_inc(values, .50),
            "p90": percentile_inc(values, .90), "p95": percentile_inc(values, .95),
            "max": max(values), "mean": sum(values) / len(values)}


class FixedContextHandle(BaseCacheHandle):
    """Shape-only host metadata: KV pages are explicitly initialized below."""
    def get_matched_indices(self) -> torch.Tensor:
        raise AssertionError("microbenchmark never dereferences cache handles")


def run_cell(engine: Any, table: TableManager, *,
             tokens: int, context: int, backlog: int, warmup: int,
             repeats: int, profile: str, output: Path,
             layer_count: int = 28) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=False)
    total = context + tokens
    ids_host = torch.arange(total, dtype=torch.int32) % 30000
    rows: list[dict[str, Any]] = []
    spans = SpanRecorder(str(output / "spans.json")) if profile != "off" else None
    profiler = None
    if os.environ.get("AGENTSERVE_P33_TORCH_PROFILER") == "1":
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=True)
        profiler.__enter__()
    original_layers = engine.model.model.layers.op_list
    if layer_count != len(original_layers):
        if layer_count not in (1, 7, 14, 28):
            raise ValueError("diagnostic layer_count must be 1, 7, 14 or 28")
        # Deliberate partial-trunk diagnostic: outputs are not a valid complete
        # model result and are never used.  The real object is restored below.
        engine.model.model.layers.op_list = list(original_layers[:layer_count])
    facade = None
    if spans is not None:
        # Reuse exactly the same model/operator boundaries as the service
        # profiler. This facade never constructs a scheduler or second engine.
        from p3_3_profile import install
        facade = type("Facade", (), {})()
        facade.engine = engine
        facade.decode_manager = type("DM", (), {"filter_reqs": lambda self, reqs: None})()
        facade._forward = lambda value: value
        facade._prepare_batch = lambda value: value
        install(facade, spans, level=profile)
    for index in range(warmup + repeats):
        input_ids = ids_host.clone()
        handle = FixedContextHandle(cached_len=context)
        req = Req(input_ids=input_ids, table_idx=0, cached_len=context,
                  output_len=1, uid=index, sampling_params=SamplingParams(
                      temperature=0, top_k=1, ignore_eos=True),
                  cache_handle=handle)
        # Use the actual Batch class; no CUDA graph padding for Prefill.
        from minisgl.core import Batch
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.p1_skip_output = True
        batch.p1_skip_head = True
        batch.p2_batch_seq = index
        prepare_start = time.perf_counter_ns()
        batch.positions = _make_positions(batch, engine.device)
        input_mapping = _make_input_tuple(batch, engine.device)
        batch.out_loc = engine.page_table[input_mapping]
        engine.attn_backend.prepare_metadata(batch)
        prepare_end = time.perf_counter_ns()
        batch.input_ids = table.token_pool[input_mapping]
        if spans is not None:
            spans.current = {**batch_fields(batch), "forward_id": index,
                             "backlog": backlog}
        if backlog == 0:
            torch.cuda.synchronize()
        marker = None
        if os.environ.get("AGENTSERVE_P33_NVTX") == "1":
            marker = torch.autograd.profiler.record_function(
                f"p33.micro.forward.n={tokens}.ctx={context}.q={backlog}.i={index}")
            marker.__enter__()
        # backlog=1 leaves the immediately previous timed batch in flight;
        # each completed iteration contributes exactly one prior batch.
        wall_start = time.perf_counter_ns()
        cpu_start = time.thread_time_ns()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(engine.stream)
        engine.forward_batch(batch, None)
        end_event.record(engine.stream)
        cpu_end = time.thread_time_ns()
        wall_end = time.perf_counter_ns()
        if os.environ.get("AGENTSERVE_P33_NVTX") == "1":
            marker.__exit__(None, None, None)
        row = {"tokens": tokens, "context": context, "backlog": backlog,
               "index": index, "warmup": index < warmup,
               "prepare_ms": (prepare_end - prepare_start) / 1e6,
               "wall_ms": (wall_end - wall_start) / 1e6,
               "thread_cpu_ms": (cpu_end - cpu_start) / 1e6,
               "start_event": start_event, "end_event": end_event}
        rows.append(row)
        # Read the PREVIOUS event only after this CPU submission returns.  In
        # the queued cell the previous batch therefore remains in flight while
        # the current forward is measured.  Event waiting is outside wall_ms.
        if len(rows) >= 2:
            previous = rows[-2]
            previous["end_event"].synchronize()
            previous["event_ms"] = previous["start_event"].elapsed_time(previous["end_event"])
        if spans is not None and index >= warmup:
            spans.rows.append({**spans.current, "name": "microbench.forward",
                               "wall_ns": wall_end - wall_start,
                               "thread_cpu_ns": cpu_end - cpu_start,
                               "start_perf_ns": wall_start})
    if rows:
        rows[-1]["end_event"].synchronize()
        rows[-1]["event_ms"] = rows[-1]["start_event"].elapsed_time(rows[-1]["end_event"])
    for row in rows:
        del row["start_event"], row["end_event"]
    if spans is not None:
        spans.close()
    if facade is not None:
        from p3_3_profile import restore
        restore(facade)
    engine.model.model.layers.op_list = original_layers
    if profiler is not None:
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(output / "torch-trace.json"))
        (output / "torch-key-averages.txt").write_text(
            profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=100),
            encoding="utf-8")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", default="64,128,256,512")
    parser.add_argument("--contexts", default="2048")
    parser.add_argument("--backlogs", default="0,1")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--profile", choices=("off", "stages", "layers", "ops"), default="off")
    parser.add_argument("--torch-profiler", action="store_true",
                        help="profile this cell and export a Chrome trace at teardown")
    parser.add_argument("--layer-count", type=int, default=28,
                        help="diagnostic-only partial trunk: 1, 7, 14 or 28 layers")
    parser.add_argument("--num-pages", type=int, default=12288)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    args = parser.parse_args()
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "")) < 10:
        raise SystemExit("must explicitly set CUDA_VISIBLE_DEVICES to one GPU UUID")
    if args.warmup < 2 or args.repeats < 1:
        raise SystemExit("warmup >=2 and repeats >=1 are required")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.torch_profiler:
        os.environ["AGENTSERVE_P33_TORCH_PROFILER"] = "1"
    from minisgl.distributed import DistributedInfo
    P1Engine = p1_lightweight.install()  # patches the package Engine symbol
    # Re-read the patched package symbol, exactly as Scheduler.__init__ does.
    import minisgl.engine as engine_package
    P1Engine = engine_package.Engine
    config = EngineConfig(
        model_path=args.model,
        tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16,
        max_running_req=2, attention_backend="fi", cuda_graph_max_bs=0,
        page_size=1, max_seq_len_override=args.max_seq_len,
        num_page_override=args.num_pages,
    )
    manifest: dict[str, Any] = {"args": vars(args), "python": sys.version,
                                "torch": torch.__version__, "cuda": torch.version.cuda}
    started = time.perf_counter()
    engine = P1Engine(config)
    table = TableManager(2, engine.page_table)
    # The fixed-context handle is host metadata only.  Make its synthetic KV
    # prefix deterministic and finite; it is not a cache-reuse experiment.
    engine.kv_cache._kv_buffer.zero_()
    # Populate fixed context and all token positions once.  Per-iteration input
    # ids differ only in a fresh host tensor, not in shape or vocabulary range.
    table.token_pool[0, :args.max_seq_len] = (
        torch.arange(args.max_seq_len, dtype=torch.int32,
                     device=engine.device) % 30000)
    manifest.update({"device_name": torch.cuda.get_device_name(),
                     "device_uuid": os.environ["CUDA_VISIBLE_DEVICES"],
                     "engine_init_s": time.perf_counter() - started})
    rows: list[dict[str, Any]] = []
    try:
        for context in [int(x) for x in args.contexts.split(",") if x]:
            for tokens in [int(x) for x in args.tokens.split(",") if x]:
                if context + tokens >= args.max_seq_len:
                    raise ValueError("context+tokens must be < max_seq_len")
                for backlog in [int(x) for x in args.backlogs.split(",") if x]:
                    if backlog not in (0, 1):
                        raise ValueError("backlog is exactly 0 (drained) or 1 (one previous batch)")
                    cell = run_cell(engine, table, tokens=tokens,
                                    context=context, backlog=backlog,
                                    warmup=args.warmup, repeats=args.repeats,
                                     profile=args.profile,
                                     output=out / f"ctx{context}_n{tokens}_q{backlog}",
                                     layer_count=args.layer_count)
                    rows.extend(cell)
                    valid = [r for r in cell if not r["warmup"]]
                    print(json.dumps({"context": context, "tokens": tokens,
                                      "backlog": backlog,
                                      "wall": distribution([r["wall_ms"] for r in valid]),
                                      "cpu": distribution([r["thread_cpu_ms"] for r in valid]),
                                      "event": distribution([r["event_ms"] for r in valid])}), flush=True)
    finally:
        # Diagnostic teardown is outside all measured spans.
        torch.cuda.synchronize()
        engine.shutdown()
    manifest["rows"] = rows
    (out / "rows.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(
        {key: value for key, value in manifest.items() if key != "rows"}, indent=2),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

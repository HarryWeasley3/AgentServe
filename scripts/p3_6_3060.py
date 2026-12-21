"""P3.6 persistent, closed-loop multi-turn load on the existing 3060 harness."""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import p1_3060 as p1
import p2_analyze
import p3_3060 as p3
import p3_6_trace as trace
from v02_probe import request_key

GROUPS = ("R128", "R256", "R512", "R1024", "ARR")


def group_config():
    configs = {f"R{budget}": dict(policy="round_robin", budget=budget,
                                  retention="none", mode="skip_output",
                                  decode_priority=False)
               for budget in (128, 256, 512, 1024)}
    # This is P3.5 D verbatim, including its 2048 server cap and candidates.
    configs["ARR"] = dict(policy="adaptive_round_robin", budget=2048,
                          retention="none", mode="skip_output",
                          decode_priority=False, p35=True)
    return configs


def make_items(repeats, slo_ms=50, groups=GROUPS):
    config = group_config()
    items = []
    for repeat in range(repeats):
        order = list(groups[repeat % len(groups):]) + list(groups[:repeat % len(groups)])
        for group in order:
            items.append(dict(index=len(items), order_index=len(items), phase="trace",
                              group=group, repeat_id=repeat, **config[group],
                              slo_ms=float(slo_ms), episodes=0, prompt_episodes=1))
    return items


def replay(sessions, send, log, *, max_active=trace.MAX_ACTIVE,
           clock=time.perf_counter, sleep=time.sleep, deadline_s=None):
    """Admit complete sessions, never individual turns, with closed-loop waits.

    A waiting tool/user does not occupy an engine request slot.  It does occupy
    its admitted client session, as in a real bounded population of agents.
    """
    start = clock()
    active, records = {}, []
    seen_indices = [r["index"] for s in sessions for r in s["requests"]]
    if len(set(seen_indices)) != len(seen_indices):
        raise ValueError("duplicate planned request index")
    stop = threading.Event()
    thread_errors = []
    deadline = start + deadline_s if deadline_s is not None else None
    lock = threading.Lock()
    peak = 0

    def run_session(session):
        try:
            admitted = clock()
            previous_end = None
            for r in session["requests"]:
                if stop.is_set():
                    raise TimeoutError("P3.6 replay cancelled")
                if previous_end is not None:
                    delay = previous_end + r["replay_wait_ms"] / 1000 - clock()
                    if deadline is not None and clock() + delay > deadline:
                        raise TimeoutError("P3.6 replay deadline during dependency wait")
                    # Do not sleep past the global deadline while another
                    # request has failed. The run-level finally owns cleanup.
                    if sleep is time.sleep:
                        stop.wait(delay)
                    else:
                        sleep(delay)
                if stop.is_set():
                    raise TimeoutError("P3.6 replay cancelled")
                ready = clock()
                row = send(r)
                if (row.get("error") or not row.get("done")
                        or not isinstance(row.get("uid"), int) or row.get("parse_errors")
                        or row.get("steps_delta") not in (0, -1)):
                    raise RuntimeError(f"invalid or incomplete response for index {r['index']}")
                planned = start + (session["at_ms"] if previous_end is None
                                   else session["at_ms"] + r["nominal_at_ms"]) / 1000
                row.update(index=r["index"], session=r["session"], step=r["step"],
                           nominal_at_perf=planned, ready_at_perf=ready,
                           session_admitted_perf=admitted,
                           client_admission_ms=max(0.0, (ready - planned) * 1000),
                           input_len=len(r["input_ids"]), key=request_key(r["input_ids"]),
                           dependency_wait_ms=r["dependency_wait_ms"],
                           replay_wait_ms=r["replay_wait_ms"])
                previous_end = row["c0_perf"] + row["e2e_ms"] / 1000
                row["response_end_perf"] = previous_end
                with lock:
                    log(row)
                    records.append(row)
            return session["session"]
        except BaseException as exc:
            thread_errors.append(f"{type(exc).__name__}: {exc}")
            stop.set()
            raise

    def collect():
        remaining = None if deadline is None else max(0, deadline - clock())
        completed, _ = wait(active, timeout=remaining, return_when=FIRST_COMPLETED)
        if not completed:
            stop.set()
            for future in active:
                future.cancel()
            raise TimeoutError("P3.6 replay deadline with active sessions")
        for future in completed:
            future.result()
            active.pop(future)

    pool = ThreadPoolExecutor(max_workers=max_active, thread_name_prefix="p36-session")
    normal_exit = False
    try:
        for session in sessions:
            delay = start + session["at_ms"] / 1000 - clock()
            if deadline is not None and clock() + delay > deadline:
                stop.set()
                for future in active:
                    future.cancel()
                raise TimeoutError("P3.6 replay admission horizon exceeded deadline")
            if sleep is time.sleep:
                stop.wait(max(0.0, delay))
            else:
                sleep(max(0.0, delay))
            if stop.is_set():
                raise TimeoutError("P3.6 admission cancelled after session failure")
            if len(active) >= max_active or any(f.done() for f in active):
                collect()
            active[pool.submit(run_session, session)] = session
            peak = max(peak, len(active))
        while active:
            collect()
        normal_exit = True
    finally:
        # On failure, do not wait for a socket read before the outer run can
        # terminate the service. A running stdlib read is not claimed to be
        # synchronously cancellable; it is detached after the service cleanup.
        pool.shutdown(wait=normal_exit, cancel_futures=True)
        if not normal_exit:
            for future in active:
                future.cancel()
            stop.set()
    records.sort(key=lambda row: row["index"])
    if thread_errors:
        raise RuntimeError(f"P3.6 session replay failed: {thread_errors[:3]}")
    if deadline is not None and clock() > deadline:
        raise TimeoutError("P3.6 replay exceeded deadline at completion")
    return dict(start_perf=start, wall_s=clock() - start, peak_submitted_sessions=peak,
                requests=len(records), sessions=len(sessions),
                nominal_horizon_s=max(s["at_ms"] for s in sessions) / 1000,
                rows=records)


def request_window(args, folder, sessions):
    lock = threading.Lock()
    active = 0
    peak = 0

    def send(r):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            row = p1.v04.pretokenized_chat_request(
                args.host, args.port, p1.MODEL_REPO, r["input_ids"],
                r["max_tokens"], args.request_timeout)
            row["diagnostic_mode"] = "continuous_pretokenized"
            return row
        finally:
            with lock:
                active -= 1

    result = replay(sessions, send,
                    lambda row: p3._append_jsonl(folder / "stream.jsonl", row),
                    max_active=args.max_running_requests,
                    deadline_s=getattr(args, "replay_timeout", None))
    result["peak_http_requests"] = peak
    result.pop("rows")
    return result


def intervals(values):
    return [dict(start=a, end=b, gap_ms=(b - a) * 1000)
            for a, b in zip(values, values[1:])]


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), **trace.quantiles(values))


def competitive_opportunities(folder, sessions, rows, schedule_gpu):
    """Offline counterfactual marks, not an alternative online scheduler.

    A request's actual new-token suffix may require several RR chunks.  An
    unfinished peer is not necessarily in a Decode batch; keep that weaker
    condition separate from actual scheduler state. No future information is
    fed back to ARR.
    """
    arrivals, completions, schedules = {}, {}, defaultdict(list)
    arr_decisions = []
    with (folder / "scheduler.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            uid = event.get("uid")
            if event["e"] == "arrive" and uid in rows:
                arrivals[uid] = event["t"]
            if event["e"] == "token" and uid in rows and event.get("finished"):
                completions[uid] = event["t"]
            if event["e"] == "schedule" and event.get("reqs"):
                if event["phase"] == "prefill":
                    for uid, n, cached, _ in event["reqs"]:
                        if uid in rows:
                            schedules[uid].append((event["t"], n, cached,
                                                   event.get("p2") or {}))
                if event.get("p2", {}).get("evaluated"):
                    arr_decisions.append(event["p2"])
    by_index = {r["index"]: r for r in rows.values()}
    counts = {str(b): 0 for b in (128, 256, 512, 1024)}
    observed = {str(b): 0 for b in (128, 256, 512, 1024)}
    total = 0
    for uid, row in rows.items():
        r = by_index[row["index"]]
        for t, n, cached, p2 in schedules[uid]:
            for budget in (128, 256, 512, 1024):
                if n < budget:
                    continue
                observed[str(budget)] += 1
                concurrent = any(other != uid and arrivals[other] <= t <= end
                                 for other, end in completions.items())
                if concurrent:
                    counts[str(budget)] += 1
    total = sum(any(n >= 128 for _, n, _, _ in schedules[uid]) for uid in rows)
    return dict(all_requests_with_chunk_ge_128=total, observed_chunks=observed,
                chunks_with_other_unfinished=counts,
                arr_evaluated=len(arr_decisions),
                arr_pending_wait=sum(bool(p.get("pending_token_wait")) for p in arr_decisions),
                arr_active_decode=Counter(p.get("active_decode") for p in arr_decisions),
                arr_prefill_context=distribution([
                    p["prefill_context_tokens"] for p in arr_decisions]),
                arr_decode_context=distribution([
                    r[2] for p in arr_decisions
                    if p.get("pending_decode_batch_seq") in schedule_gpu
                    for r in schedule_gpu[p["pending_decode_batch_seq"]]["reqs"]
                    if r[0] in p.get("pending_decode_uids", ())]),
                note="Actual-policy snapshots only; not an identical-state ARR/fixed-policy oracle.")


def analyze(folder, sessions):
    """Stream scheduler evidence; never confuse a UID with a request hash."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    item, boot = run["item"], run["boot"]
    server = run["server_config"]
    config = item["trace"]["config"]
    expected_p35 = "1" if item["group"] == "ARR" else None
    if (not run["_ok"] or not run["cleanup"]["released"]
            or boot["scheduler_policy"] != item["policy"]
            or boot["p1_mode"] != "skip_output" or boot["p35"] != expected_p35
            or boot["decode_priority"] != "false"
            or boot["max_running_req"] != server["max_running_requests"]
            or boot["max_running_req"] != config["max_active"]
            or boot["num_pages"] != server["num_pages"]
            or boot["num_pages"] != config["num_pages"]
            or boot["max_seq_len"] != server["max_seq_len_override"]
            or boot["max_seq_len"] != config["max_seq_len"]
            or boot["max_extend_tokens"] != item["budget"]
            or run["log_facts"].get("oom")
            or (run.get("gpu_summary") or {}).get("samples", 0) <= 0
            or (run.get("gpu_summary") or {}).get("error_rows", 0)
            or (run.get("gpu_summary") or {}).get("monitor_error_rows", 0)
            or ((folder / "contamination.jsonl").exists()
                and (folder / "contamination.jsonl").stat().st_size > 0)
            or (run.get("scheduler_jsonl") or {}).get("bad_lines", 0)):
        raise ValueError("service configuration, error or cleanup mismatch")
    source = {r["index"]: r for s in sessions for r in s["requests"]}
    rows = {}
    with (folder / "stream.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["uid"] in rows or row["index"] in {r["index"] for r in rows.values()}:
                raise ValueError("duplicate response uid")
            rows[row["uid"]] = row
    if len(rows) != len(source) or {r["index"] for r in rows.values()} != set(source):
        raise ValueError("incomplete stream")
    for session in sessions:
        previous = None
        for r in session["requests"]:
            row = next(row for row in rows.values() if row["index"] == r["index"])
            if previous is not None and (row["c0_perf"] < previous
                    or row["c0_perf"] - previous + 1e-6 < r["replay_wait_ms"] / 1000):
                raise ValueError("session requests were not serial")
            previous = row["response_end_perf"]

    arrivals, matched, outputs = {}, {}, defaultdict(list)
    chunks = defaultdict(list)
    batches, sizes = Counter(), Counter()
    decode_ctx, prefill_ctx, gpu_times, cpu_times = [], [], [], []
    active_decode, queued_prefill = [], []
    choices, reasons = Counter(), Counter()
    cycle_errors, pending_errors = [], []
    gpu, schedule_gpu = {}, {}
    last_schedule = None
    cache_state = None
    occupancy, evictions = [], []
    bad_lines, total_lines = 0, 0
    with (folder / "scheduler.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            total_lines += 1
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                bad_lines += 1
                continue
            kind = event.get("e")
            batches[kind] += 1
            uid = event.get("uid")
            if uid in rows:
                if kind == "arrive":
                    arrivals[uid] = event
                elif kind == "match":
                    if uid in matched:
                        raise ValueError("unexpected repeated prefix match")
                    matched[uid] = event["matched"]
                elif kind == "token":
                    outputs[uid].append((event["t"], event["tok"]))
            if kind == "p34_gpu":
                seq = event.get("batch_seq")
                if seq in gpu:
                    raise ValueError("duplicate GPU batch")
                gpu[seq] = event
                if event.get("query_status") in ("query_error", "elapsed_error", "event_error") \
                        or event.get("query_error") or event.get("cuda_error"):
                    raise ValueError("GPU observation error")
                if event.get("gpu_ms") is not None:
                    gpu_times.append(event["gpu_ms"])
                cpu_times.append(event["cpu_ms"])
            elif kind == "cache":
                capacity = boot["num_pages"] * boot["page_size"]
                if (event["total"] != event["protected"] + event["evictable"]
                        or not 0 <= event["total"] <= capacity
                        or not 0 <= event["free_pages"] <= boot["num_pages"]
                    or event["total"] + event["free_pages"] * boot["page_size"] > capacity):
                    raise ValueError("KV cache accounting invariant failed")
                occupancy.append((event["t"], event["total"], event["protected"],
                                  event["evictable"], event["free_pages"]))
                cache_state = occupancy[-1]
            elif kind == "evict":
                evictions.append(event)
            if kind == "arr_cycle_observation" and event.get("model_updated"):
                if (isinstance(event.get("actual_ms"), (int, float))
                        and isinstance(event.get("predicted_ms"), (int, float))):
                    cycle_errors.append(event)
            if kind == "arr_pending_observation" and event.get("model_updated"):
                if (isinstance(event.get("actual_ms"), (int, float))
                        and isinstance(event.get("predicted_ms"), (int, float))):
                    pending_errors.append(event)
            if kind != "schedule":
                continue
            p2 = event.get("p2") or {}
            if event.get("phase") is not None and p2.get("batch_seq") is None:
                raise ValueError("scheduled batch has no identity")
            if p2.get("batch_seq") is not None and event.get("reqs"):
                if p2["batch_seq"] in schedule_gpu:
                    raise ValueError("duplicate schedule batch identity")
                schedule_gpu[p2["batch_seq"]] = event
            if item["group"] == "ARR" and p2.get("evaluated"):
                if (not p2.get("prefill_runnable") or not p2.get("decode_runnable")
                        or p2.get("must_decode")):
                    raise ValueError("ARR evaluated a non-competitive turn")
                if (p2.get("actual_decision") == "prefill" and not p2.get("forced")
                        and not p2.get("explore")):
                    selected = next((c for c in p2["candidates"]
                                     if c["budget"] == p2["chunk_budget"]), None)
                    if selected is None or not selected["fits"]:
                        raise ValueError("ordinary ARR selection exceeds its deadline prediction")
            if (item["group"] != "ARR" and p2.get("decision") == "prefill"
                    and p2.get("prefer_decode_before") and event.get("decoding", 0) > 0):
                raise ValueError("fixed RR violated the Prefill/Decode turn")
            if event.get("reqs"):
                last_schedule = event["phase"]
            else:
                last_schedule = None
            if not event.get("reqs"):
                continue
            members = [r for r in event["reqs"] if r[0] in rows]
            if not members:
                continue
            if event["phase"] == "decode":
                sizes[len(members)] += 1
                decode_ctx.extend(r[2] for r in members)
            elif event["phase"] == "prefill":
                limit = p2.get("chunk_budget") or item["budget"]
                if sum(r[1] for r in members) > limit or limit > item["budget"]:
                    raise ValueError("Prefill exceeds budget")
                if p2.get("evaluated"):
                    choices[limit] += 1
                    reasons[p2.get("reason")] += 1
                for member_uid, length, cached, _ in members:
                    chunks[member_uid].append(dict(tokens=length, cached=cached,
                                                   batch_seq=p2.get("batch_seq"),
                                                   t=event["t"]))
                    prefill_ctx.append(cached)
            if event["phase"] == "decode":
                active_decode.append(len(members))
                queued_prefill.append(event["queued"])
    if bad_lines or not gpu or not sizes:
        raise ValueError("bad scheduler JSONL or missing GPU/Decode evidence")
    if (batches["forward"] != batches["process"]
            or any(event.get("query_status") != "ready"
                   or not isinstance(event.get("gpu_ms"), (int, float))
                   or not math.isfinite(event["gpu_ms"]) or event["gpu_ms"] < 0
                   for event in gpu.values())
            or set(gpu) != set(range(1, max(gpu) + 1))
            or set(gpu) != set(schedule_gpu)):
        raise ValueError("forward/process/GPU/schedule coverage mismatch")
    if item["group"] == "ARR" and (not cycle_errors or not pending_errors):
        raise ValueError("ARR has no real competitive cycle/pending observations")
    if cache_state is None or (cache_state[2] != 0
                               or cache_state[3] != cache_state[1]
                               or cache_state[4] * boot["page_size"] + cache_state[1]
                               != boot["num_pages"] * boot["page_size"]):
        raise ValueError("missing cache state or retained protected KV pages")
    if item["group"] != "ARR" and (cycle_errors or pending_errors or choices):
        raise ValueError("fixed RR unexpectedly used ARR")
    for seq, event in gpu.items():
        schedule = schedule_gpu.get(seq)
        if (schedule is None
                or event["request_uids"] != [r[0] for r in schedule["reqs"]]
                or event["phase"] != schedule["phase"]
                or event["batch_size"] != len(schedule["reqs"])):
            raise ValueError("GPU and scheduled batch differ")

    results, gaps, ttft, server_ttft, queue, hit = {}, [], [], [], [], []
    passed = eligible = good = total = violations = no_content = passing_tokens = 0
    content_passed = content_eligible = 0
    e2e_sum = 0.0
    request_metrics = []
    for uid, row in rows.items():
        r = source[row["index"]]
        ids, arrival, n = r["input_ids"], arrivals[uid], r["max_tokens"]
        output = [tok for _, tok in sorted(outputs[uid])]
        if (arrival["key"] != request_key(ids) or arrival["input_len"] != len(ids)
                or len(output) != n or not chunks[uid]
                or sum(c["tokens"] for c in chunks[uid]) + matched[uid] != len(ids)
                or any(c["tokens"] <= 0 for c in chunks[uid])
                or chunks[uid][0]["cached"] != matched[uid]
                or any(b["cached"] != a["cached"] + a["tokens"]
                       for a, b in zip(chunks[uid], chunks[uid][1:]))):
            raise ValueError(f"input, output or prefix mismatch uid={uid}")
        results[r["index"]] = dict(scheduler_tokens=trace.digest(json.dumps(output).encode()),
                                   client_text=row["text_sha256"])
        token_times = [t for t, _ in sorted(outputs[uid])]
        token_gaps = intervals(token_times)
        violation_count = sum(g["gap_ms"] > item["slo_ms"] for g in token_gaps)
        count, content_gaps = p2_analyze._content_gaps(row)
        e2e = row["e2e_ms"] / 1000
        e2e_sum += e2e
        queue.append((arrival["t"] - row["c0_perf"]) * 1000)
        hit.append(matched[uid])
        if count:
            ttft.append(row["first_content_ms"])
        else:
            no_content += 1
        server_ttft.append((token_times[0] - arrival["t"]) * 1000)
        total += n
        if n >= 2:
            eligible += 1
            token_pass = violation_count == 0
            passed += token_pass
            passing_tokens += n * token_pass
            good += n - violation_count
            violations += violation_count
            gaps.extend(g["gap_ms"] for g in token_gaps)
        if content_gaps:
            content_eligible += 1
            content_passed += all(g["gap_ms"] <= item["slo_ms"] for g in content_gaps)
        request_metrics.append(dict(index=r["index"], session=r["session"], step=r["step"],
                                    uid=uid, input_len=len(ids), output_tokens=n,
                                    matched=matched[uid], new_tokens=len(ids) - matched[uid],
                                    chunks=len(chunks[uid]), ttft_ms=server_ttft[-1],
                                    client_ttft_ms=row["first_content_ms"],
                                    token_violations=violation_count,
                                    nominal_at_perf=row["nominal_at_perf"],
                                    submitted_at_perf=row["c0_perf"],
                                    response_end_perf=row["response_end_perf"],
                                    max_content_gap_ms=max((g["gap_ms"] for g in content_gaps), default=None)))
        request_metrics[-1].update(
            client_admission_ms=row["client_admission_ms"], steps_delta=row["steps_delta"],
            prefill_chunks=chunks[uid], engine_token_gaps_ms=token_gaps)
    if not eligible:
        raise ValueError("no measurable token interval")
    wall = run["trace_window"]["wall_s"]
    spans = sorted((r["c0_perf"], r["response_end_perf"]) for r in rows.values())
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    busy = sum(end - start for start, end in merged)
    report = dict(requests=len(rows), sessions=len(sessions), slo_eligible=eligible,
                  no_content=no_content, passed=passed, request_pass_rate=passed / eligible,
                  content_eligible=content_eligible, content_passed=content_passed,
                  request_goodput=passing_tokens / wall,
                  token_goodput=good / wall, aggregate_output_tps=total / wall,
                  violations=violations, replay_wall_s=wall, wall_s=wall, service_busy_s=busy,
                  token_slo_scope="eligible adjacent scheduler-token gaps; TTFT separately reported",
                  gpu_ready=len(gpu_times), gpu_total=len(gpu),
                  sum_request_e2e_s=e2e_sum,
                  server_arrival_lag_ms=distribution(queue), client_ttft_ms=distribution(ttft),
                  client_admission_ms=distribution([r["client_admission_ms"] for r in rows.values()]),
                  server_ttft_ms=distribution(server_ttft), token_gap_ms=distribution(gaps),
                  decode_batches=dict(sizes), decode_cached=distribution(decode_ctx),
                  prefill_cached=distribution(prefill_ctx), matched=distribution(hit),
                  matched_fraction=sum(hit) / max(1, sum(len(source[r["index"]]["input_ids"]) - 1
                                                         for r in rows.values())),
                  cache_occupancy=distribution([total_ / (boot["num_pages"] * boot["page_size"])
                                                for _, total_, _, _, _ in occupancy]),
                  evictions=len(evictions), arr_budgets=choices, arr_reasons=reasons,
                  arr_cycle_errors=error_summary(cycle_errors),
                  arr_pending_errors=error_summary(pending_errors),
                  gpu_ms=distribution(gpu_times), cpu_forward_ms=distribution(cpu_times),
                  scheduler_lines=total_lines, scheduler_bytes=(folder / "scheduler.jsonl").stat().st_size)
    report["competitive_prefill_opportunities"] = competitive_opportunities(
        folder, sessions, rows, schedule_gpu)
    p3._write_json(folder / "metrics.json", report)
    p3._write_json(folder / "hashes.json", results)
    with (folder / "requests.jsonl").open("w", encoding="utf-8") as stream:
        for row in sorted(request_metrics, key=lambda r: r["index"]):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return dict(results=results, report=report, requests=request_metrics)


def error_summary(events):
    return dict(count=len(events),
                mae_ms=(sum(abs(e["error_ms"]) for e in events) / len(events) if events else None),
                bias_ms=(sum(e["error_ms"] for e in events) / len(events) if events else None),
                actual_ms=distribution([e["actual_ms"] for e in events]),
                by_decode_batch={str(n): distribution([
                    e["error_ms"] for e in events
                    if len(e.get("active_decode_uids", e.get("pending_uids", ()))) == n])
                    for n in sorted({len(e.get("active_decode_uids", e.get("pending_uids", ())))
                                     for e in events})})


def summarize(analyses, *, allow_unpaired=False):
    groups = defaultdict(list)
    for name, a in analyses.items():
        group = name.rsplit("_", 1)[-1]
        repeat = int(name.split("_r", 1)[1].split("_", 1)[0])
        groups[group].append(dict(run=name, repeat=repeat,
                                  metrics={k: v for k, v in a["report"].items()
                                           if isinstance(v, (int, float, str)) or v is None}))
    groups = dict(groups)
    medians = {}
    for group, runs in groups.items():
        keys = set.intersection(*(set(r["metrics"]) for r in runs))
        medians[group] = {key: distribution([r["metrics"][key] for r in runs
                                            if isinstance(r["metrics"][key], (int, float))])
                          for key in keys if all(isinstance(r["metrics"][key], (int, float))
                                                for r in runs)}
    comparisons = {}
    errors = []
    for name, a in analyses.items():
        if name.rsplit("_", 1)[-1] != "R512":
            continue
        reference = a["results"]
        for other_name, other_analysis in analyses.items():
            if (other_name.rsplit("_", 1)[-1] not in GROUPS
                    or int(other_name.split("_r", 1)[1].split("_", 1)[0])
                    != int(name.split("_r", 1)[1].split("_", 1)[0])):
                continue
            other = other_analysis["results"]
            if set(other) != set(reference):
                errors.append(f"request index set differs: {name} vs {other_name}")
                continue
            mismatches = [str(index) for index in sorted(reference)
                          if reference[index] != other[index]]
            comparisons[other_name] = dict(
                reference=name, repeat=int(name.split("_r", 1)[1].split("_", 1)[0]),
                requests=len(reference), mismatch_count=len(mismatches),
                mismatch_indices=mismatches)
            if mismatches:
                errors.append(f"strict output differs: {name} vs {other_name}")
    expected_comparisons = len(groups) * len({r["repeat"] for runs in groups.values() for r in runs})
    if not analyses:
        return dict(groups=groups, strict_output_pass=None, comparison_errors=["no runs"],
                    repeat_medians=medians, comparisons=comparisons)
    if allow_unpaired:
        return dict(groups=groups, strict_output_pass=None,
                    comparison_errors=["single-policy pilot: strict comparison not run"],
                    repeat_medians=medians, comparisons=comparisons)
    if len(comparisons) != expected_comparisons or "R512" not in groups:
        errors.append(f"missing R512 or incomplete repeat coverage: {len(comparisons)} != {expected_comparisons}")
    return dict(groups=groups, strict_output_pass=not errors and bool(comparisons),
                comparison_errors=errors,
                repeat_medians=medians,
                 comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gpu", "model", "repo-root", "server-script", "plan", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--phase", default="formal")
    parser.add_argument("--only-first", action="store_true")
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--replay-timeout", type=float, default=1800)
    args = parser.parse_args()
    args.host, args.port, args.profile = "127.0.0.1", 1919, "p3.6"
    args.minisgl_root = None
    summary, sessions = trace.load_plan(Path(args.plan))
    args.num_pages, args.max_seq_len = summary["config"]["num_pages"], summary["config"]["max_seq_len"]
    args.max_running_requests = summary["config"]["max_active"]
    args.startup_timeout, args.request_timeout = 600, 300
    args.episodes, args.prompt_episodes, args.long_tokens = 0, 1, 3000
    if summary["config"]["max_seq_len"] != args.max_seq_len:
        raise ValueError("plan and server sequence limits differ")
    groups = tuple(args.groups.split(","))
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError("unknown P3.6 groups")
    if args.allow_unpaired and (args.phase != "pilot" or groups != ("R512",)
                                or args.repeats != 1 or args.only_first):
        raise ValueError("allow_unpaired is only valid for a single full R512 pilot")
    items = make_items(args.repeats, groups=groups)
    if args.only_first:
        items = items[:1]
    for item in items:
        item.update(trace=dict(sha256=summary["sha256"], schema=trace.SCHEMA,
                               revision=trace.REV, config=summary["config"]))
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    p1._check_provenance(args, root)
    ctx = p3.P3Context(args)
    ctx.load()
    p3._write_json(root / "plan.json", dict(design="p3.6", slo_ms=50,
                                           trace_summary=summary, items=items))
    analyses = {}
    failures = []
    summary_result = None
    try:
        for item in items:
            result = None
            try:
                result = p3.run_repeat(item, ctx, root, None,
                                   trace_runner=lambda a, folder: request_window(a, folder, sessions))
            except Exception as exc:
                failures.append(dict(run=p3.run_dir_name(item),
                                     driver_error=f"{type(exc).__name__}: {exc}"))
                break
            if not result.get("_ok"):
                failures.append(dict(run=result.get("run_name", p3.run_dir_name(item)),
                                     status=result.get("status"), errors=result.get("errors")))
                break
            try:
                analyses[result["run_name"]] = analyze(root / result["run_name"], sessions)
            except Exception as exc:
                failures.append(dict(run=result["run_name"], analysis_error=f"{type(exc).__name__}: {exc}"))
                break
            summary_result = dict(**summarize(analyses, allow_unpaired=args.allow_unpaired),
                                  failures=failures, planned_runs=len(items),
                                  completed_runs=len(analyses))
            p3._write_json(root / "comparison.json", summary_result)
    finally:
        summary_result = dict(**summarize(analyses, allow_unpaired=args.allow_unpaired),
                              failures=failures, planned_runs=len(items),
                              completed_runs=len(analyses))
        p3._write_json(root / "comparison.json", summary_result)
    complete = not failures and len(analyses) == len(items)
    valid_comparison = (summary_result["strict_output_pass"] is True
                        or (args.phase == "pilot" and args.allow_unpaired
                            and summary_result["strict_output_pass"] is None))
    if args.phase != "pilot" and args.allow_unpaired:
        raise ValueError("formal P3.6 experiments cannot bypass strict comparison")
    if not complete or not valid_comparison:
        raise RuntimeError(f"incomplete P3.6 experiment: {failures}")


if __name__ == "__main__":
    main()

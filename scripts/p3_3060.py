"""P3 continuous-service online-cost-learning experiment driver.

Each "repeat" starts one server, sends a fixed base warmup, and then runs a
contiguous sequence of concurrent target/long episodes.  For Slack groups the
CostModel can be retained or restored at episode boundaries through a small
out-of-band control file; the scheduler never receives a new policy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import p1_3060 as p1
import p3_4_scheduler as p34

v04 = p1.v04

GROUP_CONFIG: dict[str, dict[str, Any]] = {
    "A": {
        "policy": "slack_stealing",
        "retention": "reset_all",
        "mode": "skip_output",
        "budget": 4096,
    },
    "B": {
        "policy": "slack_stealing",
        "retention": "reset_decode",
        "mode": "skip_output",
        "budget": 4096,
    },
    "C": {
        "policy": "slack_stealing",
        "retention": "retain_all",
        "mode": "skip_output",
        "budget": 4096,
    },
    "D": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 512,
    },
    # Optional supplementary fixed baseline from the prior study.
    "D_off": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "off",
        "budget": 512,
    },
}

P3_2_GROUP_CONFIG: dict[str, dict[str, Any]] = {
    "A": {
        "policy": "slack_stealing",
        "retention": "retain_all",
        "mode": "skip_output",
        "budget": 4096,
        "gpu_correction": False,
    },
    "B": {
        "policy": "slack_stealing",
        "retention": "retain_all",
        "mode": "skip_output",
        "budget": 4096,
        "gpu_correction": True,
    },
    "C": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 512,
        "gpu_correction": False,
    },
}

P3_4_GROUP_CONFIG: dict[str, dict[str, Any]] = {
    "A": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 512,
        "decode_priority": False,
    },
    "B": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 512,
        "decode_priority": True,
    },
    "C": {
        "policy": "adaptive_round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 2048,
        "decode_priority": True,
    },
    "D": {
        "policy": "adaptive_round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 2048,
        "decode_priority": False,
    },
    # Supplementary fixed-chunk references.  They are not part of the primary
    # 2x2 table.  Formal C/D chose many small chunks, so E/F hold the
    # smallest 64-token candidate and G/H hold the 2048 server cap, each in
    # both decode-priority states so the adaptive choice can be separated
    # from the fixed-chunk extreme that it tends to select.
    "E": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 64,
        "decode_priority": False,
    },
    "F": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 64,
        "decode_priority": True,
    },
    "G": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 2048,
        "decode_priority": False,
    },
    "H": {
        "policy": "round_robin",
        "retention": "none",
        "mode": "skip_output",
        "budget": 2048,
        "decode_priority": True,
    },
}

ARR_CANDIDATES = "64,128,256,512,1024,2048"
P34_PROFILES = ("p3.1", "p3.2", "p3.4", "p3.5", "p3.6")
P34_ENV_KEYS = (
    p34.DECODE_PRIORITY_ENV, p34.P34_PROFILE_ENV, p34.ARR_SLO_ENV,
    p34.ARR_MARGIN_ENV, p34.ARR_CANDIDATES_ENV,
    p34.ARR_MAX_DECODE_STREAK_ENV, p34.ARR_ALPHA_ENV,
    p34.ARR_INIT_CYCLE_ENV, p34.ARR_INIT_CYCLE_RATE_ENV,
    p34.ARR_INIT_PENDING_ENV, p34.ARR_INIT_PENDING_RATE_ENV,
    p34.ARR_EXPLORE_ENV, p34.ARR_OUTLIER_ENV,
)
ARR_ENV_KEYS = P34_ENV_KEYS[2:]


def profile_group_config(profile: str) -> dict[str, dict[str, Any]]:
    if profile == "p3.6":
        # Local import keeps the previous episode driver independent of the
        # continuous-trace module. ARR is deliberately the unchanged P3.5 D.
        from p3_6_3060 import group_config
        return group_config()
    configs = {
        "p3.1": GROUP_CONFIG,
        "p3.2": P3_2_GROUP_CONFIG,
        "p3.4": P3_4_GROUP_CONFIG,
        "p3.5": {g: dict(P3_4_GROUP_CONFIG[g], p35=True) for g in "ABCD"},
    }
    if profile not in configs:
        raise ValueError(f"未知 profile：{profile!r}")
    return configs[profile]

WARMUP_ORDER = ("warmup_short", "warmup_long")
EPISODE_LONG_SUFFIX = " Answer with one word."
EPISODE_TARGET_SUFFIX = " List three GPU scheduling terms."


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


def _prompt_record(prompt: str, ids: list[int], *, seed: int,
                   nonce: str, suffix: str) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "input_ids": ids,
        "input_len": len(ids),
        "key": v04.request_key(ids),
        "first_token_id": ids[0] if ids else None,
        "seed": seed,
        "nonce": nonce,
        "suffix": suffix,
        "text_sha256": v04.hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "text_preview": prompt[:160],
    }


def make_p3_prompt_sequence(tokenizer: Any, long_tokens: int,
                            episodes: int) -> dict[str, Any]:
    """Build warmups and a paired, unique-first-token episode sequence.

    The same episode sequence is shared by all groups/repeats.  Every measured
    prompt has a distinct first token and the target/long lengths are exact, so
    Radix Cache cannot reuse a prefix across episodes.  The first tokens of the
    warmup prompts are also kept distinct.
    """
    base = p1.make_prompts(tokenizer, long_tokens)
    used = {
        int(item["first_token_id"])
        for item in base.values()
        if isinstance(item, dict) and item.get("first_token_id") is not None
    }
    target_tokens = int(base["target"]["input_len"])
    target_prompts: list[dict[str, Any]] = []
    long_prompts: list[dict[str, Any]] = []
    rng = random.Random(p1.PROMPT_SEED + 17001)
    for index in range(int(episodes)):
        for role in ("target", "long"):
            tag = f"{'t' if role == 'target' else 'l'}{index:03d}"
            seed = (7100 if role == "target" else 8100) + index
            suffix = (EPISODE_TARGET_SUFFIX if role == "target"
                      else EPISODE_LONG_SUFFIX)
            desired = target_tokens if role == "target" else int(long_tokens)
            accepted: dict[str, Any] | None = None
            for _ in range(800):
                nonce = p1._normalize_nonce(rng, tag)
                if role == "long":
                    prompt, ids = p1._build_context_prompt(
                        tokenizer, int(long_tokens), seed, nonce, suffix)
                else:
                    prompt = f"{nonce}{suffix}"
                    ids = tokenizer.encode(prompt)
                if (ids and len(ids) == desired
                        and int(ids[0]) not in used):
                    used.add(int(ids[0]))
                    accepted = _prompt_record(
                        prompt, ids, seed=seed, nonce=nonce, suffix=suffix)
                    break
            if accepted is None:
                raise RuntimeError(
                    f"无法生成 {role} episode={index} 的固定长度/唯一首 token prompt")
            if role == "target":
                target_prompts.append(accepted)
            else:
                long_prompts.append(accepted)
    return {
        "warmup_short": base["warmup_short"],
        "warmup_long": base["warmup_long"],
        "target_len": target_tokens,
        "long_len": int(long_tokens),
        "targets": target_prompts,
        "longs": long_prompts,
    }


def prompt_public_spec(prompt: dict[str, Any]) -> dict[str, Any]:
    return {
        key: prompt[key]
        for key in ("input_len", "key", "first_token_id", "seed", "nonce",
                    "suffix", "text_sha256", "text_preview")
    }


def _parse_groups(
    text: str, group_config: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    config = group_config if group_config is not None else GROUP_CONFIG
    groups = [part.strip() for part in text.split(",") if part.strip()]
    if not groups:
        raise SystemExit("groups 不能为空")
    for group in groups:
        if group not in config:
            raise SystemExit(
                f"未知 group={group!r}，允许：{', '.join(config)}")
    return groups


def apply_profile_env(
    env: dict[str, str], item: dict[str, Any], profile: str,
) -> dict[str, str]:
    """Add or clear the P3.4 scheduler environment for one run.

    Profile ``p3.4`` enables the observation layer for every group so A/B
    fixed-RR runs have the same event schema as C/D adaptive runs.  Decode
    priority is the independent switch; ARR tuning variables are only set
    when the policy is adaptive, and are removed from old shells otherwise.
    """
    for key in P34_ENV_KEYS:
        env.pop(key, None)
    env.pop(p34.P35_ENV, None)
    if profile in ("p3.5", "p3.6") and bool(item.get("p35")):
        env[p34.P35_ENV] = "1"
    if profile not in ("p3.4", "p3.5", "p3.6"):
        return env
    env[p34.P34_PROFILE_ENV] = "1"
    env[p34.DECODE_PRIORITY_ENV] = (
        "true" if bool(item.get("decode_priority")) else "false")
    if str(item.get("policy")) != p34.POLICY_ARR:
        return env
    env[p34.ARR_SLO_ENV] = str(item["slo_ms"])
    env[p34.ARR_MARGIN_ENV] = "5.0"
    env[p34.ARR_CANDIDATES_ENV] = ARR_CANDIDATES
    env[p34.ARR_MAX_DECODE_STREAK_ENV] = "8"
    env[p34.ARR_ALPHA_ENV] = "0.2"
    env[p34.ARR_INIT_CYCLE_ENV] = "20.0"
    env[p34.ARR_INIT_CYCLE_RATE_ENV] = "0.04"
    env[p34.ARR_INIT_PENDING_ENV] = "10.0"
    env[p34.ARR_INIT_PENDING_RATE_ENV] = "0.02"
    if profile in ("p3.5", "p3.6"):
        # P3.4 fixed 64/512 reference runs. D includes one pending delivery.
        env[p34.ARR_INIT_CYCLE_ENV] = "28" if item["decode_priority"] else "44"
        env[p34.ARR_INIT_CYCLE_RATE_ENV] = "0.03"
        env[p34.ARR_INIT_PENDING_ENV] = "16"
        env[p34.ARR_INIT_PENDING_RATE_ENV] = "0"
    env[p34.ARR_EXPLORE_ENV] = "8"
    env[p34.ARR_OUTLIER_ENV] = "8.0"
    return env


def build_plan(phase: str, groups: list[str], repeats: int, episodes: int,
               prompt_episodes: int, slo_ms: float,
               group_config: dict[str, dict[str, Any]] | None = None,
               ) -> list[dict[str, Any]]:
    """Interleaved balanced group order: each repeat sees every group once,
    with the ordering rotated so no group always runs first/last."""
    if repeats <= 0 or episodes <= 0:
        raise ValueError("repeats/episodes 必须为正")
    config = group_config if group_config is not None else GROUP_CONFIG
    items: list[dict[str, Any]] = []
    for repeat_id in range(int(repeats)):
        rotation = repeat_id % len(groups)
        order = list(groups[rotation:]) + list(groups[:rotation])
        for group in order:
            cfg = config[group]
            items.append({
                "index": len(items),
                "order_index": len(items),
                "phase": phase,
                "group": group,
                "repeat_id": int(repeat_id),
                "policy": cfg["policy"],
                "retention": cfg["retention"],
                "mode": cfg["mode"],
                "budget": int(cfg["budget"]),
                "slo_ms": float(slo_ms),
                "episodes": int(episodes),
                "prompt_episodes": int(prompt_episodes),
                "gpu_correction": bool(cfg.get("gpu_correction", False)),
                **({"p35": True} if cfg.get("p35") else {}),
                "decode_priority": bool(cfg.get("decode_priority", False)),
            })
    return items


def run_dir_name(item: dict[str, Any]) -> str:
    return (f"{int(item['order_index']):02d}_r{int(item['repeat_id']):02d}_"
            f"{item['group']}")


class SchedulerTail:
    """Incremental reader for scheduler.jsonl; tolerates 9p transient reads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.position = 0

    def wait_for_control(self, cmd: int, timeout_s: float) -> dict[str, Any]:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.path.exists():
                try:
                    with self.path.open("rb") as handle:
                        handle.seek(self.position)
                        data = handle.read()
                except OSError:
                    time.sleep(0.02)
                    continue
                consumed = 0
                for raw in data.splitlines(keepends=True):
                    if not raw.endswith(b"\n"):
                        break
                    consumed += len(raw)
                    try:
                        event = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    if (event.get("e") == "p2_cost_control"
                            and int(event.get("cmd", -1)) == int(cmd)):
                        self.position += consumed
                        return event
                self.position += consumed
            time.sleep(0.002)
        raise RuntimeError(f"timeout waiting for p2_cost_control cmd={cmd}")

    def wait_for_target_tokens(self, target_key: str, trigger_tokens: int,
                               timeout_s: float) -> dict[str, Any]:
        """Incrementally observe target tokens without rescanning history.

        The previous P1 helper always sought from offset 0.  With 30 growing
        episodes that rewrote the observation point later and later, so the
        long request arrived at a target progress that drifted from token 3
        toward 7-12 tokens.  This tail shares the persistent position used by
        control acknowledgement reads.
        """
        if trigger_tokens < 1:
            raise ValueError("trigger_tokens 必须 >= 1")
        deadline = time.perf_counter() + timeout_s
        target_uid: int | None = None
        seen = 0
        while time.perf_counter() < deadline:
            if self.path.exists():
                try:
                    with self.path.open("rb") as handle:
                        handle.seek(self.position)
                        data = handle.read()
                except OSError:
                    time.sleep(0.002)
                    continue
                consumed = 0
                for raw in data.splitlines(keepends=True):
                    if not raw.endswith(b"\n"):
                        break
                    consumed += len(raw)
                    try:
                        event = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    if (target_uid is None and event.get("e") == "arrive"
                            and event.get("key") == target_key):
                        target_uid = int(event.get("uid"))
                    elif (target_uid is not None and event.get("e") == "token"
                          and int(event.get("uid", -1)) == target_uid):
                        seen += 1
                        if seen >= trigger_tokens:
                            self.position += consumed
                            return {
                                "ok": True,
                                "target_uid": target_uid,
                                "token_count": seen,
                                "trigger_perf": time.perf_counter(),
                                "trigger_event_t": event.get("t"),
                            }
                self.position += consumed
            time.sleep(0.002)
        return {
            "ok": False,
            "target_uid": target_uid,
            "token_count": seen,
            "trigger_perf": None,
            "error": f"timeout waiting for {trigger_tokens} target tokens",
        }


class P3Context(p1.ExperimentContext):
    def load(self) -> None:
        super().load()
        self.p3_sequence = make_p3_prompt_sequence(
            self.tokenizer, int(self.args.long_tokens),
            int(getattr(self.args, "prompt_episodes", 30)))
        self.p3_targets = self.p3_sequence["targets"]
        self.p3_longs = self.p3_sequence["longs"]
        self.p3_warmups = {
            "warmup_short": self.p3_sequence["warmup_short"],
            "warmup_long": self.p3_sequence["warmup_long"],
        }
        if int(self.args.episodes) > len(self.p3_targets):
            raise RuntimeError(
                f"episodes={self.args.episodes} > prompt_episodes="
                f"{len(self.p3_targets)}")
        if int(self.args.episodes) > 0:
            if len(self.p3_targets) != len(self.p3_longs):
                raise RuntimeError("target/long prompt 数量不一致")
            lengths = {p["input_len"] for p in self.p3_targets}
            llengths = {p["input_len"] for p in self.p3_longs}
            if len(lengths) != 1 or len(llengths) != 1:
                raise RuntimeError(
                    f"episode prompt 长度不固定：target={lengths} long={llengths}")


def _control_write(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8")
    os.replace(tmp, path)


def _control_payload(cmd: int, action: str, item: dict[str, Any],
                     *, episode_id: int | None,
                     next_episode_id: int | None) -> dict[str, Any]:
    return {
        "cmd": int(cmd),
        "action": action,
        "group": item["group"],
        "repeat_id": int(item["repeat_id"]),
        "episode_id": episode_id,
        "next_episode_id": next_episode_id,
        "policy": item["policy"],
        "retention": item["retention"],
    }


def _row_metadata(row: dict[str, Any], *, item: dict[str, Any], role: str,
                  episode_id: int | None, prompt: dict[str, Any]) -> None:
    row.update({
        "repeat_id": int(item["repeat_id"]),
        "episode_id": episode_id,
        "group": item["group"],
        "policy": item["policy"],
        "mode": item["mode"],
        "budget": int(item["budget"]),
        "request_role": role,
        "request_uid": row.get("uid"),
        "key": prompt["key"],
        "input_len": prompt["input_len"],
        "max_tokens": int(row.get("max_tokens") or 0),
    })


def _read_events(path: Path) -> list[dict[str, Any]]:
    payload = p1._read_jsonl(path)
    return list(payload.get("items") or [])


def _episode_stats(events: list[dict[str, Any]], row: dict[str, Any],
                   budget: int, mode: str, policy: str,
                   role: str) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    uid = row.get("uid")
    stats = (p1.parse_scheduler_events(events, int(uid))
             if isinstance(uid, int) else {})
    metrics = p1._request_summary(row, stats, int(budget))
    errors = p1._validate_measurement_evidence(
        row, stats, mode, int(budget), role,
        fixed_chunks=(policy != "slack_stealing"
                      and policy != "adaptive_round_robin"))
    if policy == "adaptive_round_robin":
        errors.extend(p1._validate_arr_dynamic_chunks(
            row, stats, int(budget), role))
    return stats, metrics, errors


def _control_ack_event(item: dict[str, Any], cmd: int, tail: SchedulerTail,
                       timeout_s: float) -> dict[str, Any]:
    event = tail.wait_for_control(cmd, timeout_s)
    expected_restored = [] if event.get("action") == "baseline" else {
        "reset_all": ["prefill", "decode"],
        "reset_decode": ["decode"],
        "retain_all": [],
        "none": [],
    }.get(item["retention"], [])
    if event.get("retention") != item["retention"]:
        raise RuntimeError(
            f"control retention mismatch: {event.get('retention')} != "
            f"{item['retention']}")
    if event.get("restored") != expected_restored:
        raise RuntimeError(
            f"control restored mismatch: {event.get('restored')} != "
            f"{expected_restored}")
    return event


def run_repeat(item: dict[str, Any], ctx: P3Context, phase_dir: Path,
               baseline_used: int | None, *, trace_runner=None) -> dict[str, Any]:
    args = ctx.args
    budget = int(item["budget"])
    mode = item["mode"]
    policy = item["policy"]
    retention = item["retention"]
    group = item["group"]
    repeat_id = int(item["repeat_id"])
    episodes = int(item["episodes"])
    slo_ms = float(item["slo_ms"])
    run_name = run_dir_name(item)
    run_dir = phase_dir / run_name
    if run_dir.exists():
        raise RuntimeError(f"run dir 已存在：{run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "workers").mkdir()
    config = dict(ctx.config, max_prefill_length=budget)
    control_path = run_dir / "cost_control.json"
    env = dict(ctx.env)
    env["AGENTSERVE_SCHEDULER_POLICY"] = policy
    env["AGENTSERVE_P1_MODE"] = mode
    env["AGENTSERVE_P3_REPEAT_ID"] = str(repeat_id)
    apply_profile_env(env, item, getattr(args, "profile", ""))
    env["AGENTSERVE_SLACK_SLO_MS"] = str(slo_ms)
    env["AGENTSERVE_SLACK_MARGIN_MS"] = "5.0"
    env["AGENTSERVE_SLACK_CANDIDATES"] = "64,128,256,512,1024,2048"
    env["AGENTSERVE_SLACK_MAX_DECODE_STREAK"] = "8"
    env["AGENTSERVE_SLACK_INIT_PREFILL_OVERHEAD_MS"] = "9.0"
    env["AGENTSERVE_SLACK_INIT_PREFILL_MS_PER_TOKEN"] = "0.05"
    env["AGENTSERVE_SLACK_INIT_DECODE_MS"] = "15.0"
    env["AGENTSERVE_SLACK_EWMA_ALPHA"] = "0.2"
    env["AGENTSERVE_SLACK_GPU_CORRECTION"] = (
        "1" if bool(item.get("gpu_correction")) else "0")
    if policy == "slack_stealing":
        env["AGENTSERVE_COST_RETENTION"] = retention
        env["AGENTSERVE_COST_CONTROL"] = str(control_path)
    else:
        env.pop("AGENTSERVE_COST_RETENTION", None)
        env.pop("AGENTSERVE_COST_CONTROL", None)
    env.update({
        "AGENTSERVE_V02_PROBE": str(run_dir / "scheduler.jsonl"),
        "AGENTSERVE_V02_READY": str(run_dir / "ready.json"),
        "AGENTSERVE_V04_API_PROBE": str(run_dir / "api.jsonl"),
        "AGENTSERVE_V04_WORKER_DIR": str(run_dir / "workers"),
        "AGENTSERVE_V04_SERVER_PID": "",
    })
    record: dict[str, Any] = {
        "run_name": run_name,
        "phase": item["phase"],
        "item": item,
        "group": group,
        "repeat_id": repeat_id,
        "policy": policy,
        "retention": retention,
        "mode": mode,
        "budget": budget,
        "decode_priority": bool(item.get("decode_priority", False)),
        "slo_ms": slo_ms,
        "episodes_requested": episodes,
        "server_config": config,
        "gpu_uuid": args.gpu,
        "profile": p1.PROFILE_NAME,
        "hardware_policy": p1.GPU_POLICY,
        "status": "started",
        "errors": [],
        "server_started": False,
        "started_unix": time.time(),
    }
    spec = {
        "run_name": run_name,
        "phase": item["phase"],
        "item": item,
        "server_config": config,
        "gpu_uuid": args.gpu,
        "profile": p1.PROFILE_NAME,
        "hardware_policy": p1.GPU_POLICY,
        "repo_root": str(ctx.repo_root),
        "model_path": str(ctx.model_path),
        "server_script": str(ctx.server_script),
        "driver_sha256": p1._file_sha(Path(__file__).resolve()),
        "runtime_manifest": p1.runtime_manifest(ctx.server_script),
        "scheduler_env": {
            key: value for key, value in sorted(env.items())
            if key.startswith("AGENTSERVE_")
        },
        "warmup_order": list(WARMUP_ORDER),
        "warmup_max_tokens": {
            "warmup_short": p1.WARMUP_SHORT_TOKENS,
            "warmup_long": p1.WARMUP_LONG_OUTPUT_TOKENS,
        },
        "target_trigger_tokens": p1.TARGET_TRIGGER_TOKENS,
        "target_max_tokens": p1.TARGET_MAX_TOKENS,
        "long_output_tokens": p1.LONG_CONCURRENT_OUTPUT_TOKENS,
        "prompt_spec": {
            "target_len": ctx.p3_sequence["target_len"],
            "long_len": ctx.p3_sequence["long_len"],
            "targets": [prompt_public_spec(p) for p in ctx.p3_targets],
            "longs": [prompt_public_spec(p) for p in ctx.p3_longs],
            "warmups": {
                name: prompt_public_spec(prompt)
                for name, prompt in ctx.p3_warmups.items()
            },
        },
    }
    if trace_runner is not None:
        if episodes != 0 or policy not in ("round_robin", "adaptive_round_robin"):
            raise ValueError("trace replay requires a dedicated turn-based run")
        for name in ("target_trigger_tokens", "target_max_tokens", "long_output_tokens"):
            del spec[name]
        spec["prompt_spec"] = {"warmups": spec["prompt_spec"]["warmups"]}
        spec["trace"] = item["trace"]
    _write_json(run_dir / "spec.json", spec)
    try:
        gpu = p1.v04.nvidia_gpu_row(args.gpu)
        apps = p1.nvidia_compute_apps_3060(args.gpu)
        record["gpu_before"] = gpu
        record["apps_before"] = apps
        run_baseline_used = int(gpu.get("used_mib") or 0)
        telemetry = None
        telemetry_error = None
        try:
            telemetry = p1.gpu_telemetry(args.gpu)
        except Exception as exc:
            telemetry_error = f"{type(exc).__name__}: {exc}"
        _write_json(run_dir / "gpu_before.json", {
            "gpu": gpu, "apps": apps, "telemetry": telemetry,
            "telemetry_error": telemetry_error,
        })
    except Exception as exc:
        record["errors"].append(f"GPU 采样失败：{type(exc).__name__}: {exc}")
        record["status"] = "failed_gpu_sampling"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    if not gpu or not gpu.get("uuid"):
        record["errors"].append("GPU 采样未返回有效行")
        record["status"] = "failed_gpu_sampling"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    if apps:
        record["errors"].append(
            f"启动前 GPU 上存在计算进程：{apps}")
        record["status"] = "failed_gpu_busy"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    if telemetry_error:
        record["errors"].append(f"GPU telemetry 采样失败：{telemetry_error}")
        record["status"] = "failed_gpu_sampling"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    visibility = p1.check_gpu_visibility(
        args.gpu, env, sys.executable, ctx.repo_root)
    record["gpu_visibility"] = visibility
    if not visibility.get("ok"):
        record["errors"].extend(visibility.get("errors") or [])
        record["status"] = "failed_gpu_visibility"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    port_state = p1.v04.check_port_free(args.host, args.port)
    record["port_check"] = port_state
    if not port_state.get("free"):
        record["errors"].append(f"端口不可用：{port_state}")
        record["status"] = "failed_port_in_use"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    command = p1.build_server_command(
        sys.executable, ctx.server_script, str(ctx.model_path), config)
    record["server_command"] = command
    proc = None
    log_handle = None
    monitor = None
    monitor_started = False
    stop_monitor = threading.Event()
    pgid = None
    rows: list[dict[str, Any]] = []
    episode_manifest: list[dict[str, Any]] = []
    control_tail = SchedulerTail(run_dir / "scheduler.jsonl")
    control_cmd = 0
    old_handlers: dict[int, Any] = {}

    def _handle_signal(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in getattr(p1.v04, "SIGNAL_NAMES", ()):
        try:
            old_handlers[sig] = signal.signal(sig, _handle_signal)
        except Exception:
            pass
    try:
        (run_dir / "rows.jsonl").touch()
        (run_dir / "episodes.jsonl").touch()
        log_handle = (run_dir / "server.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            command, cwd=str(ctx.repo_root), env=env,
            stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        pgid = proc.pid
        record["server_started"] = True
        monitor = threading.Thread(
            target=p1.monitor_gpu,
            args=(run_dir, args.gpu, proc.pid, stop_monitor,
                  time.perf_counter()),
            daemon=True,
        )
        monitor.start()
        monitor_started = True
        readiness = p1.v04.wait_http_ready(
            args.host, args.port, timeout_s=float(args.startup_timeout),
            proc=proc, ready_path=run_dir / "ready.json", pgid=pgid)
        record["startup"] = readiness
        boot_events = p1._read_jsonl(run_dir / "scheduler.jsonl")["items"]
        record["boot"] = next(
            (event for event in boot_events if event.get("e") == "boot"), None)

        # Unified base warmup, identical to the P1/P2 3060 harness.
        for warm_name, max_tokens in (
                ("warmup_short", p1.WARMUP_SHORT_TOKENS),
                ("warmup_long", p1.WARMUP_LONG_OUTPUT_TOKENS)):
            prompt = ctx.p3_warmups[warm_name]
            row = p1.completion_request(
                args.host, args.port, prompt["prompt"], max_tokens,
                timeout_s=float(args.request_timeout))
            row.update({
                "warmup": True,
                "request_kind": "warmup",
                "counted": False,
                "warmup_name": warm_name,
                "input_len": prompt["input_len"],
                "key": prompt["key"],
                "repeat_id": repeat_id,
                "group": group,
                "policy": policy,
                "request_role": "warmup",
                "request_uid": row.get("uid"),
                "episode_id": None,
            })
            rows.append(row)
            _append_jsonl(run_dir / "rows.jsonl", row)
            if (row.get("error")
                    or row.get("steps_delta") not in (0, -1)):
                raise RuntimeError(
                    f"warmup {warm_name} 失败：{row.get('error')} "
                    f"steps_delta={row.get('steps_delta')}")

        if policy == "slack_stealing":
            control_cmd = 1
            _control_write(
                control_path,
                _control_payload(control_cmd, "baseline", item,
                                 episode_id=0, next_episode_id=1))
            ev = _control_ack_event(
                item, control_cmd, control_tail, float(args.request_timeout))
            record["baseline_control"] = {
                "cmd": control_cmd,
                "t": ev.get("t"),
                "retention": ev.get("retention"),
                "after": ev.get("after"),
            }
            start_control_cmd = control_cmd
        else:
            start_control_cmd = None

        if trace_runner is not None:
            record["trace_window"] = trace_runner(args, run_dir)
        for episode_id in range(1, episodes + 1):
            target_prompt = ctx.p3_targets[episode_id - 1]
            long_prompt = ctx.p3_longs[episode_id - 1]
            results: dict[str, Any] = {}

            def target_worker() -> None:
                row = p1.completion_request(
                    args.host, args.port, target_prompt["prompt"],
                    p1.TARGET_MAX_TOKENS,
                    timeout_s=float(args.request_timeout))
                row.update({
                    "request_kind": "target", "counted": True,
                    "input_len": target_prompt["input_len"],
                    "key": target_prompt["key"],
                })
                results["target"] = row

            def long_worker(trigger: dict[str, Any]) -> None:
                row = p1.completion_request(
                    args.host, args.port, long_prompt["prompt"],
                    p1.LONG_CONCURRENT_OUTPUT_TOKENS,
                    timeout_s=float(args.request_timeout))
                row.update({
                    "request_kind": "long", "counted": True,
                    "input_len": long_prompt["input_len"],
                    "key": long_prompt["key"],
                    "trigger": trigger,
                })
                results["long"] = row

            target_thread = threading.Thread(target=target_worker)
            target_thread.start()
            trigger = control_tail.wait_for_target_tokens(
                target_prompt["key"], p1.TARGET_TRIGGER_TOKENS,
                timeout_s=float(args.request_timeout))
            if not trigger.get("ok"):
                raise RuntimeError(f"目标 token 触发失败：{trigger}")
            long_thread = threading.Thread(target=long_worker, args=(trigger,))
            long_thread.start()
            target_thread.join(timeout=float(args.request_timeout))
            long_thread.join(timeout=float(args.request_timeout))
            if target_thread.is_alive() or long_thread.is_alive():
                raise RuntimeError("并发 episode 请求线程超时")
            if "target" not in results or "long" not in results:
                raise RuntimeError(f"episode {episode_id} 请求未完成")
            target_row = results["target"]
            long_row = results["long"]
            target_row["trigger"] = trigger
            _row_metadata(target_row, item=item, role="target",
                          episode_id=episode_id, prompt=target_prompt)
            _row_metadata(long_row, item=item, role="long",
                          episode_id=episode_id, prompt=long_prompt)
            rows.extend([target_row, long_row])
            _append_jsonl(run_dir / "rows.jsonl", target_row)
            _append_jsonl(run_dir / "rows.jsonl", long_row)
            p1._require_measurement_ok(target_row, f"episode {episode_id} target")
            p1._require_measurement_ok(long_row, f"episode {episode_id} long")

            end_control_cmd = None
            if policy == "slack_stealing":
                control_cmd += 1
                end_control_cmd = control_cmd
                next_id = episode_id + 1 if episode_id < episodes else None
                _control_write(
                    control_path,
                    _control_payload(control_cmd, "episode_end", item,
                                     episode_id=episode_id,
                                     next_episode_id=next_id))
                _control_ack_event(
                    item, control_cmd, control_tail,
                    float(args.request_timeout))

            events = _read_events(run_dir / "scheduler.jsonl")
            target_stats, target_metrics, target_errors = _episode_stats(
                events, target_row, budget, mode, policy, "target")
            long_stats, long_metrics, long_errors = _episode_stats(
                events, long_row, budget, mode, policy, "long")
            # A scheduler token shortfall is a correctness failure, not a
            # benign tolerance: the first P3 pilot's B run dropped the second
            # target token (2326) while the client text happened to remain
            # equal.  Record the shortfall and let validation fail; never
            # erase the scheduler-token error merely because client text
            # matched.
            target_scheduler_tokens = int(target_stats.get("token_count") or 0)
            shortfall = int(p1.TARGET_MAX_TOKENS) - target_scheduler_tokens
            target_row["stats"] = target_stats
            target_row["metrics"] = target_metrics
            long_row["stats"] = long_stats
            long_row["metrics"] = long_metrics
            errors = list(target_errors) + list(long_errors)
            if errors:
                record["errors"].extend(
                    f"episode {episode_id} {err}" for err in errors)
            manifest = {
                "repeat_id": repeat_id,
                "episode_id": episode_id,
                "group": group,
                "policy": policy,
                "mode": mode,
                "budget": budget,
                "slo_ms": slo_ms,
                "retention": retention,
                "target_uid": target_row.get("uid"),
                "long_uid": long_row.get("uid"),
                "target_key": target_prompt["key"],
                "long_key": long_prompt["key"],
                "target_input_len": target_prompt["input_len"],
                "long_input_len": long_prompt["input_len"],
                "target_first_token": target_prompt["first_token_id"],
                "long_first_token": long_prompt["first_token_id"],
                "start_control_cmd": start_control_cmd,
                "end_control_cmd": end_control_cmd,
                "target_prefix_matched": target_stats.get("prefix_matched"),
                "long_prefix_matched": long_stats.get("prefix_matched"),
                "target_output_tokens": target_stats.get("token_count"),
                "long_output_tokens": long_stats.get("token_count"),
                "target_scheduler_token_shortfall": shortfall,
                "target_client_text_sha256": target_row.get("text_sha256"),
                "target_client_text_chars": target_row.get("text_chars"),
                "target_client_content_chunks": target_row.get("content_chunks"),
                "long_client_text_sha256": long_row.get("text_sha256"),
                "long_client_text_chars": long_row.get("text_chars"),
                "validation_errors": errors,
            }
            episode_manifest.append(manifest)
            _append_jsonl(run_dir / "episodes.jsonl", manifest)
            start_control_cmd = end_control_cmd
            if errors:
                raise RuntimeError(
                    f"episode {episode_id} 正确性/缓存校验失败：{errors}")
    except BaseException as exc:
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        record["status"] = "failed"
    finally:
        for sig in old_handlers:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass
        try:
            stop_monitor.set()
            cleanup = None
            if proc is not None and pgid is not None:
                try:
                    cleanup = p1._cleanup_process_and_gpu(
                        proc, pgid, args.gpu, run_baseline_used)
                except BaseException as exc:
                    cleanup = {
                        "released": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    record["errors"].append(
                        f"cleanup: {type(exc).__name__}: {exc}")
            record["cleanup"] = cleanup
            if monitor is not None and monitor_started:
                try:
                    monitor.join(timeout=5.0)
                except BaseException as exc:
                    record["errors"].append(
                        f"monitor_join: {type(exc).__name__}: {exc}")
            if log_handle is not None:
                try:
                    log_handle.close()
                except Exception:
                    pass
            record["gpu_summary"] = p1._gpu_summary(run_dir)
            record["log_facts"] = p1._server_log_facts(run_dir)
            # A continuous stream can have millions of events. The replay
            # analyzer checks them line by line after service cleanup.
            scheduler_jsonl = (p1._read_jsonl(run_dir / "scheduler.jsonl")
                               if trace_runner is None else {"deferred": True})
            record["scheduler_jsonl"] = {
                **({"deferred": True} if trace_runner is not None else {}),
                "missing": scheduler_jsonl.get("missing"),
                "bad_lines": scheduler_jsonl.get("bad_lines"),
                "bad_detail": (scheduler_jsonl.get("bad_detail") or [])[:5],
            }
            # Enriched row log keeps the raw rows.jsonl untouched.
            try:
                with (run_dir / "rows.enriched.jsonl").open(
                        "w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(
                            row, ensure_ascii=False, separators=(",", ":")) + "\n")
            except Exception as exc:
                record["errors"].append(
                    f"rows_enriched_write: {type(exc).__name__}: {exc}")
            if record["status"] == "started":
                record["status"] = (
                    "done" if not record["errors"] else "done_with_errors")
            record["episodes"] = episode_manifest
            record["finished_unix"] = time.time()
            _write_json(run_dir / "run.json", record)
        except BaseException as cleanup_exc:
            record.setdefault("errors", []).append(
                f"cleanup: {type(cleanup_exc).__name__}: {cleanup_exc}")
            record["status"] = "failed"
            record["finished_unix"] = time.time()
            try:
                _write_json(run_dir / "run.json", record)
            except Exception:
                pass
        finally:
            for sig, handler in old_handlers.items():
                try:
                    signal.signal(sig, handler)
                except Exception:
                    pass
    is_ok = record["status"] == "done" and not record["errors"]
    if is_ok and record.get("cleanup") and not record["cleanup"].get("released"):
        record["status"] = "failed_cleanup"
        record["errors"].append("GPU/进程清理未确认释放")
        _write_json(run_dir / "run.json", record)
        is_ok = False
    record["_ok"] = is_ok
    _write_json(run_dir / "run.json", record)
    return record


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gpu", required=True, help="nvidia-smi GPU UUID")
    parser.add_argument("--model", required=True, help="本地模型快照目录")
    parser.add_argument("--out", required=True, help="实验根目录")
    parser.add_argument("--phase", default="pilot",
                        help="phase 目录名，例如 pilot/formal")
    parser.add_argument("--profile", choices=P34_PROFILES,
                        default="p3.1",
                        help="实验分组配置：p3.1 为 A/B/C/D；p3.2 为 "
                             "A/B/C；p3.4、p3.5 为 A/B/C/D 2×2")
    parser.add_argument("--groups", default="A,B,C,D")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--prompt-episodes", type=int, default=30)
    parser.add_argument("--slo-ms", type=float, default=50.0)
    parser.add_argument("--long-tokens", type=int, default=3000)
    parser.add_argument("--repo-root", default=str(p1.REPO_ROOT))
    parser.add_argument("--minisgl-root", default=None)
    parser.add_argument("--server-script", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1919)
    parser.add_argument("--num-pages", type=int, default=12288)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-running-requests", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--only-first", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-going", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run persistent-service episodes")
    _add_common(run)
    run.add_argument("--scheduler-groups", default=None,
                     help=argparse.SUPPRESS)
    analyze = sub.add_parser("analyze", help="analyze a run root")
    analyze.add_argument("--in", dest="input", required=True)
    return parser


def run_experiment(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    phase_dir = out / args.phase
    if phase_dir.exists() and any(phase_dir.iterdir()):
        if not args.resume:
            raise SystemExit(f"phase 目录已存在且非空，拒绝覆盖：{phase_dir}")
    phase_dir.mkdir(parents=True, exist_ok=True)
    p1._check_provenance(args, out)
    group_config = profile_group_config(args.profile)
    groups = _parse_groups(args.groups, group_config)
    if args.repeats <= 0 or args.episodes <= 0:
        raise SystemExit("repeats/episodes 必须为正")
    slo_ms = float(args.slo_ms)
    if not math.isfinite(slo_ms) or slo_ms <= 0:
        raise SystemExit("slo_ms 必须为有限正数")
    ctx = P3Context(args)
    ctx.load()
    existing_plan = phase_dir / "plan.json"
    if args.resume and existing_plan.exists():
        plan_payload = json.loads(existing_plan.read_text(encoding="utf-8"))
        plan = list(plan_payload.get("items") or [])
        if not plan:
            raise SystemExit("resume 的 plan.json 没有 items")
    else:
        plan = build_plan(
            args.phase, groups, int(args.repeats), int(args.episodes),
            int(args.prompt_episodes), slo_ms, group_config=group_config)
        if args.only_first:
            plan = plan[:1]
        plan_payload = {
            "phase": args.phase,
            "design": (
                "p3.5-repaired-round-robin" if args.profile == "p3.5" else
                "p3.4-adaptive-round-robin" if args.profile == "p3.4"
                else "p3-continuous-online-learning"),
            "experiment_profile": args.profile,
            "created_unix": time.time(),
            "profile": p1.PROFILE_NAME,
            "groups": groups,
            "repeats": int(args.repeats),
            "episodes": int(args.episodes),
            "prompt_episodes": int(args.prompt_episodes),
            "slo_ms": slo_ms,
            "items": plan,
        }
        _write_json(existing_plan, plan_payload)
    _write_json(phase_dir / "prompt_spec.json", {
        "target_len": ctx.p3_sequence["target_len"],
        "long_len": ctx.p3_sequence["long_len"],
        "warmups": {
            name: prompt_public_spec(prompt)
            for name, prompt in ctx.p3_warmups.items()
        },
        "targets": [prompt_public_spec(p) for p in ctx.p3_targets],
        "longs": [prompt_public_spec(p) for p in ctx.p3_longs],
    })
    results: list[dict[str, Any]] = []
    for item in plan:
        run_dir = phase_dir / run_dir_name(item)
        if args.resume and (run_dir / "run.json").exists():
            try:
                old = json.loads((run_dir / "run.json").read_text(
                    encoding="utf-8"))
                if old.get("status") == "done" and not old.get("errors"):
                    old["_ok"] = True
                    results.append(old)
                    continue
            except Exception:
                pass
        result = run_repeat(item, ctx, phase_dir, None)
        results.append(result)
        if not result.get("_ok"):
            # --keep-going may continue past a request/measurement failure,
            # but never past an unconfirmed GPU/process release or a failed
            # pre-start GPU/port gate.
            if not p1.should_continue_after_failure(result, args.keep_going):
                break
            if str(result.get("status", "")).startswith(
                    ("failed_gpu", "failed_port")):
                break
    all_ok = bool(results) and all(item.get("_ok") for item in results)
    _write_json(phase_dir / "phase.json", {
        "phase": args.phase,
        "finished_unix": time.time(),
        "ok": all_ok,
        "run_count": len(results),
        "runs": [
            {
                "run_name": item.get("run_name"),
                "group": item.get("group"),
                "policy": item.get("policy"),
                "status": item.get("status"),
                "errors": item.get("errors"),
                "warnings": item.get("warnings") or [],
                "episodes": item.get("episodes_requested"),
                "cleanup": item.get("cleanup"),
            }
            for item in results
        ],
    })
    print(json.dumps({
        "phase": args.phase,
        "ok": all_ok,
        "run_count": len(results),
        "results": [
            {
                "run": item.get("run_name"),
                "status": item.get("status"),
                "errors": item.get("errors"),
            }
            for item in results
        ],
    }, ensure_ascii=False))
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return run_experiment(args)
    if args.command == "analyze":
        root = Path(args.input).resolve()
        import p3_analyze
        phase = p3_analyze._resolve_phase(root)
        profile = None
        plan_path = phase / "plan.json"
        if plan_path.exists():
            try:
                profile = json.loads(
                    plan_path.read_text(encoding="utf-8")).get(
                        "experiment_profile")
            except Exception:
                profile = None
        if profile in ("p3.4", "p3.5"):
            import p3_4_analyze
            return p3_4_analyze.analyze(root)
        return p3_analyze.analyze(root)
    raise SystemExit(f"未知 command：{args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

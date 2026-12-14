"""V0.2 端到端负载生成客户端。

只使用标准库做 HTTP/SSE 与计时，运行在实验机 venv 中；tokenizer 从 minisgl
同一入口加载，并复刻 server/api_server.py 的 chat template 应用方式，因此
客户端算出的 request_key（prompt token ids 的 SHA1）与探针在调度器侧记录的
key 完全一致，可以逐请求关联客户端与引擎两侧的延迟。

计时口径（毫秒，见 docs/experiments/v02-baseline.md）：
- ttft_client：从发出 HTTP 请求到收到第一个含 content 的流式 chunk；
- tpot_client：(最后一个 token chunk 时刻 - 第一个 token chunk 时刻) / (token 数 - 1)；
- e2e_client：请求发出到 [DONE] 或连接结束。
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v02_probe import request_key  # noqa: E402

WORDS = tuple(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
    "rho sigma tau upsilon phi chi psi omega server cache batch prefix stream token memory "
    "gpu kernel layer tensor attention query key value decode prefill request response scheduler "
    "queue latency throughput window sample signal vector matrix buffer channel socket thread "
    "process segment block page slot handle router policy metric trace profile baseline warm "
    "cold steady random uniform normal sample count rate ratio ratio limit budget cost gain "
    "proof check review audit test run stage step round cycle loop event record read write "
    "open close start stop pause resume retry fail pass warn error debug info trace log".split()
)


def load_tokenizer(path: str):
    from minisgl.utils import load_tokenizer as _load

    return _load(path)


def _words(rng: random.Random, count: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(count))


def context_text(tokenizer, target_tokens: int, seed: int) -> str:
    """生成稳定、可复现、token 数接近 target 的自然词文本（用于构造 prompt）。

    旧实现每加一个词就重新编码整段文本，构造 1024 token 上下文要上千次编码；
    改为翻倍式批量追加，编码次数降到个位数，同时保持同一 seed 的结果一致。
    """
    rng = random.Random(seed)
    words: list[str] = []
    tokens: list[int] = []
    while len(tokens) < target_tokens:
        batch = max(16, (target_tokens - len(tokens)) // 2)
        words.extend(rng.choice(WORDS) for _ in range(batch))
        tokens = tokenizer.encode(" ".join(words))
    return tokenizer.decode(tokens[:target_tokens])


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    """复刻 server/api_server.py 的 tokenize 路径，保证与引擎侧输入一致。"""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, return_tensors="pt").view(-1).tolist()


class ChatClient:
    def __init__(self, host: str, port: int, model: str, tokenizer, timeout_s: float) -> None:
        self.host = host
        self.port = port
        self.model = model
        self.tokenizer = tokenizer
        self.timeout_s = timeout_s
        self._encode_lock = threading.Lock()

    def ids(self, messages: list[dict]) -> list[int]:
        with self._encode_lock:
            return prompt_ids(self.tokenizer, messages)

    def chat(self, messages: list[dict], max_tokens: int) -> dict:
        ids = self.ids(messages)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "ignore_eos": True,
            "stream": True,
        }
        row = {"key": request_key(ids), "input_len": len(ids), "max_tokens": max_tokens}
        body = json.dumps(payload).encode()
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        start = time.perf_counter()
        first_chunk = None
        first_token = None
        last_token = None
        pieces: list[str] = []
        steps = 0
        sse_events = 0
        finish_chunks = 0
        buffer = b""
        try:
            connection.request("POST", "/v1/chat/completions", body,
                               {"Content-Type": "application/json",
                                "Accept": "text/event-stream"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: "
                                   f"{response.read(4000).decode('utf-8', 'replace')}")
            while True:
                chunk = response.read1(65536)
                if not chunk:
                    break
                now = time.perf_counter()
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line = line.strip()
                    if not line or not line.startswith(b"data:"):
                        continue
                    payload_text = line[5:].strip()
                    if payload_text == b"[DONE]":
                        buffer = b""
                        break
                    item = json.loads(payload_text)
                    choice = item["choices"][0]
                    sse_events += 1
                    if first_chunk is None:
                        first_chunk = now
                    if choice.get("finish_reason") is not None:
                        finish_chunks += 1
                        continue  # 只带 finish_reason 的收尾 chunk，不是新 token
                    # 每个 token 占一个 chunk；特殊 token（如 EOS/think 结束符）的
                    # content 可能为空，但仍然是引擎真实解码的一步，必须计数。
                    steps += 1
                    if first_token is None:
                        first_token = now
                    last_token = now
                    content = (choice.get("delta") or {}).get("content") or ""
                    if content:
                        pieces.append(content)
            done = time.perf_counter()
        finally:
            connection.close()
        text = "".join(pieces)
        row.update(
            ttft_ms=None if first_token is None else (first_token - start) * 1000.0,
            first_chunk_ms=None if first_chunk is None else (first_chunk - start) * 1000.0,
            e2e_ms=(done - start) * 1000.0,
            ntokens=steps,
            sse_events=sse_events,
            finish_chunks=finish_chunks,
            text_chars=len(text),
            # 只保存哈希而不是全文：既能跨档位逐请求比较输出是否一致（贪心解码下
            # 同 prompt 应得到同样 token 序列），又不让结果目录包含大量生成文本。
            text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            tpot_ms=None if first_token is None or steps < 2
            else (last_token - first_token) * 1000.0 / (steps - 1),
            text=text,
        )
        # 上游 overlap 调度在请求收尾时可能多发一个只带 finished 的 ack，客户端会在
        # 收到 finish chunk 后停止读取，于是最后一个 token 的 chunk 丢失；实测表现为
        # 恰少 1 个 token。这里允许 1 个 token 的缺口并显式记录，超过则视为异常。
        delta = steps - max_tokens
        row["steps_delta"] = delta
        if delta > 0 or delta < -1:
            row["error"] = f"token 步数不符：期望 {max_tokens}，实得 {steps}"
        return row


def _run_pool(task, items: list, workers: int) -> list:
    work: queue.Queue = queue.Queue()
    for item in items:
        work.put(item)
    results: list = []
    errors: list[str] = []

    def worker() -> None:
        while True:
            try:
                item = work.get_nowait()
            except queue.Empty:
                return
            try:
                results.append(task(item))
            except Exception as exc:  # 记录后继续，让同一场景的其余请求仍可测量
                errors.append(f"{type(exc).__name__}: {exc}")
                results.append({"index": item[0] if isinstance(item, tuple) else None,
                                "error": errors[-1]})

    threads = [threading.Thread(target=worker) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        print(f"[v02-bench] {len(errors)} 个请求失败：{errors[:3]}", file=sys.stderr)
    return results


def scenario_multiturn(client: ChatClient, spec: dict, emit) -> None:
    seed = spec["seed"]
    turns = spec["turns"]
    user_texts = [context_text(client.tokenizer, spec["context_tokens"], seed)]
    user_texts += [context_text(client.tokenizer, spec["turn_tokens"], seed + 1 + turn)
                   for turn in range(turns - 1)]
    messages: list[dict] = []
    for turn in range(turns):
        messages.append({"role": "user", "content": user_texts[turn]})
        row = client.chat(messages, spec["max_tokens"])
        row.update(index=turn + 1, turn=turn + 1)
        emit(row)
        if row.get("error"):
            return
        messages.append({"role": "assistant", "content": row.pop("text", "")})
        row.pop("text", None)


def scenario_concurrent(client: ChatClient, spec: dict, emit) -> None:
    items = []
    for index in range(spec["requests"]):
        text = f"Request {index}. " + context_text(
            client.tokenizer, spec["context_tokens"], spec["seed"] + 100 + index)
        items.append((index, [{"role": "user", "content": text}]))
    def task(item) -> dict:
        row = client.chat(item[1], spec["max_tokens"])
        row["index"] = item[0]
        return row

    rows = _run_pool(task, items, spec["concurrency"])
    by_index = {row["index"]: row for row in rows if "index" in row}
    for index in range(spec["requests"]):
        row = by_index.get(index, {"index": index, "error": "请求结果缺失"})
        row["turn"] = 1
        emit(row)


def scenario_openloop(client: ChatClient, spec: dict, emit) -> None:
    """持续到达的短请求加上后台长输出请求，用来观察 prefill 优先是否饿死 decode。

    后台请求先启动并在整个场景期间解码；短请求按固定间隔到达，形成"新 turn 不断
    涌入"的开环负载。两者交错执行，因此 decode 步间隔与分流 TPOT 能反映调度策略。
    """
    seed = spec["seed"]
    threads: list[threading.Thread] = []

    def background(index: int) -> None:
        text = (f"Background {index}. "
                + context_text(client.tokenizer, spec["background_input"], seed + 300 + index))
        row = client.chat([{"role": "user", "content": text}], spec["background_output"])
        row.update(index=-(index + 1), turn=1, stream="background")
        emit(row)

    for index in range(spec["background"]):
        thread = threading.Thread(target=background, args=(index,), daemon=True)
        thread.start()
        threads.append(thread)

    started = time.perf_counter()
    for index in range(spec["arrivals"]):
        target = started + index * spec["interval_s"]
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

        def arrival(pos: int = index, at: float = target - started) -> None:
            text = f"Arrival {pos}. " + context_text(
                client.tokenizer, spec["short_input"], seed + 500 + pos)
            row = client.chat([{"role": "user", "content": text}], spec["short_output"])
            row.update(index=pos + 1, turn=pos + 1, stream="arrival",
                       arrival_s=round(at, 3))
            emit(row)

        thread = threading.Thread(target=arrival, daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()


def scenario_reuse(client: ChatClient, spec: dict, emit) -> None:
    contexts = [context_text(client.tokenizer, spec["context_tokens"],
                             spec["seed"] + 200 + index)
                for index in range(spec["contexts"])]
    order = [index for _ in range(spec["repeats"]) for index in range(spec["contexts"])]
    for position, index in enumerate(order):
        row = client.chat([{"role": "user", "content": contexts[index]}], spec["max_tokens"])
        row.update(index=position + 1, turn=position + 1, context=index)
        emit(row)


SCENARIO_FUNCS = {
    "multiturn": scenario_multiturn,
    "concurrent": scenario_concurrent,
    "openloop": scenario_openloop,
    "reuse": scenario_reuse,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="V0.2 端到端负载生成器")
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(spec["tokenizer"])
    client = ChatClient(spec["host"], int(spec["port"]), spec["model"], tokenizer,
                        float(spec.get("timeout_s", 300)))
    (out / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")

    scenario = spec["scenario"]
    rows: list[dict] = []
    started = time.perf_counter()
    measure_start: float | None = None
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log = (out / "client.jsonl").open("x", encoding="utf-8")
    lock = threading.Lock()

    def emit(row: dict) -> None:
        # 开环场景从多个线程并发记录，写入与计数必须互斥。
        record = {"scenario": scenario["name"], **row}
        record["error"] = record.get("error")
        with lock:
            rows.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
        print(f"[v02-bench] {scenario['name']} #{record.get('index')} "
              f"input={record.get('input_len')} "
              f"ttft={record.get('ttft_ms')} ntokens={record.get('ntokens')} "
              f"error={record.get('error')}", flush=True)

    try:
        warmup = spec.get("warmup")
        if warmup:
            warm_client = ChatClient(spec["host"], int(spec["port"]), spec["model"],
                                     tokenizer, float(spec.get("timeout_s", 300)))
            for index in range(warmup["requests"]):
                text = context_text(tokenizer, warmup["context_tokens"],
                                    warmup["seed"] + index)
                row = warm_client.chat([{"role": "user", "content": text}],
                                       warmup["max_tokens"])
                row.pop("text", None)
                emit({**row, "warmup": 1, "index": -(index + 1)})
        # 正式测量窗口从预热结束开始：预热请求的耗时（首次 kernel 编译、分配路径
        # 预热）计入吞吐分母会系统性低估正式吞吐，因此单独记一个窗口。
        measure_start = time.perf_counter()
        SCENARIO_FUNCS[scenario["kind"]](client, scenario, emit)
    finally:
        log.close()
        finished = time.perf_counter()
        wall_s = finished - started
        measure_wall_s = finished - measure_start if measure_start is not None else None
        errors = sum(1 for row in rows if row.get("error"))
        measured = [row for row in rows if not row.get("warmup")]
        (out / "bench.json").write_text(json.dumps({
            "scenario": scenario["name"],
            "started_utc": started_utc,
            "wall_s": round(wall_s, 3),
            "measure_wall_s": None if measure_wall_s is None else round(measure_wall_s, 3),
            "warmup_s": None if measure_wall_s is None else round(wall_s - measure_wall_s, 3),
            "requests": len(rows),
            "measured_requests": len(measured),
            "warmup_requests": len(rows) - len(measured),
            "errors": errors,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        window = (f"measure={measure_wall_s:.2f}s"
                  if measure_wall_s is not None else "measure=n/a")
        print(f"[v02-bench] {scenario['name']} done rows={len(rows)} "
              f"measured={len(measured)} errors={errors} wall={wall_s:.2f}s {window}",
              flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

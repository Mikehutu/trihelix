#!/usr/bin/env python3
"""TriHelix Coding & Agent Reliability Verification Harness.

Exercises a live TriHelix OpenAI-compatible server (`serve`, `serve-cascade3`, `serve-lfm3`)
across the real failure modes that break coding agents and daily IDE workflows:
  1. Health & /v1/models discovery
  2. Stop-sequence enforcement & stripping (non-streaming + SSE streaming)
  3. SSE streaming thinking split (`delta.reasoning_content` vs `delta.content`, no tag leaks)
  4. OpenAI `tools` function-calling roundtrip (non-streaming + streaming + `role="tool"` follow-up + prefix hit)
  5. Multi-turn Python coding & extension with real `python3` execution + prefix cache hit verification

Usage:
  python3 tools/coding_reliability_eval.py --base-url http://127.0.0.1:8081/v1 --suite cascade3
  python3 tools/coding_reliability_eval.py --base-url http://127.0.0.1:8081/v1 --suite qwen4
  python3 tools/coding_reliability_eval.py --base-url http://127.0.0.1:8081/v1 --suite lfm3
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def http_get_json(url: str, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body), (time.perf_counter() - t0) * 1000.0


def http_post_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[list[dict[str, Any]], bool, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    saw_done = False
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[len("data:") :].strip()
            if item == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(item))
    return chunks, saw_done, (time.perf_counter() - t0) * 1000.0


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_python_check(code: str, assertions: str) -> tuple[bool, str]:
    script = f"{code}\n\n{assertions}\nprint('PY_OK')\n"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode == 0 and "PY_OK" in proc.stdout:
        return True, "ok"
    return False, (proc.stderr or proc.stdout).strip()[:400]


def get_cached_tokens(resp: dict[str, Any]) -> int:
    usage = resp.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details.get("cached_tokens"), int):
        return details["cached_tokens"]
    timings = resp.get("timings") or {}
    if isinstance(timings.get("cached_tokens"), int):
        return timings["cached_tokens"]
    return 0


def check_health_and_models(base_url: str) -> tuple[bool, str]:
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    st_h, health = http_get_json(f"{root}/health")
    st_m, models = http_get_json(f"{base_url}/models")
    ok = st_h == 200 and st_m == 200 and bool(models.get("data"))
    model_id = models["data"][0]["id"] if models.get("data") else "none"
    return ok, f"health={health.get('status')} model={model_id}"


def check_stop_sequence(base_url: str, suite: str) -> tuple[bool, str]:
    prompt_msgs = [
        {"role": "system", "content": "Follow instructions literally with no extra text."},
        {"role": "user", "content": "Output the exact list of integers 1 through 10 separated by ', ': 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"},
    ]
    extra: dict[str, Any] = {}
    if suite in ("cascade3", "qwen4"):
        extra["enable_thinking"] = False

    # 1. Non-streaming stop sequence
    _, resp, ms = http_post_json(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": prompt_msgs,
            "temperature": 0.0,
            "max_tokens": 64,
            "stop": [", 6"],
            **extra,
        },
    )
    choice = resp["choices"][0]
    content = (choice["message"].get("content") or "").strip()
    fr = choice.get("finish_reason")
    ok_nonstream = (
        fr == "stop"
        and "5" in content
        and "7" not in content
        and not content.endswith(", 6")
    )

    # 2. Streaming stop sequence
    chunks, saw_done, ms_s = http_post_sse(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": prompt_msgs,
            "temperature": 0.0,
            "max_tokens": 64,
            "stop": [", 6"],
            "stream": True,
            **extra,
        },
    )
    s_content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices")).strip()
    s_fr = next((c["choices"][0].get("finish_reason") for c in reversed(chunks) if c.get("choices") and c["choices"][0].get("finish_reason")), None)
    ok_stream = (
        saw_done
        and s_fr == "stop"
        and "5" in s_content
        and "7" not in s_content
        and not s_content.endswith(", 6")
    )
    return (
        ok_nonstream and ok_stream,
        f"nonstream=({ok_nonstream}, fr={fr}, {ms:.0f}ms, {content!r}) stream=({ok_stream}, fr={s_fr}, {ms_s:.0f}ms, {s_content!r})",
    )


def check_streaming_thinking_split(base_url: str, suite: str) -> tuple[bool, str]:
    chunks, saw_done, ms = http_post_sse(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": [
                {"role": "user", "content": "Compute 17 * 23. Reply with just the final integer."},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": True,
            "enable_thinking": True,
        },
    )
    reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
    content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
    no_leaks = ("<think>" not in content and "</think>" not in content and "</think>" not in reasoning)
    ok = saw_done and len(reasoning.strip()) > 0 and "391" in content and no_leaks
    return (
        ok,
        f"done={saw_done} reasoning_chars={len(reasoning)} content={content.strip()!r} no_leaks={no_leaks} ({ms:.0f}ms)",
    )


def check_tool_calling_roundtrip(base_url: str, suite: str) -> tuple[bool, str]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name, e.g. Helsinki"},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    user_msg = {"role": "user", "content": "What is the current weather in Helsinki? Use the get_weather tool."}

    # 1. Non-streaming tool call
    _, resp1, ms1 = http_post_json(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": [user_msg],
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 512,
            "enable_thinking": False,
        },
    )
    ch1 = resp1["choices"][0]
    tcs = ch1["message"].get("tool_calls") or []
    fr1 = ch1.get("finish_reason")
    ok1 = False
    tc_id = "call_0"
    fn_args_raw = "{}"
    if fr1 == "tool_calls" and len(tcs) >= 1:
        fn = tcs[0].get("function") or {}
        tc_id = tcs[0].get("id") or "call_0"
        fn_args_raw = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            ok1 = fn.get("name") == "get_weather" and "helsinki" in str(parsed_args.get("city", "")).lower()
        except Exception:
            ok1 = False

    # 2. Multi-turn role="tool" follow-up (also checks prefix cache hit!)
    ok2 = False
    cached2 = 0
    ans2 = ""
    ms2 = 0.0
    if ok1:
        _, resp2, ms2 = http_post_json(
            f"{base_url}/chat/completions",
            {
                "model": suite,
                "messages": [
                    user_msg,
                    ch1["message"],
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": "get_weather",
                        "content": json.dumps({"city": "Helsinki", "temperature_c": 4, "condition": "clear"}),
                    },
                ],
                "tools": tools,
                "temperature": 0.0,
                "max_tokens": 256,
                "enable_thinking": False,
            },
        )
        ans2 = (resp2["choices"][0]["message"].get("content") or "").strip()
        cached2 = get_cached_tokens(resp2)
        ok2 = ("4" in ans2 and "helsinki" in ans2.lower() and cached2 > 0)

    # 3. Streaming tool call
    chunks3, saw_done3, ms3 = http_post_sse(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": [user_msg],
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": True,
            "enable_thinking": False,
        },
    )
    stream_tcs: list[dict[str, Any]] = []
    s_fr = None
    for c in chunks3:
        if not c.get("choices"):
            continue
        delta = c["choices"][0].get("delta") or {}
        if delta.get("tool_calls"):
            stream_tcs.extend(delta["tool_calls"])
        if c["choices"][0].get("finish_reason"):
            s_fr = c["choices"][0]["finish_reason"]
    ok3 = saw_done3 and s_fr == "tool_calls" and len(stream_tcs) >= 1 and any(
        (tc.get("function") or {}).get("name") == "get_weather" for tc in stream_tcs
    )

    return (
        ok1 and ok2 and ok3,
        f"nonstream=({ok1}, fr={fr1}, args={fn_args_raw}, {ms1:.0f}ms) followup=({ok2}, cached={cached2}, {ms2:.0f}ms, {ans2[:70]!r}) stream_tc=({ok3}, fr={s_fr}, {ms3:.0f}ms)",
    )


def check_python_coding_multiturn(base_url: str, suite: str) -> tuple[bool, str]:
    sys_msg = {
        "role": "system",
        "content": "You are a senior Python engineer. Return concise, working Python 3 code inside a single ```python code block with no extra commentary or example usage.",
    }
    u1 = {
        "role": "user",
        "content": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping or touching intervals (e.g. [1, 2] and [2, 3] merge to [1, 3]) "
            "and returns them sorted by start. Handle empty input cleanly."
        ),
    }
    extra: dict[str, Any] = {}
    if suite in ("cascade3", "qwen4"):
        extra["enable_thinking"] = False

    _, r1, ms1 = http_post_json(
        f"{base_url}/chat/completions",
        {"model": suite, "messages": [sys_msg, u1], "temperature": 0.0, "max_tokens": 1024, **extra},
    )
    txt1 = r1["choices"][0]["message"].get("content") or ""
    code1 = extract_python_code(txt1)
    ok1, err1 = run_python_check(
        code1,
        "\n".join(
            [
                "assert merge_intervals([]) == []",
                "assert merge_intervals([[5, 7]]) == [[5, 7]]",
                "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]",
                "assert merge_intervals([[4, 5], [1, 4]]) == [[1, 5]]",
                "assert merge_intervals([[1, 10], [2, 3], [4, 8]]) == [[1, 10]]",
                "assert merge_intervals([[-5, -1], [-2, 3], [3, 4]]) == [[-5, 4]]",
            ]
        ),
    )

    u2 = {
        "role": "user",
        "content": (
            "Now add `total_covered_length(intervals: list[list[int]]) -> int` using `merge_intervals` "
            "to return the total length covered by the union of intervals (sum of `end - start`). "
            "Return both functions in one ```python block."
        ),
    }
    _, r2, ms2 = http_post_json(
        f"{base_url}/chat/completions",
        {
            "model": suite,
            "messages": [sys_msg, u1, {"role": "assistant", "content": txt1}, u2],
            "temperature": 0.0,
            "max_tokens": 1024,
            **extra,
        },
    )
    txt2 = r2["choices"][0]["message"].get("content") or ""
    code2 = extract_python_code(txt2)
    cached2 = get_cached_tokens(r2)
    ok2, err2 = run_python_check(
        code2,
        "\n".join(
            [
                "assert total_covered_length([]) == 0",
                "assert total_covered_length([[1, 3], [2, 6], [8, 10]]) == 7",
                "assert total_covered_length([[4, 5], [1, 4]]) == 4",
                "assert total_covered_length([[-5, -1], [-2, 3]]) == 8",
            ]
        ),
    )
    ok = ok1 and ok2 and cached2 > 0
    return (
        ok,
        f"turn1=({ok1}, {ms1:.0f}ms, {err1}) turn2=({ok2}, cached={cached2}, {ms2:.0f}ms, {err2})",
    )


def http_post_anthropic_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[list[tuple[str, dict[str, Any]]], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": "local",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = ""
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur_ev = line[len("event:") :].strip()
            elif line.startswith("data:"):
                payload_s = line[len("data:") :].strip()
                if payload_s:
                    events.append((cur_ev, json.loads(payload_s)))
    return events, (time.perf_counter() - t0) * 1000.0


def check_anthropic_messages_api(base_url: str, suite: str) -> tuple[bool, str]:
    # 1. /v1/messages/count_tokens
    _, cnt_resp, _ = http_post_json(
        f"{base_url}/messages/count_tokens",
        {
            "model": suite,
            "system": [{"type": "text", "text": "Be concise."}],
            "messages": [{"role": "user", "content": "Compute 17 * 23."}],
        },
    )
    tok_count = cnt_resp.get("input_tokens", 0)
    ok_cnt = isinstance(tok_count, int) and tok_count > 5

    # 2. Non-streaming /v1/messages with thinking enabled
    _, r_think, ms_th = http_post_json(
        f"{base_url}/messages",
        {
            "model": suite,
            "max_tokens": 512,
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with just the final integer."}],
        },
    )
    blocks = r_think.get("content") or []
    th_txt = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
    out_txt = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    ok_think = (
        r_think.get("type") == "message"
        and len(th_txt.strip()) > 0
        and "391" in out_txt
        and r_think.get("stop_reason") == "end_turn"
    )

    # 3. Streaming /v1/messages with tools -> tool_use + multi-turn tool_result follow-up
    anth_tools = [
        {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Helsinki"}},
                "required": ["city"],
            },
        }
    ]
    user_q = "What is the current weather in Helsinki? Use the get_weather tool."
    events, ms_st = http_post_anthropic_sse(
        f"{base_url}/messages",
        {
            "model": suite,
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "thinking": {"type": "disabled"},
            "tools": anth_tools,
            "messages": [{"role": "user", "content": user_q}],
        },
    )
    ev_names = [e for e, _ in events]
    tool_id = "toolu_0"
    tool_name = ""
    tool_json = ""
    stop_reason = None
    for ev, data in events:
        if ev == "content_block_start":
            cb = data.get("content_block") or {}
            if cb.get("type") == "tool_use":
                tool_id = cb.get("id") or "toolu_0"
                tool_name = cb.get("name") or ""
        elif ev == "content_block_delta":
            d = data.get("delta") or {}
            if d.get("type") == "input_json_delta":
                tool_json += d.get("partial_json") or ""
        elif ev == "message_delta":
            stop_reason = (data.get("delta") or {}).get("stop_reason")
    ok_stream_tool = (
        "message_start" in ev_names
        and "message_stop" in ev_names
        and stop_reason == "tool_use"
        and tool_name == "get_weather"
        and "helsinki" in tool_json.lower()
    )

    ok_followup = False
    cached_read = 0
    ans_fu = ""
    if ok_stream_tool:
        parsed_in = json.loads(tool_json)
        _, r_fu, _ = http_post_json(
            f"{base_url}/messages",
            {
                "model": suite,
                "max_tokens": 256,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "tools": anth_tools,
                "messages": [
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": tool_id, "name": tool_name, "input": parsed_in}]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": [{"type": "text", "text": json.dumps({"city": "Helsinki", "temperature_c": 4, "condition": "clear"})}],
                            }
                        ],
                    },
                ],
            },
        )
        ans_fu = "".join(b.get("text", "") for b in (r_fu.get("content") or []) if b.get("type") == "text").strip()
        cached_read = (r_fu.get("usage") or {}).get("cache_read_input_tokens", 0)
        ok_followup = ("4" in ans_fu and "helsinki" in ans_fu.lower() and cached_read > 0)

    return (
        ok_cnt and ok_think and ok_stream_tool and ok_followup,
        f"count={tok_count} think=({ok_think}, {len(th_txt)}ch, {ms_th:.0f}ms) stream_tool=({ok_stream_tool}, {tool_name}, {ms_st:.0f}ms) followup=({ok_followup}, cache_read={cached_read}, {ans_fu[:60]!r})",
    )


def check_concurrent_shared_prefix(base_url: str, suite: str) -> tuple[bool, str]:
    from concurrent.futures import ThreadPoolExecutor

    shared_sys = (
        "You are a precise code-review assistant. Answer in one short sentence with the exact number. "
        + " ".join(f"Guideline {i}: keep buffer lengths bounded and check integer overflow." for i in range(1, 35))
    )
    prompts = [
        ("What is 14 + 28? Answer with just the number.", "42"),
        ("What is 9 * 11? Answer with just the number.", "99"),
    ]

    def run_one(q: str) -> tuple[str, int, float]:
        _, r, ms = http_post_json(
            f"{base_url}/chat/completions",
            {
                "model": suite,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": q},
                ],
                "temperature": 0.0,
                "max_tokens": 48,
                "enable_thinking": False,
            },
        )
        return (r["choices"][0]["message"].get("content") or "").strip(), get_cached_tokens(r), ms

    # Warm shared system prompt first, then fire 2 concurrent agents simultaneously!
    _ = run_one("Acknowledge guidelines with OK.")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one, q) for q, _ in prompts]
        outs = [f.result() for f in futs]

    ok0 = prompts[0][1] in outs[0][0]
    ok1 = prompts[1][1] in outs[1][0]
    return (
        ok0 and ok1,
        f"a0=({ok0}, cached={outs[0][1]}, {outs[0][2]:.0f}ms, {outs[0][0]!r}) a1=({ok1}, cached={outs[1][1]}, {outs[1][2]:.0f}ms, {outs[1][0]!r})",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="TriHelix coding & agent reliability test suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--suite", choices=["cascade3", "qwen4", "lfm3"], required=True)
    args = ap.parse_args()

    checks = [
        ("health_and_models", lambda: check_health_and_models(args.base_url)),
        ("stop_sequence", lambda: check_stop_sequence(args.base_url, args.suite)),
    ]
    if args.suite in ("cascade3", "qwen4"):
        checks.append(("streaming_thinking_split", lambda: check_streaming_thinking_split(args.base_url, args.suite)))
        checks.append(("tool_calling_roundtrip", lambda: check_tool_calling_roundtrip(args.base_url, args.suite)))
        checks.append(("anthropic_messages_api", lambda: check_anthropic_messages_api(args.base_url, args.suite)))
    if args.suite == "qwen4":
        checks.append(("concurrent_shared_prefix", lambda: check_concurrent_shared_prefix(args.base_url, args.suite)))
    checks.append(("python_coding_multiturn", lambda: check_python_coding_multiturn(args.base_url, args.suite)))

    passed = 0
    print(f"=== TriHelix Coding Reliability Eval ({args.suite}) @ {args.base_url} ===")
    for name, fn in checks:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"EXCEPTION: {exc}"
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")
        if ok:
            passed += 1

    print(f"Summary ({args.suite}): {passed}/{len(checks)} passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

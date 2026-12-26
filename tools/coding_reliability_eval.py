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

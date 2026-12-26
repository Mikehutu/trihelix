#!/usr/bin/env python3
"""ABBA evidence harness for TriHelix speculation (P0a).

It compares a plain arm (P, no_drafts=true), the current adaptive arm (A) and
an A/A repeat (A2).  Every response must return raw token IDs.  The harness
checks exact token-ID parity, records per-request stats deltas and computes
the A/A spread.  It does not tune the server and does not guess missing data.

Usage:
  python3 tools/spec_ab.py --panel screen --arms P,A,A2
  python3 tools/spec_ab.py --panel dev --arms P,A,A2 --out reports/p0a-dev.json

F2/F3 arms require a server started with TRIHELIX_DFLASH_FIXED_W=N.  Pass
--ack-fixed-width-env to confirm that the running server uses that env.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

PANEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "spec_panel_v1.json")
ARMS = {
    "P": {"no_drafts": True, "label": "plain"},
    "A": {"no_drafts": False, "label": "adaptive"},
    "A2": {"no_drafts": False, "label": "adaptive_repeat"},
    "F2": {"no_drafts": False, "label": "fixed2", "fixed_width": 2},
    "F3": {"no_drafts": False, "label": "fixed3", "fixed_width": 3},
}


def http_json(url, body=None, timeout=180):
    data = None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(base, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            h = http_json(base.rstrip("/") + "/health", timeout=3)
            if h.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def token_hash(ids):
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode("utf-8")).hexdigest()


def get_stats(base):
    try:
        s = http_json(base.rstrip("/") + "/v1/stats", timeout=5)
        return s
    except Exception:
        return {}


def stats_delta(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict):
        return {"available": False}
    out = {}
    for key in ("requests_total", "prefill_tokens_total", "decode_tokens_total", "spec_decode_active"):
        if key in after:
            if key == "spec_decode_active":
                out[key] = after.get(key)
            else:
                out[key] = int(after.get(key, 0)) - int(before.get(key, 0))
    spec = {}
    for k in ("rounds", "offered", "accepted", "verify_rows", "draft_us_total", "verify_us_total", "commit_us_total", "parks", "probes"):
        spec[k] = int(after.get("spec", {}).get(k, 0)) - int(before.get("spec", {}).get(k, 0))
    out["spec"] = spec
    out["available"] = True
    return out


def load_panel(name):
    path = PANEL_PATH if name in ("screen", "dev", "holdout") else name
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if name in ("screen", "dev", "holdout"):
        return name, data.get(name, [])
    if isinstance(data, list):
        return os.path.basename(name), data
    for key in ("dev", "screen", "holdout"):
        if key in data:
            return key, data[key]
    raise SystemExit(f"panel has no prompts: {path}")


def run_leg(args, base, model, item, arm):
    cfg = ARMS[arm]
    body = {
        "model": model,
        "messages": item.get("messages") or [{"role": "user", "content": item.get("prompt", "")}],
        "max_tokens": int(item.get("max_tokens", 192)),
        "temperature": 0,
        "stream": False,
        "return_token_ids": True,
        "no_drafts": bool(cfg["no_drafts"]),
    }
    before = get_stats(base)
    t0 = time.time()
    resp = http_json(base.rstrip("/") + "/v1/chat/completions", body=body, timeout=args.timeout)
    wall = time.time() - t0
    after = get_stats(base)
    ids = resp.get("token_ids")
    if ids is None:
        raise RuntimeError(f"response has no token_ids for arm {arm} prompt {item.get('id')}")
    ids = [int(x) for x in ids]
    text = ""
    try:
        text = resp["choices"][0]["message"].get("content") or ""
    except Exception:
        pass
    timings = resp.get("timings", {})
    usage = resp.get("usage", {})
    tps = timings.get("predicted_per_second")
    if tps is None and timings.get("predicted_ms"):
        tps = 1000.0 * float(usage.get("completion_tokens", len(ids))) / float(timings["predicted_ms"])
    return {
        "prompt_id": item.get("id"),
        "class": item.get("class", "unknown"),
        "arm": arm,
        "wall_s": round(wall, 3),
        "content": text,
        "token_ids": ids,
        "token_sha256": token_hash(ids),
        "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
        "usage": usage,
        "timings": timings,
        "tps": tps,
        "stats_delta": stats_delta(before, after),
    }


def main():
    ap = argparse.ArgumentParser(description="P0a ABBA token-ID parity and A/A harness")
    ap.add_argument("--url", default="http://127.0.0.1:18099")
    ap.add_argument("--model", default=None)
    ap.add_argument("--panel", default="screen", help="screen|dev|holdout|path")
    ap.add_argument("--arms", default="P,A,A2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--blocks", type=int, default=2, choices=(1, 2))
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--restart-cmd", default=None, help="shell command that starts the server; {arm} is substituted")
    ap.add_argument("--ack-fixed-width-env", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a}; choose from {', '.join(ARMS)}")
    if any(a in ("F2", "F3") for a in arms) and not args.ack_fixed_width_env:
        raise SystemExit("F2/F3 need a server started with TRIHELIX_DFLASH_FIXED_W=N; pass --ack-fixed-width-env after checking it")

    panel_name, prompts = load_panel(args.panel)
    if args.max_prompts:
        prompts = prompts[: args.max_prompts]
    base = args.url.rstrip("/")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model = args.model
    if model is None:
        try:
            model = http_json(base + "/v1/models", timeout=5)["data"][0]["id"]
        except Exception:
            model = "unknown"

    # Palindrome arm order cancels drift; block 2 reverses prompt order.
    arm_seq = arms + list(reversed(arms))
    blocks = [prompts, list(reversed(prompts))][: args.blocks]
    rows = []
    if args.dry_run:
        print(json.dumps({"panel": panel_name, "model": model, "arms": arms, "arm_seq": arm_seq, "blocks": len(blocks), "prompts": len(prompts), "legs": len(blocks) * len(prompts) * len(arm_seq)}, indent=2))
        return 0

    proc = None
    log_path = args.out + ".server.log" if args.out else "/tmp/spec_ab_server.log"
    for bi, block in enumerate(blocks):
        for item in block:
            for arm in arm_seq:
                if args.restart_cmd:
                    if proc is not None:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=10)
                        except Exception:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except Exception:
                                pass
                    cmd = args.restart_cmd.format(arm=arm, url=base)
                    # restart-cmd is a user-supplied server command template; shell=True is intentional.
                    with open(log_path, "ab") as lf:
                        proc = subprocess.Popen(cmd, shell=True, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)
                    if not wait_health(base, timeout=300):
                        raise SystemExit(f"server did not become healthy for arm {arm}; see {log_path}")
                row = run_leg(args, base, model, item, arm)
                row["block"] = bi + 1
                rows.append(row)
                print(f"[block {bi+1}] {item.get('id')} {arm}: {row['tps']} tok/s ids={len(row['token_ids'])} sha={row['token_sha256'][:12]}", flush=True)
                if args.out:
                    with open(args.out + ".jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass

    # Parity and A/A checks.
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], {}).setdefault(r["arm"], []).append(r["token_ids"])
    mismatches = []
    for pid, d in by_prompt.items():
        ref = d.get("P", [None])[0]
        for arm in arms:
            if arm == "P":
                continue
            for ids in d.get(arm, []):
                if ref is not None and ids != ref:
                    mismatches.append({"prompt_id": pid, "arm": arm, "expected": ref, "got": ids})
    # Per-prompt A/A spread (max over pairs of A and A2 legs).
    aa_spreads = []
    if "A" in arms and "A2" in arms:
        for pid, d in by_prompt.items():
            a_vals = [r["tps"] for r in rows if r["prompt_id"] == pid and r["arm"] == "A" and r["tps"]]
            a2_vals = [r["tps"] for r in rows if r["prompt_id"] == pid and r["arm"] == "A2" and r["tps"]]
            if a_vals and a2_vals:
                m = (statistics.mean(a_vals) + statistics.mean(a2_vals)) / 2.0
                if m > 0:
                    aa_spreads.append(abs(statistics.mean(a_vals) - statistics.mean(a2_vals)) / m)
    pooled = {}
    for arm in arms:
        vals = [r["tps"] for r in rows if r["arm"] == arm and r["tps"]]
        if vals:
            pooled[arm] = {"mean_tps": round(statistics.mean(vals), 3), "median_tps": round(statistics.median(vals), 3), "n": len(vals)}
    aa_pooled = None
    if "A" in pooled and "A2" in pooled:
        m = (pooled["A"]["mean_tps"] + pooled["A2"]["mean_tps"]) / 2.0
        if m > 0:
            aa_pooled = round(abs(pooled["A"]["mean_tps"] - pooled["A2"]["mean_tps"]) / m, 4)

    receipt = {
        "tool": "spec_ab.py",
        "version": "P0a",
        "panel": panel_name,
        "model": model,
        "arms": arms,
        "arm_sequence": arm_seq,
        "blocks": len(blocks),
        "requests": len(rows),
        "fresh_process_per_leg": bool(args.restart_cmd),
        "token_parity": {"ok": len(mismatches) == 0, "mismatches": mismatches[:5], "mismatch_count": len(mismatches)},
        "aa": {"pooled_rel_spread": aa_pooled, "max_prompt_rel_spread": round(max(aa_spreads), 4) if aa_spreads else None, "spreads": [round(x, 4) for x in aa_spreads]},
        "pooled": pooled,
        "rows": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2, ensure_ascii=False)
    else:
        print(json.dumps({k: receipt[k] for k in ("panel", "model", "arms", "requests", "token_parity", "aa", "pooled")}, indent=2))
    ok = len(mismatches) == 0
    if aa_pooled is not None:
        ok = ok and aa_pooled <= 0.015 and (not aa_spreads or max(aa_spreads) <= 0.03)
    print(f"RESULT parity_ok={len(mismatches)==0} aa_pooled={aa_pooled} aa_max_prompt={round(max(aa_spreads),4) if aa_spreads else None} gate_ok={ok}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

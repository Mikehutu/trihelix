# Speculation Evidence Gates (P0a)

Status: P0a is additive. It does not change the decode controller.
It adds measurement endpoints and request flags. It adds a parity harness.

## P0a surface

### `GET /v1/stats`

Per-process counters. One server process has one counter set.
Fields:

- `oecp_version`: `"1.0"`.
- `mode`: `"native"`.
- `spec_decode_active`: `true` only when the last completed request offered at least one draft.
  It is `false` for a `no_drafts` request and for a parked request.
- `requests_total`, `prefill_tokens_total`, `decode_tokens_total`.
- `spec.rounds`, `spec.offered`, `spec.accepted`, `spec.verify_rows`.
- `spec.draft_us_total`, `spec.verify_us_total`, `spec.commit_us_total`.
- `spec.parks`, `spec.probes`.
- `cache.prefix_hits`, `cache.prefix_tokens_reused`, `cache.state_exports`, `cache.state_imports`.

Unmeasured counters are `0`. They are never guessed.
`parks` and `probes` stay `0` until P0b adds the controller.
Cache counters stay `0` until P1/P3 adds cache telemetry.

### Request flags

- `no_drafts: true` disables speculation for that request only.
  It skips suffix lookup, DFlash2, MTP and n-gram drafting.
  It does not change server config.
  A plain run must report `spec.offered == 0` and `spec_decode_active == false`.
- `return_token_ids: true` adds raw generated token IDs in order.
  Non-stream: top-level `token_ids` array.
  Stream: final chunk carries `token_ids`.
  Alias `return_tokens` is accepted.
  IDs cover the full generated stream.

### Harness: `tools/spec_ab.py`

Run the screen panel:

```bash
python3 tools/spec_ab.py --panel screen --arms P,A,A2 --out reports/p0a-screen.json
```

`P` is plain (`no_drafts=true`). `A` is the default adaptive path.
`A2` is an A/A repeat of `A`.
Arm order is a palindrome. Block 2 reverses prompt order.
Use `--restart-cmd` to start a fresh server process for each leg.

`F2` and `F3` need a server started with `TRIHELIX_DFLASH_FIXED_W=2` or `3`.
Confirm the env before using `--ack-fixed-width-env`.

The harness writes:

- `<out>`: receipt JSON with parity, A/A spread and pooled tok/s.
- `<out>.jsonl`: one row per request with token IDs, hash, timing and stats delta.

Per-round width trace is not in P0a. It lands in P0b with the controller.
P0a records per-request stats deltas.

## Panels

`tests/spec_panel_v1.json` is frozen. Do not edit it after a run.
It has:

- `screen`: 6 prompts. Use this for the G0 decision.
- `dev`: 12 prompts. Use this for tuning.
- `holdout`: 24 prompts. Use this once for promotion.

Classes: `high` (code/JSON/regex), `low` (prose/translation), `trap` (repetition/counting).

## Acceptance gates

P0a is done when all of these hold:

1. `zig build test --summary all` passes with 0 failures.
2. A `no_drafts` request reports `offered=0` and `spec_decode_active=false`.
3. Returned `token_ids` detokenize to exactly the returned text.
4. `P`, `A` and `A2` token IDs match for every prompt in the panel.
5. A/A pooled spread is at most `1.5%`.
6. A/A per-prompt spread is at most `3%`.

## G0 build gate (before P0b)

Run on the native HX 370. Use the screen panel.

```bash
python3 tools/spec_ab.py --panel screen --arms P,A,A2 --out reports/g0-adaptive.json
# restart the server with TRIHELIX_DFLASH_FIXED_W=2, then:
python3 tools/spec_ab.py --panel screen --arms F2 --ack-fixed-width-env --out reports/g0-f2.json
# restart the server with TRIHELIX_DFLASH_FIXED_W=3, then:
python3 tools/spec_ab.py --panel screen --arms F3 --ack-fixed-width-env --out reports/g0-f3.json
```

Stop after P0a when both are true:

- Baseline `A` is at least `0.98x` plain `P` on low-class prompts (pooled).
- Baseline `A` is within `2%` of the best fixed width on high-class prompts.

Otherwise proceed to P0b.

## Promotion gate (native HX 370, 24-prompt holdout)

- 0 token-ID mismatches.
- `D >= 1.03x A` pooled in both ABBA orders.
- Gain is at least `2x` the A/A spread.
- Bootstrap 95% CI excludes 0.
- Low class: `>= 0.98x P` pooled, every prompt median `>= 0.97x P`.
- High class: `>= 0.98x A`.

## Licence

TriHelix stays pure Zig and MIT. No Apache-2.0 code is copied.
NeuralSplice is credited in `CREDITS.md` as a pattern source.
Independent implementation. Code was read, so do not call it clean-room.

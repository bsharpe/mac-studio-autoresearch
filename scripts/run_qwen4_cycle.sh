#!/usr/bin/env bash
set -euo pipefail

# Hard 5-minute (300s) wall-clock cap per Qwen4 autoresearch test & benchmark cycle.
RAW_CAP="${MAX_CYCLE_SECONDS:-300}"
if ! [[ "$RAW_CAP" =~ ^[1-9][0-9]{0,2}$ ]] || (( RAW_CAP > 300 )); then
  echo "ERROR: MAX_CYCLE_SECONDS must be a decimal integer in 1..=300 (got: ${RAW_CAP})" >&2
  exit 2
fi
export MAX_CYCLE_SECONDS="$RAW_CAP"

# Optional positional argument selects a symlink name strictly under ./models/<name>.
# Never accepts paths or env-var path overrides (zero-config symlink contract).
MODEL_NAME="${1:-qwen4-35b-a3b-4bit}"
if [[ -z "$MODEL_NAME" || "$MODEL_NAME" == "." || "$MODEL_NAME" == ".." || "$MODEL_NAME" == *"/"* || "$MODEL_NAME" == *"\\"* ]]; then
  echo "ERROR: model name must be a single symlink name under ./models/<name> (got: ${MODEL_NAME})" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p results

START_TS="$(date +%s)"
CYCLE_STAMP="$(date +%Y%m%d-%H%M%S)"
CYCLE_JSON="results/qwen4-cycle-${CYCLE_STAMP}.json"
LATEST_MD="results/qwen4-latest.md"

if (( MAX_CYCLE_SECONDS >= 20 )); then
  KILL_AFTER=5
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 10 ))
else
  KILL_AFTER=1
  INNER_CAP=$MAX_CYCLE_SECONDS
fi

remaining_secs() {
  local now elapsed rem
  now="$(date +%s)"
  elapsed=$(( now - START_TS ))
  rem=$(( INNER_CAP - elapsed ))
  if (( rem < 0 )); then rem=0; fi
  echo "$rem"
}

run_bounded() {
  local rem
  rem="$(remaining_secs)"
  if (( rem <= 0 )); then
    return 124
  fi
  /usr/bin/timeout -k "$KILL_AFTER" "$rem" "$@"
}

HW_MODEL="$(sysctl -n hw.model 2>/dev/null || echo unknown)"
WIRED_LIMIT_MB="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo unknown)"
GIT_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
GIT_SHORT="$(git rev-parse --short HEAD 2>/dev/null || true)"
if [[ -n "$(git status --porcelain 2>/dev/null || true)" ]]; then
  GIT_DIRTY=true
else
  GIT_DIRTY=false
fi

MODEL_SYMLINK="models/${MODEL_NAME}"
MODEL_SNAP=""
if [[ -L "$MODEL_SYMLINK" ]]; then
  MODEL_SNAP="$(basename "$(readlink "$MODEL_SYMLINK")")"
fi

BUILD_ST="pending"
UNIT_ST="pending"
METAL_ST="pending"
INSPECT_ST="pending"
PARITY_ST="pending"
BENCH_ST="pending"
IS_REAL_MODEL=false
FAILURE_MSG=""
TIMED_OUT=false
EXIT_CODE=0

PROBE_JSON="null"
INSPECT_JSON="null"
PARITY_JSON="null"
BENCH_JSON="null"

publish_receipt() {
  local now_ts elapsed_s tmp_json tmp_md
  now_ts="$(date +%s)"
  elapsed_s=$(( now_ts - START_TS ))
  tmp_json="results/.qwen4-cycle-${CYCLE_STAMP}.json.tmp.$$"
  tmp_md="results/.qwen4-latest.md.tmp.$$"

  jq -n \
    --arg timestamp "$CYCLE_STAMP" \
    --argjson timestamp_unix "$now_ts" \
    --argjson deadline_seconds "$MAX_CYCLE_SECONDS" \
    --argjson elapsed_seconds "$elapsed_s" \
    --argjson timed_out "$TIMED_OUT" \
    --argjson exit_code "$EXIT_CODE" \
    --arg failure "$FAILURE_MSG" \
    --argjson is_real_model "$IS_REAL_MODEL" \
    --arg hw_model "$HW_MODEL" \
    --arg wired_limit_mb "$WIRED_LIMIT_MB" \
    --arg git_sha "$GIT_SHA" \
    --arg git_short "$GIT_SHORT" \
    --argjson git_dirty "$GIT_DIRTY" \
    --arg model_symlink "$MODEL_SYMLINK" \
    --arg model_snap "$MODEL_SNAP" \
    --arg build_st "$BUILD_ST" \
    --arg unit_st "$UNIT_ST" \
    --arg metal_st "$METAL_ST" \
    --arg inspect_st "$INSPECT_ST" \
    --arg parity_st "$PARITY_ST" \
    --arg bench_st "$BENCH_ST" \
    --argjson probe "$PROBE_JSON" \
    --argjson inspect "$INSPECT_JSON" \
    --argjson parity "$PARITY_JSON" \
    --argjson bench "$BENCH_JSON" \
    '{
      schema_version: 2,
      timestamp: $timestamp,
      timestamp_unix: $timestamp_unix,
      mode: "qwen4-metal4-real-cycle",
      is_real_model: $is_real_model,
      context_length: (if $bench != null then $bench.max_seq_len else null end),
      kv_precision: (if $bench != null then $bench.kv_precision else (if $inspect != null then $inspect.kv_precision else "NOT VALIDATED" end) end),
      deadline_seconds: $deadline_seconds,
      elapsed_seconds: $elapsed_seconds,
      timed_out: $timed_out,
      exit_code: $exit_code,
      failure: (if ($failure | length) > 0 then $failure else null end),
      hardware: {
        hardware_contract: "Metal 4+ & Apple GPU Family 9+ & working-set fit",
        observed_model: $hw_model,
        iogpu_wired_limit_mb: $wired_limit_mb
      },
      revision: {
        git_sha: (if ($git_sha | length) > 0 then $git_sha else null end),
        git_short_sha: (if ($git_short | length) > 0 then $git_short else null end),
        git_dirty: $git_dirty,
        model_symlink: $model_symlink,
        model_snapshot: (if ($model_snap | length) > 0 then $model_snap else null end)
      },
      stages: {
        build: $build_st,
        unit_tests: $unit_st,
        metal4_probe: $metal_st,
        inspect_model: $inspect_st,
        golden_parity: $parity_st,
        real_decode_bench: $bench_st
      },
      metal4_probe: $probe,
      inspect_model: $inspect,
      golden_parity: $parity,
      real_decode_bench: $bench
    }' > "$tmp_json"
  mv "$tmp_json" "$CYCLE_JSON"

  local bw_gbps="n/a" arena_gib="n/a" ple_gib="n/a" kv_kib="n/a" top1="n/a" min_cos="n/a" cold_s="n/a" wall_tps="n/a" gpu_tps="n/a" eff_gbps="n/a" pct_peak="n/a"
  if [[ "$PROBE_JSON" != "null" ]]; then
    bw_gbps="$(printf '%s' "$PROBE_JSON" | jq -r '.bandwidth_256mib.bandwidth_gbps | (. * 10 | round / 10)')"
  fi
  if [[ "$INSPECT_JSON" != "null" ]]; then
    arena_gib="$(printf '%s' "$INSPECT_JSON" | jq -r '.memory_budget.active_weight_gib | (. * 100 | round / 100)')"
    ple_gib="$(printf '%s' "$INSPECT_JSON" | jq -r '.memory_budget.ple_ngram_gib | (. * 100 | round / 100)')"
    kv_kib="$(printf '%s' "$INSPECT_JSON" | jq -r '.memory_budget.kv_bytes_per_token_fp16 / 1024')"
  fi
  if [[ "$PARITY_JSON" != "null" ]]; then
    top1="$(printf '%s' "$PARITY_JSON" | jq -r '"\(.total_top1_exact)/\(.total_steps)"')"
    min_cos="$(printf '%s' "$PARITY_JSON" | jq -r '.min_topk_cosine_sim | (. * 1000000 | round / 1000000)')"
  fi
  if [[ "$BENCH_JSON" != "null" ]]; then
    cold_s="$(printf '%s' "$BENCH_JSON" | jq -r '.cold_load_s | (. * 1000 | round / 1000)')"
    wall_tps="$(printf '%s' "$BENCH_JSON" | jq -r '.decode_tps_wall | (. * 10 | round / 10)')"
    gpu_tps="$(printf '%s' "$BENCH_JSON" | jq -r '.decode_tps_gpu | (. * 10 | round / 10)')"
    eff_gbps="$(printf '%s' "$BENCH_JSON" | jq -r '.effective_bandwidth_gbps | (. * 10 | round / 10)')"
    pct_peak="$(printf '%s' "$BENCH_JSON" | jq -r '.pct_of_546gbps | (. * 10 | round / 10)')"
  fi

  cat > "$tmp_md" <<EOF
# Latest Qwen4 Autoresearch Cycle Receipt

- **Timestamp:** \`${CYCLE_STAMP}\`
- **Status:** \`$( (( EXIT_CODE == 0 )) && echo PASS || echo FAIL )\` (exit \`${EXIT_CODE}\`, elapsed \`${elapsed_s}s / ${MAX_CYCLE_SECONDS}s\`)
- **Real Model Executed:** \`${IS_REAL_MODEL}\` (\`Qwen4-35B-A3B\` 4-bit MLX, strict 16-bit \`bfloat16\` KV @ 128k, \`${kv_kib} KiB/tok\`)
- **Hardware:** \`${HW_MODEL}\` (\`iogpu.wired_limit_mb=${WIRED_LIMIT_MB}\`)
- **Git Revision:** \`${GIT_SHORT:-uncommitted}\` (dirty=\`${GIT_DIRTY}\`)
- **Model Symlink:** \`${MODEL_SYMLINK}\` -> \`${MODEL_SNAP:-missing}\`
- **Receipt JSON:** \`${CYCLE_JSON}\`

| Stage | Status |
| :--- | :--- |
| Build (\`cargo build --release\`) | \`${BUILD_ST}\` |
| Unit Tests (\`cargo test --release\`) | \`${UNIT_ST}\` |
| Metal 4 Probe (\`studio probe\`) | \`${METAL_ST}\` |
| Qwen4 Schema Inspect (\`studio inspect-model --model ${MODEL_NAME}\`) | \`${INSPECT_ST}\` |
| Golden Logit Parity (\`studio parity --model ${MODEL_NAME}\`) | \`${PARITY_ST}\` |
| Real 128k-KV Decode Bench (\`studio bench --model ${MODEL_NAME}\`) | \`${BENCH_ST}\` |

## Qwen4 Measurements
| Metric | Value |
| :--- | ---: |
| **Wired GPU Active Weights / PLE n-gram mmap** | \`${arena_gib} GiB\` / \`${ple_gib} GiB\` |
| **Cold Load (18.39 GiB arena + 128k 16-bit KV)** | **\`${cold_s} s\`** |
| **Single-Stream Decode TPS (wall, 256 tok)** | **\`${wall_tps} tok/s\`** |
| **Single-Stream Decode TPS (GPU)** | **\`${gpu_tps} tok/s\`** (\`${eff_gbps} GB/s\`, \`${pct_peak}%\` of 546 GB/s) |
| **Golden Top-1 Exact Match / Min Cosine** | **\`${top1}\`** (\`cos=${min_cos}\`) |
| **Metal 4 Streaming Bandwidth (256 MiB × 8)** | \`${bw_gbps} GB/s\` |
EOF

  if [[ -n "$FAILURE_MSG" ]]; then
    printf '\n## Failure\n\n`%s`\n' "$FAILURE_MSG" >> "$tmp_md"
  fi
  mv "$tmp_md" "$LATEST_MD"
}

trap 'publish_receipt' EXIT

echo "[1/6] Building release workspace (Rust + Metal 4 bridge + offline .metallib) ..."
if run_bounded cargo build --release --workspace; then
  BUILD_ST="pass"
else
  rc=$?
  BUILD_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="cargo build --release failed (rc=${rc})"
  exit "$rc"
fi

echo "[2/6] Running release unit tests ..."
if run_bounded cargo test --release --workspace; then
  UNIT_ST="pass"
else
  rc=$?
  UNIT_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="cargo test --release failed (rc=${rc})"
  exit "$rc"
fi

echo "[3/6] Running Metal 4 GPU probe ..."
if PROBE_OUT="$(run_bounded ./target/release/studio probe --json)"; then
  PROBE_JSON="$PROBE_OUT"
  METAL_ST="pass"
else
  rc=$?
  METAL_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="studio probe failed (rc=${rc})"
  exit "$rc"
fi

echo "[4/6] Validating Qwen4 symlink & text-only tensor schema (${MODEL_SYMLINK}) ..."
if INSPECT_OUT="$(run_bounded ./target/release/studio inspect-model --model "$MODEL_NAME" --json)"; then
  INSPECT_JSON="$INSPECT_OUT"
  INSPECT_ST="pass"
else
  rc=$?
  INSPECT_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="studio inspect-model --model ${MODEL_NAME} failed (rc=${rc})"
  exit "$rc"
fi

echo "[5/6] Running real-model 40-layer Qwen4 golden logit parity check ..."
if PARITY_OUT="$(run_bounded ./target/release/studio parity --model "$MODEL_NAME" --json)"; then
  PARITY_JSON="$PARITY_OUT"
  PARITY_ST="pass"
else
  rc=$?
  PARITY_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="studio parity --model ${MODEL_NAME} failed (rc=${rc})"
  exit "$rc"
fi

echo "[6/6] Running real-model Qwen4 256-token decode benchmark (strict 16-bit BF16 KV @ 128k) ..."
if BENCH_OUT="$(run_bounded ./target/release/studio bench --model "$MODEL_NAME" --tokens 256 --max-seq-len 131072 --json)"; then
  BENCH_JSON="$BENCH_OUT"
  BENCH_ST="pass"
  IS_REAL_MODEL=true
else
  rc=$?
  BENCH_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="studio bench --model ${MODEL_NAME} failed (rc=${rc})"
  exit "$rc"
fi

echo "Qwen4 cycle complete! Receipt written to ${CYCLE_JSON} and ${LATEST_MD}"

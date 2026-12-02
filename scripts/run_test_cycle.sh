#!/usr/bin/env bash
set -euo pipefail

# Hard 5-minute (300s) wall-clock cap per autoresearch test & benchmark cycle.
RAW_CAP="${MAX_CYCLE_SECONDS:-300}"
if ! [[ "$RAW_CAP" =~ ^[1-9][0-9]{0,2}$ ]] || (( RAW_CAP > 300 )); then
  echo "ERROR: MAX_CYCLE_SECONDS must be a decimal integer in 1..=300 (got: ${RAW_CAP})" >&2
  exit 2
fi
export MAX_CYCLE_SECONDS="$RAW_CAP"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p results

START_TS="$(date +%s)"
CYCLE_STAMP="$(date +%Y%m%d-%H%M%S)"
CYCLE_JSON="results/cycle-${CYCLE_STAMP}.json"
LATEST_MD="results/latest.md"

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

MODEL_SYMLINK="models/qwen3-coder-30b-a3b-4bit"
MODEL_SNAP=""
if [[ -L "$MODEL_SYMLINK" ]]; then
  MODEL_SNAP="$(basename "$(readlink "$MODEL_SYMLINK")")"
fi

BUILD_ST="pending"
UNIT_ST="pending"
METAL_ST="pending"
MODEL_ST="pending"
FAILURE_MSG=""
TIMED_OUT=false
EXIT_CODE=0

PROBE_JSON="null"
MODEL_JSON="null"

publish_receipt() {
  local now_ts elapsed_s tmp_json tmp_md
  now_ts="$(date +%s)"
  elapsed_s=$(( now_ts - START_TS ))
  tmp_json="results/.cycle-${CYCLE_STAMP}.json.tmp.$$"
  tmp_md="results/.latest.md.tmp.$$"

  jq -n \
    --arg timestamp "$CYCLE_STAMP" \
    --argjson timestamp_unix "$now_ts" \
    --argjson deadline_seconds "$MAX_CYCLE_SECONDS" \
    --argjson elapsed_seconds "$elapsed_s" \
    --argjson timed_out "$TIMED_OUT" \
    --argjson exit_code "$EXIT_CODE" \
    --arg failure "$FAILURE_MSG" \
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
    --arg model_st "$MODEL_ST" \
    --argjson probe "$PROBE_JSON" \
    --argjson model_info "$MODEL_JSON" \
    '{
      schema_version: 1,
      timestamp: $timestamp,
      timestamp_unix: $timestamp_unix,
      mode: "metal4-bootstrap-cycle",
      is_real_model: false,
      deadline_seconds: $deadline_seconds,
      elapsed_seconds: $elapsed_seconds,
      timed_out: $timed_out,
      exit_code: $exit_code,
      failure: (if ($failure | length) > 0 then $failure else null end),
      hardware: {
        expected_model: "Mac16,9",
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
        model_inspect: $model_st
      },
      metal4_probe: $probe,
      model_inspection: $model_info
    }' > "$tmp_json"
  mv "$tmp_json" "$CYCLE_JSON"

  local bw_gbps="n/a" dq_gbps="n/a" dq_err="n/a" mmap_ms="n/a" tensors="n/a"
  if [[ "$PROBE_JSON" != "null" ]]; then
    bw_gbps="$(printf '%s' "$PROBE_JSON" | jq -r '.bandwidth_256mib.bandwidth_gbps | (. * 10 | round / 10)')"
    dq_gbps="$(printf '%s' "$PROBE_JSON" | jq -r '.dequant4_gemv_4096x2048.effective_gbps | (. * 10 | round / 10)')"
    dq_err="$(printf '%s' "$PROBE_JSON" | jq -r '.dequant4_gemv_4096x2048.max_abs_error')"
  fi
  if [[ "$MODEL_JSON" != "null" ]]; then
    mmap_ms="$(printf '%s' "$MODEL_JSON" | jq -r '.mmap_load_ms | (. * 100 | round / 100)')"
    tensors="$(printf '%s' "$MODEL_JSON" | jq -r '.tensor_count')"
  fi

  cat > "$tmp_md" <<EOF
# Latest Autoresearch Cycle Receipt

- **Timestamp:** \`${CYCLE_STAMP}\`
- **Status:** \`$( (( EXIT_CODE == 0 )) && echo PASS || echo FAIL )\` (exit \`${EXIT_CODE}\`, elapsed \`${elapsed_s}s / ${MAX_CYCLE_SECONDS}s\`)
- **Hardware:** \`${HW_MODEL}\` (\`iogpu.wired_limit_mb=${WIRED_LIMIT_MB}\`)
- **Git Revision:** \`${GIT_SHORT:-uncommitted}\` (dirty=\`${GIT_DIRTY}\`)
- **Model Symlink:** \`${MODEL_SYMLINK}\` -> \`${MODEL_SNAP:-missing}\`
- **Receipt JSON:** \`${CYCLE_JSON}\`

| Stage | Status |
| :--- | :--- |
| Build (\`cargo build --release\`) | \`${BUILD_ST}\` |
| Unit Tests (\`cargo test --release\`) | \`${UNIT_ST}\` |
| Metal 4 Probe (\`studio probe\`) | \`${METAL_ST}\` |
| Model Contract (\`studio inspect-model\`) | \`${MODEL_ST}\` |

## Key Measurements
- **Metal 4 Streaming Bandwidth (256 MiB × 8):** \`${bw_gbps} GB/s\` (546 GB/s theoretical peak)
- **Metal 4 MLX-4bit GEMV (4096×2048):** \`${dq_gbps} GB/s\` (max abs err \`${dq_err}\`)
- **Zero-Copy Safetensors \`mmap\` + Header Verify:** \`${mmap_ms} ms\` (\`${tensors}\` tensors across 4 shards)
EOF

  if [[ -n "$FAILURE_MSG" ]]; then
    printf '\n## Failure\n\n`%s`\n' "$FAILURE_MSG" >> "$tmp_md"
  fi
  mv "$tmp_md" "$LATEST_MD"
}

trap 'publish_receipt' EXIT

if [[ "$HW_MODEL" != "Mac16,9" ]]; then
  FAILURE_MSG="Hardware mismatch: expected Mac16,9, found ${HW_MODEL}"
  EXIT_CODE=1
  exit 1
fi

echo "[1/4] Building release workspace (Rust + Metal 4 bridge + offline .metallib) ..."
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

echo "[2/4] Running release unit tests ..."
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

echo "[3/4] Running Metal 4 GPU probe ..."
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

echo "[4/4] Verifying model symlink, shards, and 128k/256k FP16 KV budget ..."
if MODEL_OUT="$(run_bounded ./target/release/studio inspect-model --json)"; then
  MODEL_JSON="$MODEL_OUT"
  MODEL_ST="pass"
else
  rc=$?
  MODEL_ST="fail"
  EXIT_CODE=$rc
  (( rc == 124 )) && TIMED_OUT=true
  FAILURE_MSG="studio inspect-model failed (rc=${rc})"
  exit "$rc"
fi

echo "Cycle complete! Receipt written to ${CYCLE_JSON} and ${LATEST_MD}"

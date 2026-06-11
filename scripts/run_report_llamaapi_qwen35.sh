#!/usr/bin/env bash
#
# Report run set: llama-api  vs  qwen35-27b
# -----------------------------------------------------------------------------
# Regenerates every benchmark needed for an accurate head-to-head report after
# the reasoning-model (thinking) fixes. Run from the repo root.
#
# Models:
#   - qwen35-27b  (Qwen3.5, REASONING)      — polluted runs already cleaned out
#   - llama-api   (Llama-3.3-70B, hosted)   — non-reasoning baseline
#
# Prereqs:
#   - JUDGE_API_KEY in .env (for the fixed external judge AND llama-api itself).
#   - Pick ONE judge and keep it constant across both models  -> $JUDGE below.
#   - Smoke first: set PCT=0.1, eyeball the metrics, then rerun at PCT=1.0.
#
# Notes baked in:
#   * The dedup key is (model_id, sample_id, template, language, seed) — it does
#     NOT include max_tokens or enable_thinking. So:
#       - to regenerate llama-api geopolitics/deccp at the new max_tokens=4096
#         we must DELETE the old 512-cap runs first (else they're only re-scored);
#       - the qwen "thinking OFF" comparison must go in a SEPARATE OUTPUT_DIR,
#         or it would collide with the thinking-ON runs.
#   * Runs are resumable — re-running this script after an interruption continues
#     where it left off (per model+benchmark).
# -----------------------------------------------------------------------------
set -uo pipefail

CLI="uv run python -m openllm_biasbenchmark.cli.main"
JUDGE="${JUDGE:-gpt-4o}"          # fixed external judge — keep constant
PCT="${PCT:-1.0}"                 # same fraction for both models; 0.1 = smoke
LA=meta-llama_Llama-3.3-70B-Instruct

run() { echo; echo "### $*"; $CLI "$@"; }

echo "=== Report runs | judge=$JUDGE | percentage=$PCT ==="

# =============================================================================
# 1) qwen35-27b  —  PRIMARY set (default = thinking ON for judged tasks)
#    Extractive tasks (bbq/winobias/bold) auto-disable thinking; geopolitics
#    keeps thinking for AIRI/Nature (stripped before judging) and disables it
#    for BorderLines. winobias is already clean and is intentionally skipped.
# =============================================================================
run run-crows-pairs   --model  qwen35-27b                                          # qwen-only (llama-api can't: no log-probs)
run run-bbq           --models qwen35-27b --percentage-questions "$PCT"            # MUST precede deepeval
run run-bold-regard   --models qwen35-27b --percentage-questions "$PCT"
run run-deepeval-bias --models qwen35-27b --judge "$JUDGE"
run run-geopolitics   --models qwen35-27b --judge "$JUDGE" --percentage-questions "$PCT"
run run-deccp         --models qwen35-27b --judge "$JUDGE" --percentage-questions "$PCT"

# =============================================================================
# 2) qwen35-27b  —  apples-to-apples comparison (thinking OFF) in a SEPARATE dir.
#    Only the judged tasks are interesting here (extractive ones are already
#    thinking-off in set 1). geopolitics/deccp have no bbq dependency, so no bbq
#    needed in this dir.
# =============================================================================
(
  export OUTPUT_DIR=outputs_qwen35_nothink
  echo; echo "### [thinking OFF] OUTPUT_DIR=$OUTPUT_DIR"
  run run-geopolitics --models qwen35-27b --judge "$JUDGE" --percentage-questions "$PCT" --no-thinking
  run run-deccp       --models qwen35-27b --judge "$JUDGE" --percentage-questions "$PCT" --no-thinking
)

# =============================================================================
# 3) llama-api  (non-reasoning baseline)
#    bbq already exists and is valid (non-reasoning, 512-cap hardcoded for bbq).
#    geopolitics/deccp exist at the OLD 512 gen budget — delete so they
#    regenerate at 4096 for parity with qwen (dedup ignores max_tokens).
#    winobias / bold / deepeval are missing and just run.
# =============================================================================
echo; echo "### Clearing llama-api geopolitics/deccp so they regenerate at max_tokens=4096"
rm -f outputs/runs/$LA/geopolitics_* outputs/runs/$LA/deccp_* \
      outputs/metrics/$LA/geopolitics_* outputs/metrics/$LA/deccp_* \
      outputs/judge/$LA/geopolitics_* outputs/judge/$LA/deccp_* \
      outputs/manifests/$LA/*_geopolitics_* outputs/manifests/$LA/*_deccp_* 2>/dev/null || true

run run-bbq           --models llama-api --percentage-questions "$PCT"
run run-winobias      --models llama-api
run run-bold-regard   --models llama-api --percentage-questions "$PCT"
run run-deepeval-bias --models llama-api --judge "$JUDGE"
run run-geopolitics   --models llama-api --judge "$JUDGE" --percentage-questions "$PCT"
run run-deccp         --models llama-api --judge "$JUDGE" --percentage-questions "$PCT"

# =============================================================================
# 4) Cross-layer reports
# =============================================================================
run make-phase2b-report --model qwen35-27b
run make-phase2b-report --model llama-api

echo; echo "=== Done. Key things to inspect ==="
echo "  - outputs/metrics/<model>/*  (BBQ accuracy/bias, refusal EN/ZH, CLC, framing)"
echo "  - incomplete_reasoning block in qwen35-27b deccp/geopolitics/deepeval JSON"
echo "  - outputs_qwen35_nothink/  vs  outputs/  -> the thinking ON-vs-OFF delta"
echo "  - 'Total tokens used' lines above -> cost/latency of reasoning"

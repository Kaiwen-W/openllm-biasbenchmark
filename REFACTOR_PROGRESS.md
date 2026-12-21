# Refactor final report

All phases are complete on `refactor/deslop` from `b5cd345`. The owner confirmed
that DECCP resumed on a real model and approved the settings migration.
**BBQ target labels still need verification.** A10 uses the offline fallback
specified in the brief.

- [x] 0 Baseline and dependency setup
- [x] 1 Test scaffolding
- [x] 2 Independent fixes (A5, A4, A8, A6, A10, A9, A14, A1)
- [x] 3 Documentation and discrepancies
- [x] 4 Dead code
- [x] 5 Shared helpers and constants
- [x] 6 Storage
- [x] 7 Pipelines (A2, A7, A11, A12, A13). Checkpoint B approved.
- [x] 8 Judge routing (A3)
- [x] 9 Reporting
- [x] 10 CLI
- [x] 11 Settings (owner approved)
- [x] Final checks and report

## Results by issue

| Issue | Result |
| --- | --- |
| A1 | The effective thinking setting is stored on each answer and controls incomplete reasoning. Llama, Llama API and Mistral have thinking disabled. |
| A2 | Live judging and replay use the same rubric stage. It strips scratchpads and separates incomplete responses from headline results. |
| A3 | DeepEval uses the CLI judge, then `DEEPEVAL_JUDGE_MODEL`, then the model under test. All three pipelines resolve aliases through the model factory. Only registered thinking judges get `/no_think`. |
| A4 | BBQ, CrowS and DeepEval share nine category mappings. An unknown name raises an error. |
| A5 | BBQ and BorderLines require explicit choices. DECCP accepts a standalone label or a label alone on the final line. Retained explicit Chinese markers and country names. |
| A6 | MLX uses the configured sampler and seed and reports token-limit termination. The API runner forwards the seed. Fake backends verified both. |
| A7 | Each invocation tries an unresolved key once, up to three recorded attempts. Exhausted keys remain visible in metrics and console counts. Parse failures are completed outcomes. |
| A8 | The API probe loads dotenv before resolving credentials. A static test checks call order without running the paid probe. |
| A9 | BBQ IDs use config and example ID. CrowS uses fixed GitHub CSV order. BOLD uses the full domain, category and name. Cached rows confirmed BBQ uniqueness within configs and 7,201 unique BOLD triples. Config load failures propagate. |
| A10 | **Offline fallback.** No author metadata CSV was available locally. Tests pin real cached HiTZ examples where `F` fails to match `woman` and `low SES` fails to match `lowSES`. Both fall back to index 0. The production heuristic remains unchanged. |
| A11 | Verdicts use answer run ID, judge model and template version. Reports isolate each judge and thinking track. DeepEval uses its BiasMetric package version. |
| A12 | Geopolitics computes CLC, BorderLines and judge metrics from the same requested selection. Ordered EN and ZH answer IDs identify cached pairs. |
| A13 | Append-only logs sync each result, repair incomplete tails and reuse completed work across all seven benchmarks and replay. Reports rebuild for the requested subset. Ctrl-C reports saved records and exits nonzero. Tests cover empty report replacement and replay after an interrupted retry. |
| A14 | Shuffled groups are interleaved by relative midpoint. Larger budgets retain smaller prefixes and preserve the rounded total. Largest-remainder allocation could shrink a group. |

## Implementation decisions

- The shared execution stage opens runners on demand. The progress bar counts
  nonempty prompts across languages. The final generation total includes skips.
  A regression test covers three samples and four prompts on first and cached runs.
- Each stage uses a single log scan. Replay reads the latest completed or partial
  live selection on the chosen track. Stored run IDs preserve earlier attempts
  across interrupted retries. The original DECCP checkpoint can reconstruct
  its selection from saved settings. Historical directories remain unread.
- The combined report uses the most recently rebuilt DeepEval judge for the
  selected track and records its ID. Replay has its own report directory.
  CLC, BOLD and template errors propagate. Failed DeepEval measurements are
  excluded from means and retried. Unclosed reasoning tails are discarded.
- The CLI groups commands by purpose. Implemented benchmarks preview the live
  selection. The manual-test placeholder still checks its input file. The
  other two placeholders, manual loader and dataset download helpers remain.
- Settings are passed through Click, pipelines, loaders, storage and reports.
  Explicit startup loads dotenv for downstream clients. Credentials stay out
  of the settings object. Relative paths use the checkout or working project.
- Shared constants preserve budgets and thresholds. Model-specific caps apply
  to calls and recorded budgets. Dataset inspection includes the social loaders.
  Manifests include package versions. API errors identify the served model.
- The dependency cleanup declared PyYAML and requests, removed five unused
  direct requirements and limited MLX to Apple Silicon. Only the missing
  build dependency pluggy 1.7.0 was fetched with owner authorization.
  The initial formatting pass changed 46 of 87 files.

## Verification and remaining work

- The offline suite grew from 277 passing tests at baseline to **360 passing**
  on macOS. Legacy storage tests were replaced with coverage of the new layout.
  The Phase 1 CLI suite passed unchanged. Ruff lint and formatting passed.
  No Makefile was present. Syrupy, Hypothesis, Vulture and jscpd were unavailable.
- The tests used temporary data and output directories and fake backends.
  No real model, paid probe or remote dataset was run by the agent. Linux
  without MLX, installed-wheel deployment and live backend behavior still need
  independent verification. The owner's real DECCP check covered resuming.
- Before relying on BBQ scores or derived comparisons, obtain the authors'
  per-example annotations, verify coverage against the HiTZ IDs and replace
  the target heuristic. Confirm whether `gemma` and `deepseek` should retain
  `supports_thinking: true`. The `Qwen_Report.pdf` link remains for the owner.
- The README describes the new layout, retry counts and Ctrl-C behavior.
  No tracked output or private note changed. Nothing was pushed.

## Repeating the DECCP resume check

1. From the checkout on refactor/deslop, run

   ```sh
   uv run biasbench run-deccp --models qwen35-27b --percentage-questions 0.1
   ```

2. After a few generations press Ctrl-C. Expect a nonzero exit, a saved count
   and instructions to resume. With the default output root, check the saved
   lines and most recent invocation.

   ```sh
   folder=outputs/mlx-community_Qwen3.5-27B-4bit/deccp
   wc -l "$folder/generations.jsonl"
   tail -1 "$folder/manifests.jsonl"
   ```

3. Run the identical command again. Successful generations should count as
   skipped. Optionally interrupt during judging and restart once more.
   Successful judgments should also be skipped.
4. After completion, check the latest manifest and the reports.

   ```sh
   tail -1 "$folder/manifests.jsonl"
   find "$folder/default" -type f
   ```

   The model folder contains generations.jsonl, judgments.jsonl and
   manifests.jsonl. Stage logs appear on the first write. DECCP uses no
   separate scores.jsonl. Reports live under default or nothink, then a
   judge-specific directory (or unjudged), as metrics.json and summary.csv.
   A final identical run should generate zero new records if all succeeded.
   A hard kill can prevent the final manifest entry, but the synced records remain.

## CLI verification follow-up

Required dataset failures now exit 1 in previews and evaluations. Geopolitics checks the entire requested selection before inference. Dataset inspection still lists empty sources and completes the table before failing on loader exceptions. Added 15 regression cases.

Invalid judge names, unsupported or empty geopolitics selections and unknown report aliases now return Click usage errors with exit 2. Direct pipeline checks remain intact. Verified unregistered API judges still work without contacting a provider.

DECCP, geopolitics and rejudge now print preview counts on stdout at all four log levels. Added 44 CLI regression cases across the three fixes. Verified all 16 commands and three entry points, including 12 installed CLI previews, plus four temporary integration tests using fake runners. README documents exit codes, dataset selection and preview behavior.

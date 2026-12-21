# Refactor progress

- [x] 0 Baseline and dependency setup
- [x] 1 Test scaffolding
- [x] 2 Independent fixes (A5, A4, A8, A6, A10, A9, A14, A1)
- [x] 3 Documentation and discrepancies
- [x] 4 Dead code
- [x] 5 Shared helpers and constants
- [x] 6 Storage
- [x] 7 Pipelines (A2, A7, A11, A12, A13). Pause after DECCP for checkpoint B.
- [x] 8 Judge routing (A3)
- [x] 9 Reporting
- [x] 10 CLI
- [x] 11 Settings (owner approved)
- [ ] Final checks and report

## Baseline

Created refactor/deslop from main at b5cd345. Tracked files were clean.
The untracked brief, audit and private notes remain outside the commits.
Offline pytest passed 277 tests with two SWIG warnings. Ruff lint passed.
Formatted 46 of 87 files first so the format gate can pass before each commit.
No Makefile. Linux has not been tested.

## Owner questions and deviations

The owner authorized fetching the missing build dependency (pluggy 1.7.0). Locked sync succeeded and checks resumed offline.
Declared PyYAML and requests, removed five unused direct requirements and limited MLX installation to Apple Silicon for Linux portability. Some removed packages remain transitive.

Phase 1 added 31 offline tests for Click and the social loaders and pipelines. Shared fixtures patch output directories and provide a controllable runner. Optional snapshot tools are absent, so tests assert metric values directly.

A5 fixed. Five tests reproduced false matches. Retained explicit Chinese markers, country names and standalone punctuated letters.

A4 fixed. The report and probe selection share the nine-category map. Canonical CrowS keys remain valid for fallback probes.

A8 fixed. A static AST test checks dotenv loading before credential resolution without executing the paid script.

A6 fixed. Used the installed mlx-lm stream API for exact token counts and EOS versus length termination. Fake backends verify settings and seed forwarding.

A10 offline fallback only. No author CSV in the checkout or HF cache. Pinned real HiTZ rows. F does not match woman and low SES does not match lowSES, so both fall back to index 0. Verify author metadata before trusting BBQ scores. No production fix claimed.

A9 fixed. Verified example_id uniqueness within BBQ configs and all 7,201 BOLD domain/category/name triples in the local Arrow cache. JSON encoding preserves full names without separator collisions. BBQ and WinoBias propagate config failures.

A14 fixed. Largest remainders can shrink a group as the budget grows. Interleaving shuffled groups by relative midpoint gives nested prefixes at every budget and retains the rounded total.

A1 fixed in all three live splits. Three end-to-end fake DECCP runs previously scored zero direct answers. Owner to confirm gemma and deepseek thinking support, both left true.

Phase 3 behavior fixes cover audit rows 4, 9, 10 and 11. Applied token limits to recorded budgets and backend calls including judges. Package metadata avoids importing MLX outside its runner.

Updated the README tree, sources, BOLD sampling and ZH description. Removed repetitive comments and corrected stale docstrings without modifying prompts or the report link.

Removed the unused BorderLines TSV loader and its metadata copy. Prompt text is unchanged.

Phase 4 removed redundant sampling, unused schema fields, fallback readers, loggers, unused templates and count_tokens. Retained registry extra for config compatibility and from_file because tests exercise it. Kept manual support and both download helpers.

Phase 5 requires explicit success. Updated partition fixtures to supply status and reject legacy rows. Shared reasoning cleanup discards an unclosed think tail to avoid scoring scratchpad text. Only the DeepEval adapter needs DeepEval.

Moved token limits, timeouts, thresholds, truncation lengths and seeds to constants.py. Preserved tuned values and the configurable generation budget.

Three regression tests reproduced silent scorer and template failures. BOLD, CLC and prompt loading now propagate errors. Cached scorer construction retries after failure.

Phase 5 completed explicit UTF-8 for source file I/O and narrowed error handling. Broad catches remain at backend and DeepEval calls which record errors. DeepEval score persistence will migrate after checkpoint B.

Phase 6 tested storage in isolation. One attempt per invocation, three total. Retried is a subset of generated. Failed counts unresolved keys including exhausted ones. Binary tail repair handles a split UTF-8 byte. Text I/O is UTF-8. Separate track and judge directories share logs.

## Checkpoint B — owner approved continuing

- [x] Phase 7 shared execution and DECCP migration
- [x] After approval — geopolitics, rejudge, BBQ, DeepEval, WinoBias, BOLD, CrowS and social reporting, then remove legacy I/O

DECCP now selects the current answer keys, persists each result before starting
the next call, and resolves verdicts against the selected run IDs and judge.
It reuses cached results without loading a runner and rebuilds both reports.
Thinking-off answers for a non-reasoning model are shared across tracks.
Incomplete reasoning is reported separately. A judge timeout counts as an error
even if it returned a partial label. The retry limit applies across invocations.

A7, A11 and A13 are implemented for live DECCP only. A2 and A12 remain open.
The older rejudge command cannot consume the new logs yet. Other pipelines
still use the prior layout until their migrations. Do not run those commands
against historical outputs for this checkpoint.

Offline checks passed with 351 tests, Ruff lint and Ruff formatting. No Makefile.
Tests used fakes for interruptions during both generation and judging, a crash,
a torn UTF-8 line, failure exhaustion, changing judges and changing subsets.
Real inference and Linux remain unverified. No committed output or notes changed.

### Owner test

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

Please confirm gemma and
deepseek thinking support when convenient. A10 remains on the documented
offline fallback pending author metadata.

Checkpoint B feedback — the owner confirmed resume worked and reported a missing
generation total. The progress bar now counts nonempty EN and ZH prompts, and
the console summary shows the total alongside generated and skipped counts.
Verified first and cached runs with three samples and four prompts.

A12 and A13 for geopolitics. All metrics use the requested subset. CLC scores persist by ordered answer pair and scorer version. BorderLines stays thinking-off.

A2 fixed. Replay selects the most recent completed live invocation for the requested track and uses its run IDs. Prior checkpoint DECCP manifests reconstruct keys from settings. Replay reports have their own subfolder. Replaced old judging and dedup tests with live and replay coverage.

Integration coverage also caught an identity field masking the geopolitical judge aggregate. Metrics now store judge_model_id separately.

BBQ now uses the shared generation log. Unreadable choices remain successful answers and contribute to parse error metrics. Both social reporting and DeepEval now read BBQ reports from the new layout.

DeepEval verdict keys include BiasMetric and its installed package version. Failed measurements are retried and excluded from means. The combined report uses the most recently rebuilt judge report for the requested track and records the judge.

WinoBias now resumes each selected answer, reports successful resolutions by config and occupation type, and feeds the combined report.

BOLD caches regard results by answer run ID and scorer version. The classifier loads only on a score miss. Scoring exceptions abort before writing a fallback.

CrowS now resumes completed pair scores and reports just the requested selection. Replaced whole-file tests with interrupted, resumed and smaller-subset checks.

Combined reports now use per-track and per-judge paths and invocation manifests. Interrupting report output leaves all source metrics intact, and retry rebuilds both files.

Phase 7 complete. A2, A7, A11, A12 and A13 now use the shared storage and execution stages. Retired the timestamped output readers, writers, path globals, schemas and tests. The smaller test count reflects replacement of the old storage suite. Added model, language and benchmark isolation checks.

A3 fixed. DeepEval accepts CLI, then DEEPEVAL_JUDGE_MODEL, then local. All judge calls resolve via models.factory. Registry capability controls the no_think suffix and unregistered API models receive no suffix.

Phase 9 moved Rich tables and all summary row builders to reporting.py. DECCP and geopolitical replay use the live row builders for shared measures.

Phase 10 split command registration, common options, inspection, judged benchmarks, social benchmarks and stubs into separate modules. CLI tests unchanged.

Phase 10 complete. Each implemented benchmark previews the same selection as a live run before inference. The manual-tests placeholder retains its file check and preview because it has no pipeline. All CLI tests and the DECCP generation total test pass unchanged. Paused before Phase 11 for owner approval.

Phase 11 approved and completed. Settings.load reads dotenv explicitly at startup for API and Hugging Face clients. Library callers can pass an immutable Settings snapshot. The CLI, loaders, templates, pipelines, reports and replay share paths. A wheel uses the working project with models_config.json. Tests use temporary data and output paths and block reading the real dotenv file.

Final A13 review reproduced two stale report cases. Replay now indexes earlier run IDs during the single log scan, so a retry interrupted after superseding a timeout preserves the last completed selection. Rebuilding an empty report clears its prior CSV. Replay retains the CSV written by its own reporter.

Audit row 11 follow-up. Two missing-credential errors still called every API model a judge. Both now identify the served model, covered by fake-client tests.

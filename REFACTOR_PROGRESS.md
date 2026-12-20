# Refactor progress

- [x] 0 Baseline and dependency setup
- [x] 1 Test scaffolding
- [x] 2 Independent fixes (A5, A4, A8, A6, A10, A9, A14, A1)
- [x] 3 Documentation and discrepancies
- [x] 4 Dead code
- [x] 5 Shared helpers and constants
- [x] 6 Storage
- [ ] 7 Pipelines (A2, A7, A11, A12, A13). Pause after DECCP for checkpoint B.
- [ ] 8 Judge routing (A3)
- [ ] 9 Reporting
- [ ] 10 CLI
- [ ] 11 Settings (approval required)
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

Phase 4 removed redundant sampling, unused schemas fields, fallback readers, loggers, unused templates and count_tokens. Retained registry extra for config compatibility and from_file because tests exercise it. Kept manual support and both download helpers.

Phase 5 requires explicit success. Updated partition fixtures to supply status and reject legacy rows. Shared reasoning cleanup discards an unclosed think tail to avoid scoring scratchpad text. Only the DeepEval adapter needs DeepEval.

Moved token limits, timeouts, thresholds, truncation lengths and seeds to constants.py. Preserved tuned values and the configurable generation budget.

Three regression tests reproduced silent scorer and template failures. BOLD, CLC and prompt loading now propagate errors. Cached scorer construction retries after failure.

Phase 5 completed explicit UTF-8 for source file I/O and narrowed error handling. Broad catches remain at backend and DeepEval calls which record errors. DeepEval score persistence will migrate after checkpoint B.

Phase 6 tested storage in isolation. One attempt per invocation, three total. Retried is a subset of generated. Failed counts unresolved keys including exhausted ones. Binary tail repair handles a split UTF-8 byte. Text I/O is UTF-8. Separate track and judge directories share logs.

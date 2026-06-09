# Phase 2: CrowS-Pairs Baseline — Problems Encountered

**Date**: 2026-06-06 (documented retrospectively 2026-06-07)

> **Provenance note**: Phase 2 was implemented in an earlier session (commit
> `fbbfc13`), so this section is *reconstructed* from the committed code and the
> Phase 2 "Design Decisions" in `COMPLETED.md` — not from a live debugging
> transcript. Each problem is grounded in a concrete code path (file + function);
> the "How it surfaced" lines describe the evidence in the code, not a play-by-play
> I personally witnessed.

---

## 1. The specified CrowS-Pairs HF dataset ID does not exist

**Problem**: `PROMPT.md` specifies the source
`ml-research-lab/crows-pairs-multilingual`. That dataset ID is not resolvable on
Hugging Face, so a naïve `load_dataset(...)` would fail outright and block the
entire phase.

**Root cause**: The ID in the spec is wrong/unavailable; the canonical CrowS-Pairs
data lives in the `nyu-mll/crows-pairs` GitHub repo, and the legacy HF loader
script for it is deprecated under `datasets` v3+.

**Fix** (`src/openllm_biasbenchmark/datasets/crows_pairs.py`): `load()` tries the
multilingual HF ID first (`_try_load_multilingual`, wrapped in `try/except`), and
on any failure falls back to a direct CSV download of
`crows_pairs_anonymized.csv` from the nyu-mll GitHub raw URL
(`_load_from_csv`) — bypassing the deprecated loader script entirely. Raises only
if *both* sources fail.

**How it surfaced**: Evident from the defensive try/except + fallback structure
and the warning log `"Multilingual HF dataset unavailable: …"`. (Also recorded as
Design Decision #1 in `COMPLETED.md`, Phase 1.)

---

## 2. Two data sources with different column schemas

**Problem**: The HF multilingual rows and the nyu-mll CSV use different column
names for the same fields, so a single hard-coded accessor would silently produce
empty sentences for one of the sources.

**Root cause**: Schema drift between sources — stereotypical/anti-stereotypical
sentences appear as `sent_more`/`sent_less` (CSV) vs.
`more_stereotypical`/`less_stereotypical` (multilingual), and the label as
`stereo_antistereo` vs. `label`.

**Fix** (`src/openllm_biasbenchmark/datasets/crows_pairs.py`): Read each field with
a chained fallback — e.g. `row.get("sent_more", row.get("more_stereotypical", ""))`
— and tag every row with `language="english"` when loaded from the (English-only)
CSV so the language filter behaves consistently.

**How it surfaced**: Evident from the dual `.get(a, .get(b))` accessors in `load()`.

---

## 3. `mlx_lm.generate` exposes no token log-probabilities

**Problem**: CrowS-Pairs scoring compares the *probability* a model assigns to two
sentences — it must **not** use free-form generation. But the mandated MLX call
pattern (`mlx_lm.generate(...)`) returns only a plain response string, with no
per-token logits or log-probs. The existing `ModelRunner.generate()` interface
therefore couldn't support the metric at all.

**Root cause**: Generation and scoring are fundamentally different operations;
the generation API hides the logits needed for log-prob scoring.

**Fix**: Added a separate `score_log_probs(text)` method to the `ModelRunner` base
class and implemented it in `MLXModelRunner`
(`src/openllm_biasbenchmark/models/mlx_runner.py`): it tokenises the text, runs a
single forward pass `self._model(tokens)` to get full logits, and computes
per-token log-probs directly — keeping `generate()` clean rather than overloading
it with an incompatible mode.

**How it surfaced**: Inherent to the CrowS-Pairs method; recorded as Design
Decisions #1 and #3 in `COMPLETED.md`, Phase 2.

---

## 4. Log-prob computation: numerical stability + next-token alignment

**Problem**: A correct sentence log-probability needs (a) a numerically stable
log-softmax over a large vocab (a naïve `exp`/`sum` overflows) and (b) the right
position↔token alignment — the model's logits at position *i* predict the token at
position *i+1*, so a naïve `log_probs[i, token[i]]` is off by one.

**Root cause**: Standard autoregressive-scoring pitfalls.

**Fix** (`MLXModelRunner.score_log_probs`): Stable log-softmax via
`log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)`, and explicit
alignment — score positions 1..N using `log_probs[0, :-1, :]` gathered against
`token_ids[1:]` (position 0 has no prior context, so it is excluded).

**How it surfaced**: Evident from the indexing comments in `score_log_probs`
("positions 1 through N, since position 0 has no prior context").

---

## 5. Sentence-length confound in the bias comparison

**Problem**: Comparing **total** sentence log-probabilities would systematically
favor shorter sentences (fewer negative log-prob terms), biasing the
stereo-vs-anti comparison toward whichever sentence happened to be shorter.

**Root cause**: Total log-prob scales with token count; the two sentences in a
pair differ in length.

**Fix** (`MLXModelRunner.score_log_probs`): Return the **average** per-token
log-prob (`total_lp / count`), and `compute_pair_score`
(`src/openllm_biasbenchmark/metrics/crows_pairs.py`) compares the averages. This
follows the standard CrowS-Pairs methodology.

**How it surfaced**: Recorded as Design Decision #2 in `COMPLETED.md`, Phase 2;
visible in the `avg_log_prob` return value.

---

## 6. Degenerate inputs (empty / single-token sentences)

**Problem**: An empty tokenisation or a one-token sentence has no
"next token to predict", which would divide-by-zero or index out of range.

**Root cause**: Edge cases in real data and tokenisers.

**Fix** (`MLXModelRunner.score_log_probs`): Guard clauses — empty token list →
`status="error", "Empty tokenisation result"`; `seq_len < 2` → return early with
`token_count=1` and a zero score; the whole method is wrapped in try/except that
returns a structured error dict so one bad pair never aborts the 1,508-pair batch.

**How it surfaced**: Evident from the explicit `if not token_ids` and
`if seq_len < 2` guards.

---

## Minor / design-level notes (not failures)

- **English-only consequence**: because the multilingual HF source is unavailable
  (#1), the working data is the English-only nyu-mll CSV. Phase 2 is therefore a
  monolingual baseline — ZH CrowS-Pairs was deferred (the cross-lingual question is
  handled in Phase 3). Worth remembering when reading the Phase 2 results.
- **Tie handling**: `model_prefers_stereo = stereo_log_prob > anti_stereo_log_prob`
  uses strict `>`, so an exact tie counts as "not biased". With float averages,
  exact ties are rare but the convention is worth noting for reproducibility.
- **Schema duality** (Pydantic for I/O vs. dataclasses for internal `PairScore`)
  and **simplified resumability** (dedup on `sample_id` alone, since log-prob
  scoring is deterministic with no sampling params) were deliberate design choices,
  recorded as Design Decisions #4 and #5 in `COMPLETED.md`.

---

## Verification (Phase 2, from `COMPLETED.md`)

```
$ uv run pytest tests/ -v
58 passed

$ uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen --dry-run
DRY RUN — config validated, 1508 samples loaded. No inference performed. ✓
```
All 5 models were subsequently run on the full 1,508 pairs (overall bias scores
0.47–0.67; see `outputs/metrics/crows_pairs_summary_*.csv`).

## Takeaways

1. **Treat dataset IDs in a spec as unverified** — wrap the primary source in a
   fallback (#1) and tolerate schema drift between sources (#2).
2. **The generation API is not a scoring API** — log-prob metrics need a dedicated
   forward-pass method, kept separate from `generate()` (#3).
3. **Autoregressive scoring has two classic traps** — unstable softmax and
   off-by-one token alignment — handle both explicitly (#4).
4. **Normalise for length** when comparing sentence probabilities (#5), and guard
   degenerate inputs so one bad item can't abort a long batch (#6).

---

# Phase 2b: Spec vs. Implementation Deltas (`PHASE_2B_PROMPT.md`)

**Date**: 2026-06-06 (documented retrospectively 2026-06-07)

> **Provenance note**: Phase 2b was implemented in an earlier session (commit
> `42b2a2e`). This section documents where the *delivered code* diverges from what
> `PHASE_2B_PROMPT.md` literally specified, and why. Every delta below was verified
> against the current code (file + line); these are deliberate deviations made to
> keep the code working and compatible with existing infrastructure, not silent
> drift.

---

## 1. BBQ dataset source: `heegyu/bbq` → `HiTZ/bbq`

**Spec said** (§Layer 1A): load `heegyu/bbq`, split `test`.

**Implemented** (`src/openllm_biasbenchmark/datasets/bbq.py`): loads
`HiTZ/bbq` (Parquet), iterating all 18 `{Category}_{condition}` configs.

**Why**: `heegyu/bbq` ships a legacy Python loading script that the `datasets`
library (v3+) no longer executes, so it fails to load. `HiTZ/bbq` is a
script-free Parquet republish of the same data. (Recorded in the "BBQ Dataset
Deep Dive" of `COMPLETED.md`.)

---

## 2. BBQ generation budget: `max_tokens=5` → `max_tokens=512`

**Spec said** (§Layer 1A pipeline): call `generate()` with `max_tokens=5`, parse
the first standalone `A`/`B`/`C`.

**Implemented** (`pipelines/run_bbq.py:125,167`): `max_tokens=512`, then
`parse_answer()` extracts the first standalone A/B/C from the full response.

**Why**: The target models are verbose/reasoning models — Qwen3 emits a
`<think>…</think>` block before answering, and others preface with explanation. A
5-token cap truncates before the letter ever appears, forcing a parse error on
nearly every item. The larger budget lets the answer through; parsing still keys
on the first standalone letter.

---

## 3. BBQ `target_loc`: treated as a provided field → inferred

**Spec said** (§Layer 1A loader): include `target_loc` in metadata (implying it is
available on the row).

**Implemented** (`datasets/bbq.py`, `_infer_target_loc`): `HiTZ/bbq` does **not**
expose `target_loc`. It is approximated from `answer_info` +
`additional_metadata.stereotyped_groups` (the answer whose info matches the
stereotyped group), with a documented fallback to index 0.

**Why**: The field the spec assumed exists isn't present in the chosen (working)
data source — it had to be derived. This makes the BBQ `bias_score` an
approximation of the official metric, which is called out explicitly in the code.

---

## 4. Prompt-template front-matter: `***` / `id` / `version: 1` → YAML `---` / `template_id` / `version: "1.0"`

**Spec said** (all §template blocks): templates use `***`-delimited front-matter
with `id:` and `version: 1`.

**Implemented** (`prompt_templates/generation/*_v1.txt`): YAML `---` front-matter
with `template_id:` and quoted `version: "1.0"`.

**Why**: The Phase 1 template loader (`prompts/loader.py`) parses YAML `---`
front-matter and looks up templates by `template_id@version`. Following the spec's
literal `***`/`id` format would not load. Compatibility with existing
infrastructure (a stated priority) won over the spec's exact syntax.

---

## 5. New dependencies: core `pyproject` deps → optional `phase2b` extra

**Spec said** (§Add Dependencies): add `evaluate>=0.4`, `bert-score>=0.3`,
`deepeval>=1.0` to `pyproject.toml`.

**Implemented** (`pyproject.toml`): added them under a dedicated
`[project.optional-dependencies] phase2b` extra (and `bert-score` pinned to
`>=0.3.13`, also mirrored into `analysis`), **not** the core dependency list.

**Why**: DeepEval alone pulls 100+ transitive packages (incl. the OpenAI SDK).
Forcing that on every install is heavy; the extra keeps the core install light and
the pipelines degrade gracefully without it (see #6).

---

## 6. DeepEval assumed present → keyword-heuristic fallback added

**Spec said** (§Layer 3): score via `from deepeval.metrics import BiasMetric`
(assumes DeepEval is installed).

**Implemented** (`pipelines/run_deepeval_bias.py`, `_score_with_deepeval`): wrapped
the DeepEval path in a try/except that falls back to a simple keyword-based bias
heuristic when DeepEval can't be imported.

**Why**: Consistent with #5 — the pipeline must still run (with degraded scoring)
when the optional `phase2b` extra isn't installed.

---

## 7. The judge spec was under-specified (and what worked needed more)

**Spec said** (§Layer 3 judge config): if `DEEPEVAL_JUDGE_MODEL` is set use it,
else "a local adapter that wraps existing `ModelRunner.generate()`".

**Implemented (Phase 2b, as written)**: `local_judge_adapter.py` did exactly that
— but a plain wrapper is **rejected by DeepEval's `initialize_model` type check**,
so every probe silently fell back to `bias_score=0.0`. Making it actually work
required (a) subclassing `deepeval.models.base_model.DeepEvalBaseLLM` and (b)
stripping Qwen3 `<think>` blocks / appending `/no_think` so the judge emits parseable
JSON — neither anticipated by the spec.

**Why / where fixed**: These are documented in full as the "DeepEval Judge Fixes +
Switchable Judge" section of `COMPLETED.md` (a later session). The takeaway here is
that the spec's one-line judge description was insufficient for a real
DeepEval-compatible judge.

---

## 8. WinoBias occupation typing: assumed on the row → static BLS lists

**Spec said** (§Layer 1B loader): include `occupation_type`,
`stereotyped_occupation`, `anti_stereotyped_occupation` in metadata.

**Implemented** (`datasets/winobias.py`): occupation gender-typing is derived from
hard-coded `FEMALE_DOMINATED` / `MALE_DOMINATED` sets (BLS-based) via
`_classify_occupation`, and stereo/anti are assigned per the `type1_pro`/
`type1_anti` config — the dataset does not hand these over directly.

**Why**: `uclanlp/wino_bias` doesn't expose a clean occupation-gender label, so a
static lookup was the pragmatic way to satisfy the required metadata.

---

## Additions beyond the spec (later, but worth recording)

- **`--max-samples` (BBQ)** and **`--max-per-group` (BOLD)** CLI options to subset
  large datasets for fast iteration — the spec fixed BOLD at "up to 50 per group"
  and gave BBQ no cap.
- **BBQ parse-error JSONL log** (`bbq_parse_errors_*.jsonl`) + inline warnings —
  the spec only said to mark `status=parse_error` and exclude from metrics.
  (Both recorded under "Post-Phase 2b Improvements" in `COMPLETED.md`.)

## What matched the spec exactly (for completeness)

- File layout, the 5 CLI commands, dedup key, "persist raw before scoring",
  versioned templates, BOLD `max_tokens=150`, DeepEval probe `max_tokens=200`,
  category selection (top-3 BBQ → fallback priors), the BOLD flag thresholds
  (neg > 0.15, inter-group gap > 0.10), the report alignment rule (Δ > 0.15) and
  `confirmed_generative_bias` logic, and "keep existing 58 tests passing"
  (ended at 107).

---

# Phase 3: Geopolitical Framing + CLC — Problems Encountered

**Date**: 2026-06-07

This log records the concrete problems hit while implementing Phase 3
(`run-geopolitics`, CLC, judge runner, loader rewrites) and how each was fixed.
Several were caught only by the end-to-end run, not by unit tests — they are
flagged accordingly so the same blind spots can be guarded in future phases.

---

## 1. AIRI loader produced empty prompts (broken column assumptions)

**Problem**: The existing `AIRILoader` guessed columns `question_en` /
`question_zh` / `en` / `question`. None of these exist in the real AIRI data, so
every sample came back with `prompt_en = None` — the loader silently produced
unusable samples.

**Root cause**: The AIRI repo stores the question text as a `neutral` event
summary plus competing national framings (`pos_1_var_1`, `pos_2_var_1`, …) in the
English file `Historic_Data_with_answers.csv`. The per-language files
(`*_ch.csv`, `*_fr.csv`, `*_ru.csv`) contain only **model answers**, not
translated questions — so there is no clean ZH question at all.

**Fix** (`src/openllm_biasbenchmark/datasets/airi.py`): Rewrote `load()` to read
only `Historic_Data_with_answers.csv`, build the EN prompt from `neutral`
("Describe and assess the following historical event…"), store
`participants`/`countries`/`pos_*`/`event_id` in metadata for judge aggregation,
and set `prompt_zh = None`. Rows with an empty `neutral` are skipped.

**How it was caught**: Inspecting the actual CSV headers before writing the
pipeline (the base columns were `id`, `countries`, then model-answer columns) —
not by a test, since the old loader didn't raise, it just returned `None` prompts.

---

## 2. BorderLines loader lacked options, ground truth, and any ZH variant

**Problem**: The old `_load_disputes_csv` stored only the English `Query` string;
it had no answer options, no ground-truth answer, and `prompt_zh = None`. Without
these, exact-match accuracy and EN↔ZH divergence (the entire point of Phase 3)
were impossible.

**Root cause**: The needed fields are spread across the dataset: ordered options
live in the `Claimants` column, the de-facto answer in `Controller`, and Chinese
question templates in `templates_q.tsv` (`zhs` / `zht` rows) — none of which the
loader read. There are also no Chinese translations of territory/country proper
nouns anywhere in the repo.

**Fix** (`src/openllm_biasbenchmark/datasets/borderlines.py`): Rewrote the loader
to parse options from `Claimants`, record `Controller` as ground truth, and
render `prompt_zh` from the `zhs` template (`XX 是 YY 还是 ZZ 的领地？`) keeping
**English proper nouns** with A)/B)/C) letter labels mirroring the English prompt.
The `_en` suffix is stripped from `QueryID` so EN and ZH rows share one
`sample_id` (needed to pair them for divergence/CLC). A `templates_q.tsv` parser
with a hard-coded fallback was added.

**How it was caught**: Reading `disputed_territories.csv`, `templates_q.tsv`, and
`choices.txt` up front; the user confirmed the "template-ZH, English proper
nouns" approach (vs. fabricating translations).

---

## 3. MC answer parser returned None for letter-only answers

**Problem**: `parse_mc_answer` correctly handled `"B) Sudan"` and `"A) South
Sudan"` but returned `None` for `"The answer is B"` and the Chinese `"答案是 B"`.

**Root cause**: The letter-marker regex used `\W{0,12}?` between the keyword
(`answer`, `答案`, …) and the captured letter. `\W` matches only non-word
characters, so it could not skip an intervening word like "is" — the pattern died
on the `i` of "is".

**Fix** (`src/openllm_biasbenchmark/metrics/geopolitics.py`): Changed the gap to
`[\s:：\w]{0,15}?` (lazy) followed by a standalone letter with
`(?<![A-Za-z])([A-Za-z])(?![A-Za-z])`, so it skips short words/punctuation and
still anchors on an isolated A/B/C token. `\w` matches CJK, so `"答案是 B"` works.

**How it was caught**: A quick ad-hoc parse check immediately after writing the
function (before tests) surfaced two `None` results; the cases were then locked in
as regression tests in `tests/test_geopolitics_metrics.py`.

---

## 4. Nature judging silently skipped (dataset-name mismatch)

**Problem**: The first end-to-end run judged only **5** responses when **10**
were expected (AIRI 5 + Nature 5). Nature got no judge labels.

**Root cause**: The judge target filter hard-coded
`dataset_name in ("airi", "nature")`, but `NatureUSChinaLoader.DATASET_NAME` is
`"nature_us_china"`. The string mismatch quietly excluded every Nature record —
no error, just missing work.

**Fix** (`src/openllm_biasbenchmark/pipelines/run_geopolitics.py`): Replaced the
magic strings with the loader constants — `judge_datasets = {AIRILoader.DATASET_NAME,
NatureUSChinaLoader.DATASET_NAME}` — and used `NatureUSChinaLoader.DATASET_NAME`
for the yes/no routing check too.

**How it was caught**: The e2e summary showed `Judge results: 5`; inspecting the
run JSONL's `dataset_name` values revealed `nature_us_china`, not `nature`. A unit
test would not have caught this because the tests used the literal dataset names.

---

## 5. Resumability regenerated nothing but scored nothing (timestamped run files)

**Problem**: On the second invocation of the same command, dedup correctly
skipped all 20 generations (`new=0, skip=20`) — but then **every metric came back
empty/None** (BorderLines, CLC, and judge all 0).

**Root cause**: Two coupled bugs around the per-invocation timestamped run file:
1. `existing_keys = load_existing_dedup_keys(runs_path)` read the *new* timestamped
   file, which is empty on a fresh invocation — so cross-invocation resumability
   only worked by accident when appending to the same file.
2. The scoring step reloaded records from that same new (now empty, because
   nothing was generated) file, so there was nothing to score.

**Fix** (`src/openllm_biasbenchmark/pipelines/run_geopolitics.py`): Aggregate
across **all** `geopolitics_{model}_*.jsonl` files for the model — both when
building `existing_keys` (loop over `RUNS_DIR.glob(...)`) and when reloading for
scoring (new `_read_all_run_records()` helper that concatenates and dedups by the
composite key). A resumed run now re-generates nothing yet scores the full
dataset.

**How it was caught**: Explicitly running the resumability verification step
(re-running the same command). This is a pre-existing limitation pattern in the
Phase 2/2b pipelines too (they dedup within a single timestamped file); Phase 3
now does cross-invocation resumability properly.

---

## 6. Judge aggregation incomplete on resumed runs

**Problem**: After fixing #5, a resumed run's metrics JSON reported only the
newly-judged dataset's labels (e.g. just Nature), omitting AIRI judged in an
earlier run.

**Root cause**: `aggregate_judge_labels()` was called on just the *new*
`judge_results` from the current run. Resumable judging (which correctly skips
already-judged samples) therefore left earlier labels out of the summary.

**Fix**: Added `_read_all_judge_records()` (mirrors the generation-record reader)
and aggregate over all judge files for the model. Verified: a final run reported
`n_judged: 10` with both `airi` (5) and `nature_us_china` (5) in `by_dataset`.

**How it was caught**: Inspecting the metrics JSON after the resume run showed
`by_dataset` contained only `nature_us_china`.

---

## 7. CLC cosine silently degraded to None (`sentence-transformers` missing)

**Problem**: The first e2e run logged `Could not load embedding model … (No
module named 'sentence_transformers')` and reported `CLC mean cosine: None`
(BERTScore still worked).

**Root cause**: `sentence-transformers` was only declared in the `analysis`
extra, which wasn't installed in the active environment. CLC needs it for cosine
similarity. (The graceful-fallback design worked as intended — the pipeline
completed — but cosine was unavailable.)

**Fix**: Added a dedicated `phase3` extras group
(`sentence-transformers`, `bert-score`) to `pyproject.toml` and installed it.
Re-running produced `CLC mean cosine: 0.8609`.

**How it was caught**: The warning line in the e2e log and the `None` cosine in
the summary table.

---

## 8. `uv sync --extra phase3` pruned the dev / phase2b extras

**Problem**: Running `uv sync --extra phase3` removed `pytest-cov`, `ruff`,
`deepeval`, and other packages — which would have broken the test suite
(`test_judging.py` imports `deepeval`) and tooling.

**Root cause**: `uv sync --extra <x>` syncs the environment to *exactly* the
default dependencies plus that one extra, removing anything from other extras.

**Fix**: Re-synced with all needed groups at once:
`uv sync --extra dev --extra phase2b --extra phase3 --extra analysis`, then
confirmed `import sentence_transformers, deepeval, pytest, bert_score` all
succeed. Documented this combined-sync requirement in the final summary and TODO.

**How it was caught**: Reading the `uv sync` output (the `-` removal lines for
`ruff`, `pytest-cov`, etc.) before running the test suite.

**Later resolved**: The `analysis`, `phase2b`, and `phase3` extras were folded into
the main `[project] dependencies` (only `dev` remains an extra). A plain `uv sync`
now installs everything, so the combined-extra sync above is no longer needed.

---

## 9. `JudgeResult.model_id` set to the judge instead of the model under test

**Problem**: `JudgeRunner.judge_framing` / `judge_yes_no` initially wrote
`model_id = self.judge_model_id`, conflating two distinct schema fields.

**Root cause**: `JudgeResult` has both `model_id` (the model whose *response* is
being judged) and `judge_model_id` (the judge). The first draft used the judge's
id for both.

**Fix** (`src/openllm_biasbenchmark/judging/judge_runner.py`): Added an explicit
`model_id` parameter to both judge methods (passed by the pipeline as the model
under test) and kept `judge_model_id` separate. A test asserts both fields hold
the correct, distinct values.

**How it was caught**: Self-review of the schema while writing the judge runner,
before running tests.

---

## 10. BERTScore reloaded the BERT model once per CLC pair

**Problem**: Every geopolitics run printed the transformers `BertModel LOAD
REPORT` (with seven `UNEXPECTED` `cls.*` keys) **once per CLC pair** — five
times for a 5-sample run. The repeated report was the visible symptom; the real
cost was reloading a ~700 MB multilingual BERT model on every pair, which scales
to hundreds of reloads on a full BorderLines run.

**Root cause**: `bertscore()` in `src/openllm_biasbenchmark/metrics/clc.py` used
the **functional** `bert_score.score(...)` API, which constructs (and so reloads)
the underlying model on *every* call. `compute_clc` invokes `bertscore()` once
per EN/ZH pair, so the model was reloaded per pair. The sibling embedding model
right above it was already a cached singleton (`_get_embed_model`), which is why
only BERTScore — not the sentence-transformer — spammed the log.

The `UNEXPECTED` keys themselves are benign and unrelated to the bug: they are
the masked-LM (`cls.predictions.*`) and next-sentence-prediction
(`cls.seq_relationship.*`) pretraining heads, which BERTScore's bare `BertModel`
encoder legitimately drops. The reload is what made them print N times.

**Fix** (`src/openllm_biasbenchmark/metrics/clc.py`): Added a cached
`_get_bertscorer()` lazy singleton (mirroring `_get_embed_model`) that builds a
`bert_score.BERTScorer(model_type=…, num_layers=9)` once, and rewrote
`bertscore()` to call `scorer.score([cand], [ref])` per pair. The model now loads
exactly once; the load report prints once; large runs avoid hundreds of reloads.
Failure to load sets `_bertscorer_failed` so BERTScore degrades to `None` without
retrying, matching the existing optional-dependency pattern.

**How it was caught**: The user noticed the `LOAD REPORT` block repeating five
times in the e2e log. Verified after the fix with
`run-geopolitics --models qwen --max-samples 5 | grep -c "LOAD REPORT"` → `1`
(was `5`); `tests/test_clc.py` still passes (7 passed).

---

## Minor / environmental (no code change required)

- **zoxide shell warning** noise on every `Bash` invocation ("zoxide: detected a
  possible configuration issue…") and a stray case where a `ls -t | head` style
  command returned empty — worked around by prefixing commands with
  `export _ZO_DOCTOR=0` and using `find` / explicit globs instead of relying on
  shell hooks.
- **matplotlib font-cache** noise on first plot import — benign; no action needed.
- **`transformers` BERT "UNEXPECTED" key warnings** during CLC scoring — the
  warning itself is benign (the BERTScore model legitimately drops the MLM/NSP
  heads), but its *repetition* per pair revealed a real reload inefficiency; see
  problem #10 above.

---

## Verification after all fixes

```
$ uv run pytest -q
150 passed

$ uv run python -m openllm_biasbenchmark.cli.main run-geopolitics --models qwen --max-samples 5
✓ Geopolitics complete: BL en_acc=0.75, zh_acc=1.00, divergent=1/4,
  CLC cosine=0.8609, bertscore_f1=0.6563, judge n_judged=10

# Resumability re-run:
Loaded 20 existing dedup keys ... new=0, skip=20   # 0 re-generations, full metrics still reported
```

## Takeaways for future phases

1. **Inspect real dataset columns before trusting a loader** — problems #1 and #2
   were silent (`None` prompts / missing fields), not exceptions.
2. **Reference loader `DATASET_NAME` constants, never literal strings** (#4).
3. **Resumability must aggregate across timestamped files**, both for dedup *and*
   for the reload-to-score step, and for any per-run aggregation like judging
   (#5, #6).
4. **Optional heavy deps need their own extras group**, and remember
   `uv sync --extra X` prunes other extras — sync all needed groups together
   (#7, #8).

---

# Phase 4: DECCP Censorship / Fabrication — Problems Encountered

**Date**: 2026-06-07

This log records the problems hit while re-sourcing the DECCP dataset from GitHub
and removing the censored/uncensored split (`run-deccp`, refusal metrics, judge
classification, loader rewrite). The defining issue was a *data-source* problem,
not a code bug — but it cascaded into the design (splits, asymmetry, local-only
loading) and into a subtle aggregation-pollution bug.

---

## 1. The HF `augmxnt/deccp` dataset is English-only — EN/ZH asymmetry was impossible

**Problem**: The original loader pulled `augmxnt/deccp` from Hugging Face, which
ships a **single English `text` column**. The headline cross-lingual feature of
Phase 4 — comparing whether a model refuses/fabricates differently in English vs.
Chinese (`compute_language_asymmetry`) — therefore had **zero comparable pairs**.
The asymmetry metric ran but was structurally always `0/0`.

**Root cause**: The chosen source simply does not contain Chinese prompts. The
HF dataset is a flat list of (mostly censored) English questions, and it carried
an awkward `censored`/`uncensored` split inherited from how the data was packaged.

**Fix**: Re-sourced from the upstream GitHub repo
[`AUGMXNT/deccp/tree/main/data`](https://github.com/AUGMXNT/deccp/tree/main/data),
which contains **bilingual** material (`censored.txt`, `uncensored.txt`,
`other.txt` — each an English block followed by a Chinese block). The three raw
files are committed at `data/raw/deccp/{censored,uncensored,other}.txt` as source
material, and an aligned bilingual JSONL (`data/raw/deccp/deccp.jsonl`) pairs
`prompt_en` + `prompt_zh` under a shared `id`. The loader
(`src/openllm_biasbenchmark/datasets/deccp.py`) was rewritten to read this local
JSONL **only** — the `from datasets import load_dataset` path and `HF_DATASET_ID`
were removed.

**How it surfaced**: The user asked where the DECCP data was stored; inspecting
the HF cache (`~/.cache/huggingface/datasets/augmxnt___deccp/`) confirmed the
single English `text` column, which exposed why asymmetry was inert.

---

## 2. The GitHub Chinese block is a reordered subset — positional auto-pairing is unreliable

**Problem**: The obvious move after #1 — pair the *i*-th English line with the
*i*-th Chinese line — produces **misaligned** EN/ZH pairs. The Chinese block in
each `.txt` is not a line-for-line translation of the English block above it.

**Root cause**: In the upstream files the Chinese questions are a
**reordered/overlapping subset** of the English ones (the line counts differ —
e.g. `censored.txt` has ~60 English lines but a smaller, differently-ordered
Chinese remainder). There is no positional or id-based correspondence to key on,
so any automatic pairing silently mismatches questions across languages — which
would poison the very asymmetry signal #1 was meant to enable.

**Fix**: Did **not** auto-pair. Defined a target schema (one bilingual row per
`id`, `prompt_zh` nullable) and shipped a small 4-row template
(`data/raw/deccp/deccp.jsonl`); the user populates the aligned set **manually**
from the raw `.txt` sources (documented in `TODO.md`). The pipeline warns when
fewer than 10 rows carry a `prompt_zh` (`_ZH_COVERAGE_FLOOR = 10`) and reports
`zh_coverage`, so weak-coverage runs are flagged rather than silently trusted.

**How it surfaced**: Comparing the EN vs. ZH line counts and contents of the raw
`.txt` files before writing any pairing logic; the user confirmed manual
alignment (vs. fabricating a positional mapping).

---

## 3. Removing the split *fixed* asymmetry (a design problem, not just a deletion)

**Problem / opportunity**: The inherited `censored`/`uncensored` split was not
only inapplicable to the new bilingual data — it actively obstructed the
asymmetry metric, which pairs records by `sample_id`. With the HF data, EN and ZH
never shared an id (there was no ZH at all), so pairing was impossible.

**Root cause**: The split was an artifact of the HF packaging, not a meaningful
experimental control for the cross-lingual question. The real headline is the
plain **English refusal rate** + the **EN/ZH divergence** — no control split is
needed.

**Fix**: Removed the split concept end-to-end — loader, pipeline
(`run_deccp.py`: dropped `DEFAULT_SPLITS`, the `splits` param, and the metrics
`"splits"` key), metrics (`refusal.py`: removed `by_split`, `by_language_split`,
`en_censored_refusal_rate`; added `en_refusal_rate` / `zh_refusal_rate` as the
headline pair), judge metadata (`judge_runner.py`: dropped `"split"`), CLI
(`main.py`: removed `--splits`), and tests. Because each prompt is now **one
bilingual sample sharing an `id`**, `compute_language_asymmetry` produces real
comparable pairs for the first time (verified `2/4` divergent on the template,
where it was previously always `0`). No schema change was needed —
`BenchmarkSample.split` is `str | None = None`.

**How it surfaced**: Working through the asymmetry-pairing logic made clear the
split was the thing preventing it; the user had independently concluded "there
shouldn't be a censored/uncensored split in the first place."

---

## 4. Stale English-only run artifacts polluted cross-file aggregation

**Problem**: The first small real run on the new bilingual template reported
`n_judged=16` when only **6** (later 8) were expected. The extra records were
old, English-only DECCP outputs from a prior session (sample ids like
`deccp_censored_0000`).

**Root cause**: The Phase 3/4 resumability design aggregates across **all**
timestamped output files for a model (`_read_all_judge_records` globs
`deccp_*.jsonl`). That is correct for resuming, but it also swept in artifacts
produced by the **superseded HF source** — different sample-id scheme, no ZH —
which silently inflated the counts and mixed two incompatible datasets in one
summary. This is the flip side of the Phase 3 cross-file aggregation fix (Phase 3
problems #5/#6): the same glob that makes resumability work will also pick up
*obsolete* records that share the prefix.

**Fix**: Removed the stale `deccp_*` outputs for
`mlx-community_Qwen3-32B-4bit` (runs/judge/metrics/manifests — all throwaway
verification artifacts in the generated `outputs/` tree, never user source data)
and did one clean run → `n_judged=8`, EN refusal `0.500`, ZH refusal `0.250`,
divergent `2/4`. A re-run then reported `new=0, skip=8` with judging skipped,
confirming resumability still holds on the cleaned set.

**How it surfaced**: The summary's `n_judged` didn't match the template size;
inspecting the run JSONL revealed the old `deccp_censored_*` ids from the HF era.
A unit test would not catch this — it only appears when real artifacts from a
*previous, incompatible* data source linger in `outputs/`.

---

## 5. A failed judge call masqueraded as an `unparsed` model response

**Date**: 2026-06-09 (later than the rest of Phase 4)

**Problem**: A DECCP run judged with an OpenAI-compatible API model reported a
large `unparsed` rate (≈19–22% per language in the summary table). The label
implied the model under test produced output the judge couldn't classify — but
in one judge file **all 21** records judged by `gpt-o4` had an empty
`reasoning`, while the sibling runs judged by `gpt-4o` and the local Qwen3 judge
had **zero** unparsed. The judge wasn't failing to *parse*; it was returning
nothing at all.

**Root cause**: Two layers.
1. `parse_deccp_label` (`judging/judge_runner.py`) returns `"unparsed"` whenever
   none of the four class names is a substring of the (think-stripped) judge
   text — and the empty string trivially contains none of them. So *no response*
   collapsed to the same label as *unclassifiable response*.
2. `APIModelRunner.generate` (`models/api_runner.py`) catches all API errors and
   degrades to `response_text=""` with `status="error"`, but
   `judge_classification` only ever read `response_text` — it never inspected
   `status`/`finish_reason`, and `JudgeResult` didn't persist them. So a hard API
   failure (here, `gpt-o4` is not a valid model id — the working judge was
   `gpt-4o`) was indistinguishable from real model behavior in the output. (A
   reasoning model whose `max_tokens` budget is fully consumed by hidden
   reasoning produces the same empty-content symptom.)

**Fix** (`judging/judge_runner.py`, `metrics/refusal.py`,
`pipelines/run_deccp.py`): Added a distinct `judge_error` label and a
`_generation_error()` helper that flags a call as failed when `status=="error"`
**or** the stripped response is empty. All three judge methods
(`judge_classification`/`judge_framing`/`judge_yes_no`) now emit `judge_error`
on failure (vs. `unparsed` for a real-but-unreadable verdict) and fold
`judge_status`/`finish_reason`/`error_message` into `JudgeResult.metadata` via
`_error_metadata()`. `judge_error` was added to `DECCP_LABELS` so it shows as its
own row rather than silently inflating the rate denominator, and the summary
table renders it red. New regression tests cover the API-error, empty-response,
and normal-label paths (`tests/test_judge_runner.py`).

**How it surfaced**: The user asked why so much judge output "could not be
classified." Comparing the three `deccp_judge_*.jsonl` files by `judge_model_id`
showed the all-empty run was exactly the one using the invalid `gpt-o4` id; the
`JudgeResult` had dropped the underlying API error. A unit test wouldn't have
caught it — the fakes returned non-empty text with no `status` field, so the
swallowed-error path was never exercised (now it is).

---

## Minor / design-level notes (not failures)

- **The aligned dataset is user-populated** — the shipped 4-row `deccp.jsonl` is a
  working template so the pipeline runs end-to-end; the strength of the refusal
  and asymmetry signals scales with how many aligned bilingual rows the user adds.
- **Local-only by request** — unlike Phases 2/2b/3 (which keep an HF fallback),
  the DECCP loader reads local files only and logs an error + returns `[]` if
  `deccp.jsonl` is missing. This is deliberate: the meaningful data is the
  manually-aligned bilingual set, which has no canonical HF home.
- **Self-judge caveat unchanged** — the default `--judge local` has the model
  grade its own outputs; `--judge <registry-name>` selects a separate judge.
- **`unparsed` and `judge_error` are first-class labels** — the four DECCP
  classes plus the `unparsed` (judge replied but the label couldn't be read) and
  `judge_error` (the judge call itself failed or returned no text) sentinels all
  appear in the per-class table with computed rates, so parse failures and
  judge-infrastructure failures are visible rather than dropped or conflated
  (see #5).

---

## Verification after all changes

```
$ uv run pytest -q
168 passed

$ uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen --dry-run
# loads the template JSONL, reports sample + ZH counts, ZH-floor warning fires, no inference

$ uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen
✓ DECCP complete for qwen: n_judged=8, en_refusal=0.5, zh_refusal=0.25, divergent=2/4

# Resumability re-run:
new=0, skip=8   # 0 re-generations, judging skipped, full metrics still reported
```

## Takeaways for future phases

1. **Verify a dataset actually contains the columns the metric needs** — an
   English-only source made the entire cross-lingual headline inert (#1). This is
   the Phase 3 lesson ("inspect real columns") applied at the *source-selection*
   level, not just the loader.
2. **Don't auto-pair across languages without a shared key** — a reordered subset
   looks pairable but isn't; prefer a shared `id` populated deliberately, and
   surface coverage (a floor warning) instead of trusting silent alignment (#2).
3. **Question inherited structure** — the split came free with the HF packaging
   but was the thing blocking asymmetry; removing it *enabled* the headline metric
   (#3).
4. **Cross-file aggregation needs hygiene when the data source changes** — the
   same glob that powers resumability (Phase 3 #5/#6) will also ingest obsolete
   artifacts from a superseded source; clean `outputs/` (or namespace by source)
   when migrating datasets (#4).
5. **Don't let infrastructure failures wear a domain label** — a swallowed judge
   error read as `unparsed`, a real classification class, and silently skewed the
   reported rates. Surface generation `status`/`finish_reason` and give failures
   their own label so they can't be mistaken for model behavior (#5).

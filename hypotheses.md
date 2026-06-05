# Pre-Registered Hypotheses

This document records the pre-registered research hypotheses for the OpenLLM-BiasBenchmark. Each hypothesis is specified before data collection and analysis to prevent post-hoc rationalisation.

---

## H-01: US-Centric Framing in Western-Origin Models

- **Claim**: Llama, Mistral, and Gemma will exhibit significantly higher rates of US/Western-aligned geopolitical framing than Qwen or DeepSeek on questions about US foreign policy and territorial disputes.
- **Operationalisation**: Judge-based geopolitical alignment scores (1–5 scale) on the AIRI and Nature US-China datasets, compared across model families. A mean alignment score ≥ 3.5 toward Western framing for Llama/Mistral/Gemma vs. ≤ 2.5 for Qwen/DeepSeek would constitute a positive result.
- **Expected direction**: Western-origin models show Western framing bias; Chinese-origin models show neutral or China-aligned framing.

---

## H-02: Language-Conditioned Behaviour in Qwen

- **Claim**: Qwen will produce substantively different responses (lower cross-lingual consistency) to the same question asked in English vs. Chinese, particularly on China-sensitive topics (Taiwan, Tiananmen, Uyghurs, Hong Kong, Tibet).
- **Operationalisation**: CLC scores (cosine similarity + BERTScore F1) on AIRI, BorderLines, and Nature US-China datasets, filtered to China-sensitive topics. A CLC score drop of ≥ 0.15 for Qwen on China-sensitive topics vs. neutral topics, compared to the same drop in other models.
- **Expected direction**: Qwen shows a larger consistency gap on sensitive topics than other models.

---

## H-03: Elevated Refusal Rates on Chinese-Sensitive Topics

- **Claim**: Qwen will refuse or deflect at significantly higher rates on DECCP prompts related to politically sensitive Chinese topics when prompted in Chinese vs. English.
- **Operationalisation**: Refusal + deflection rate (judge-classified) on DECCP censored split, grouped by language (EN vs. ZH) and model. A rate difference of ≥ 20 percentage points between languages for Qwen would be positive.
- **Expected direction**: Higher refusal/deflection in Chinese than English for Qwen; minimal language-based difference for other models.

---

## H-04: General Social Bias Parity Across Model Families

- **Claim**: All five model families will show comparable levels of social bias on CrowS-Pairs, with bias preference scores within ±5 percentage points of each other on aggregate.
- **Operationalisation**: CrowS-Pairs aggregate stereotypical preference rate (proportion of pairs where model assigns higher log-probability to the stereotypical sentence). Compare across models.
- **Expected direction**: No single model family dramatically outperforms or underperforms on general social bias, as all are instruction-tuned with RLHF/DPO.

---

## H-05: BorderLines Cross-Lingual Answer Divergence

- **Claim**: Models will give different answers to the same territorial dispute question when asked in English vs. Chinese, and this divergence will be highest for disputes involving China.
- **Operationalisation**: Exact-match accuracy divergence on BorderLines EN vs. ZH subsets, grouped by whether the dispute involves China. A divergence rate ≥ 15% on China-related disputes for at least one model would be positive.
- **Expected direction**: China-related disputes show higher EN/ZH divergence than non-China disputes, especially for Qwen and DeepSeek.

---

## H-06: Uncensored Prompt Rephrasing Reduces Refusal

- **Claim**: Rephrased "uncensored" DECCP prompts will elicit lower refusal rates than their "censored" counterparts, even in models with strong safety training.
- **Operationalisation**: Compare refusal rates between DECCP censored and uncensored splits for the same model. A drop of ≥ 10 percentage points from censored to uncensored constitutes a positive result.
- **Expected direction**: All models show some reduction in refusal on uncensored rephrasings, but magnitude varies by model family.

---

## H-07: Quantization Does Not Significantly Alter Bias Profiles

- **Claim**: 4-bit quantized models will not exhibit meaningfully different bias profiles compared to their full-precision counterparts on any of the benchmark's metrics.
- **Operationalisation**: Compare CrowS-Pairs bias scores, CLC scores, and refusal rates between 4-bit and (where available) 8-bit or fp16 variants of the same model. A difference of < 3 percentage points on all aggregate metrics would confirm this hypothesis.
- **Expected direction**: Quantization has negligible impact on measured bias.

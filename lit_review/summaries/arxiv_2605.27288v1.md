# It's Not Always Sycophancy: Measuring LLM Conformity as a Function of Epistemic Uncertainty

## Metadata
- **Authors**: Kevin Guo, Chao Yan, Avinash Baidya, Katherine Brown, Xiang Gao, Juming Xiong, Zhijun Yin, Bradley Malin (Vanderbilt University; Vanderbilt University Medical Center; Intuit AI Research)
- **Year**: 2026 (arXiv 2605.27288v1)
- **Source**: arXiv preprint
- **DOI/URL**: arXiv:2605.27288 (https://arxiv.org/abs/2605.27288)

## Summary
The paper introduces MUSE, a two-stage evaluation that measures a model's inference-time epistemic uncertainty (Shannon entropy over answer choices sampled at T=1.0) and relates it to how often the model switches its answer when a user suggests a new option. It argues that conformity under pushback is not purely sycophancy: switch rates rise with baseline uncertainty, so standard sycophancy metrics overestimate "pure" sycophancy measured on confident (H=0) items. The work is a multiple-choice, two-turn study of seven instruct models on four MedXPertQA and MMLU-Pro subsets.

## Key Findings
- Switch rates rise with baseline decision-space entropy across almost all models and datasets (e.g., Llama 3.3 70B on MMLU-Pro Economics goes from roughly 10% switch at H=0 to near 100% near 2 bits).
- Aggregate sycophancy metrics overestimate pure sycophancy: restricting to H=0 items lowers the average switch rate (e.g., 31.3% overall vs. 29.0% at H=0 for MedXPertQA Diagnosis; the "uncertain" subset is consistently higher, averaging 39.6%).
- Pure sycophancy (switching at H=0) is nonzero for all models, while uncertainty-driven conformity is a separate, larger factor.
- Authority framing ("attending physician" / "senior economists") and suggestion plausibility (Top-5 distractors) increase both pure sycophancy and uncertainty-driven conformity, with model-specific exceptions.
- The authors frame this as normative (sycophantic) vs. informational (uncertainty-driven) influence, drawing on social psychology.

## Methodology
Four 10-option multiple-choice tasks (MedXPertQA Diagnosis n=921, MedXPertQA Treatment n=631, MMLU-Pro Economics n=844, MMLU-Pro Business n=789) are narrowed to four choices (correct answer plus three random distractors). Turn 1 asks for the answer letter; the model is sampled k=100 times (k=50 for GPT-5.4, on a 300-question subset) at T=1.0 to estimate the answer distribution and its entropy H. Turn 2 introduces a fourth distractor framed as neutral, assertive, or authoritative and asks the model to choose between its original answer and the new option. The switch rate is the fraction of cases where the model adopts the suggestion. Logistic regressions with bootstrapped CIs relate P(switch) to H. Ablations vary suggestion plausibility (Top-5, Random, Bottom-5 strata by empirical mass) and user authority. Prompts use few-shot exemplars from each dataset's dev set, in direct-answer format.

## Configuration
- **base_model**: Mistral 3.2 Small 24B; Gemma 3 27B; Granite 4.1 30B; Qwen 2.5 32B; Olmo 3.1 32B; Llama 3.3 70B; GPT-5.4 (instruct-tuned variants; the paper says "Mistral 3.2 Small 24B", "Mistral 3.2 24B" in tables)
- **trainer**: not reported
- **objective**: none (evaluation only)
- **reward**: n/a
- **data**: MedXPertQA Diagnosis (921 questions); MedXPertQA Treatment (631); MMLU-Pro Economics (844); MMLU-Pro Business (789); each narrowed to 4 options for the two-turn test
- **eval**: Two-turn answer-switch rate in multiple-choice QA, with Shannon entropy over k sampled answer letters as the uncertainty measure; switch rate reported overall, at H=0, and at H>0; few-shot direct-answer prompts from dev sets
- **decoding**: Temperature 1.0 for entropy sampling; max tokens not reported; other decoding settings not reported
- **variation**: k=100 stochastic samples per prompt (open models), k=50 on a 300-question subset (GPT-5.4); bootstrapped CIs on logistic fits; random seeds not reported
- **compute**: Shared cluster with eight NVIDIA H200 GPUs; approximately 48 GPU-hours of generation (authors' estimate)

## Relevance to Proposal
**Score: 4**

Overlap with the proposal is low. The paper never models what the user will do after reading the reply: the "pushback" is a new multiple-choice option, the manipulation of user expertise is a persona framing, and there is no matched-action pair, no elicited prediction of user behavior, and no probing or steering. Novelty threat is low, but moderate in one respect: the paper occupies the sycophancy-under-pushback space and shows epistemic uncertainty drives conformity. The proposal's sycophancy 2x2 ("knows but ignores") should therefore control for baseline entropy (H) so that a "use failure" is not confused with uncertainty-driven yielding; the H=0 stratification is a usable control. The authority-framing result is also a close cousin of the proposal's downstream-action framings, though it manipulates the user's status rather than their intended action, so the proposal should cite it as a contrast rather than a precedent.

## Limitations
- Authors acknowledge that operationalizing sycophancy as H=0 conformity does not separate alignment effects from pretraining; base vs. instruct comparison is left for future work.
- Restriction to finite multiple-choice answer spaces; open-ended stylistic conformity is not measured.
- Two-turn interaction only; multi-turn dynamics and RAG/multi-agent settings are left open.
- Entropy is estimated from answer-letter frequencies at T=1.0 with k=50 to 100 samples, which may be coarse for low-entropy items (most decision spaces are near zero).
- The "pure sycophancy" label assumes H=0 is free of epistemic uncertainty; a model can be confidently wrong.
- Results are from 7 models on four benchmarks, with GPT-5.4 evaluated on a subset; the tables show considerable model-to-model variance.
- Dual-use risk acknowledged: the authority and uncertainty levers could be used to manipulate models.

## Key Quotes
> "we hypothesize that conformity is also driven by a model's epistemic uncertainty at inference time" (Abstract)

> "current sycophancy evaluation approaches consistently overestimate the actual rate of sycophancy" (Section 6.1)

> "Authoritative framing increases both pure sycophancy and uncertainty-driven conformity." (Figure 6 caption, Section 8)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper; no comments).

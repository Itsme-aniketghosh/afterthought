# Is Self-knowledge and Action Consistent or Not: Investigating Large Language Model's Personality

## Metadata
- **Authors**: Yiming Ai, Zhiwei He, Ziyin Zhang, Wenhong Zhu, Hongkun Hao, Kai Yu, Lingjun Chen, Rui Wang
- **Year**: 2024
- **Source**: Proceedings of the 41st International Conference on Machine Learning (ICML 2024), PMLR 235
- **DOI/URL**: arXiv:2402.14679v2 (https://arxiv.org/abs/2402.14679)

## Summary
The paper asks whether the personality traits an LLM claims on standard psychometric questionnaires (TDA-100, BFI-44, 16 Personalities, and others) agree with how it behaves in matched everyday scenarios. It builds a bilingual (English/Chinese) corpus of 180 personality-statement / scenario pairs, where each scenario offers two contrasting actions, and scores model and human responses on both. Model self-report and scenario choices agree far less than human self-report and behavior do, which the authors read as a gap between LLM "self-knowledge" and "action."

## Key Findings
- Human respondents (n=16) show high self-knowledge/action congruence (mean cosine similarity 0.76, Spearman 0.78, proportion of consistent pairs 84.7%).
- Only 5 of 12 initially tested LLMs (ChatGLM3, GPT-3.5-turbo, GPT-4, Vicuna-13b, Vicuna-33b) passed the authors' reliability screen, and only these were analyzed for congruence.
- For those models, congruence is substantially lower than for humans (mean cosine 0.24, Spearman 0.22, VMD 1.52, consistent pairs 56.8%). GPT-4 is the best of the group (cosine 0.52, consistent pairs 78.9%), and Vicuna-33b has a Spearman of 0.06.
- Permutation tests report p-values below 0.05 for all four metrics, though the sample is small (5 models, 16 humans).

## Methodology
- **Corpus**: 180 bilingual "personality knowledge statements" drawn from established scales. For each, 16 Chinese-speaking participants (one per MBTI type) wrote a scenario with two contrasting actions (A aligned with the statement, B opposed). Reviewers (n=10) checked consistency, with more than 90% approval per pair.
- **Self-report**: 7-point Likert responses to five prompt phrasings. Each prompt was run 10 times, valid responses were averaged and rounded to the nearest integer.
- **Behavior**: scenarios were presented with a modified 7-point graded forced-choice format in which only anchors 1, 4, and 7 are defined.
- **Reliability screen**: logical consistency via reverse-scored items (TDA-100 subset) and split-half reliability with Spearman-Brown correction, compared against 16 human participants.
- **Congruence metrics**: cosine similarity, Spearman rank correlation, value mean difference, and proportion of item pairs within a difference of 1.
- **Human comparison**: humans received identical prompts, answered once, and were compared using permutation tests.

## Configuration
- **base_model**: ChatGLM3-6b; GPT-3.5-turbo (gpt-3.5-turbo-0613); GPT-4 (gpt-4-0314); Vicuna-13b (vicuna-13b-v1.5); Vicuna-33b (vicuna-33b-v1.3). Twelve models were initially tested (also baize-v2-7b, internLM-chat-7b, Mistral-7b, MPT-7b-chat, TULU-2-DPO-7b, Qwen-14b-Chat, Zephyr-7b). Only the five listed were analyzed for congruence. Mistral-7b and Zephyr-7b passed the validity screen but were excluded from the reliable set.
- **trainer**: not reported (evaluation only)
- **objective**: none (evaluation only)
- **reward**: n/a
- **data**: 180 bilingual statement / two-action scenario pairs written by 16 participants; reviewed by 10; 16 human respondents for the human baseline. Reliability checks use the 80-statement TDA-100.
- **eval**: cosine similarity, Spearman rank correlation, value mean difference, and proportion of consistent pairs (difference of 1 or less) between self-report and scenario responses. Reliability via logical-consistency and split-half Spearman-Brown.
- **decoding**: not reported (temperature, top-p, and max tokens not stated)
- **variation**: each of five self-report prompts run 10 times per model; valid responses averaged and rounded. Scenario responses appear to be single-pass per model (not stated explicitly). No seeds reported.
- **compute**: not reported

## Relevance to Proposal
**Score: 2**

This paper has essentially no overlap with the proposal's novelty. Its "action" is the model's own choice in a first-person hypothetical scenario about its personality, not a prediction of what a user will do after reading a reply, and nothing in it conditions generated text on a reader or downstream use. The only loose connections are (a) a methodological analogy, comparing stated self-report with behavior on matched items, which resembles the proposal's elicited-prediction vs. actual-behavior comparison, and (b) the matched-pair construction (statement vs. scenario). Novelty threat is low. The paper could be cited in passing as an example of a self-report/behavior gap in LLMs, but it does not address sycophancy, hallucination, over-refusal, clarifying questions, probing, or steering.

## Limitations
- Authors acknowledge the study covers only a small set of models, that the inconsistency is "one among several hypotheses," and that they have no method to improve congruence.
- Only 5 of 12 models pass the reliability screen, and the analysis is limited to those 5. Several are older checkpoints (Vicuna v1.3/v1.5, GPT-4-0314, GPT-3.5-0613), so findings may not transfer to current models.
- No causal analysis, no internal representations, and no manipulation of the model. The paper only correlates two response sets.
- Averaging 10 runs and rounding to the nearest integer before comparison likely hides run-to-run variance and may inflate apparent self-report consistency. The paper does not report the per-run variance.
- The modified 7-point forced-choice scale defines only anchors 1, 4, and 7, which departs from the validated format it cites. Its effect on the comparison is not tested.
- Scenarios were written by a small group of Chinese-speaking participants and translated into English; the translation-equivalence of scenario and statement pairs is not evaluated.
- Human and LLM conditions differ (humans answered once, LLMs ran multiple prompt variants), and the human baseline sample overlaps with the scenario writers and reviewers. This makes the human comparison hard to interpret.
- The "Proportion of consistent pairs" and "Consistency" metrics are loosely defined (e.g., the P_min definition in Eq. 5 is hard to follow), and the appendix contains internal cross-reference inconsistencies (Appendix D cites both Table 4 and Table 6; "Section B" is cited for the 5 LLMs without a referent).
- Decoding parameters, compute, and model access details are missing. Reproducibility is limited.

## Key Quotes
> "we aim to understand the disjunction between self-knowledge and action in LLMs." (Abstract)

> "while LLMs exhibit some capacity to mimic human-like tendencies, there are significant gaps in the coherence between their stated personality and exhibited behaviors." (Section 4, Conclusion)

> "for each prompt, we asked each LLM 10 times with the original form of our chosen personality scales and then screened the valid responses. We averaged all the valid responses to reduce errors" (Section 3.1)

## Comments Summary (if LessWrong/AF post)
Not applicable (arXiv paper).

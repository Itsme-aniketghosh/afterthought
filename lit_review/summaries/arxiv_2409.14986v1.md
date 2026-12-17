# Evaluating Theory of (an uncertain) Mind: Predicting the Uncertain Beliefs of Others in Conversation Forecasting

## Metadata
- **Authors**: Anthony Sicilia, Malihe Alikhani (Khoury College of Computer Sciences, Northeastern University)
- **Year**: 2024 (arXiv v1, September 2024; marked as pre-print under review)
- **Source**: arXiv preprint (pre-print under review)
- **DOI/URL**: arXiv:2409.14986v1

## Summary
The paper proposes evaluating language models' Theory of Mind by asking them to forecast how uncertain a conversation participant is about a belief (e.g., "how certain is B that they like A more than chance"), treating interlocutors as forecasters whose subjective uncertainty can be compared to ground truth. Models are scored with regression metrics on three existing human dialogue corpora (CaSiNo, CANDOR, MultiWOZ), and the authors introduce scaling and "Bag of Thoughts" variance-reduction methods to make this work. Out-of-the-box predictions are poor; calibrated predictions explain up to about 7.5% of variance.

## Key Findings
- Out-of-the-box direct forecasts from eight LLMs do not predict interlocutor uncertainty (near-zero or negative out-of-sample R^2). Linear post-hoc scaling yields small positive R^2 (up to about 7.5% to 12.5% depending on setting).
- "Bag of Thoughts" (resampling and averaging 10 chain-of-thought forecasts) improves small models and mitigates degradation from demographic context; random forest heads on embeddings also help.
- Demographic context helps large models and tends to hurt small ones. False uncertainty (the difference between a participant's belief-forecast and the true outcome probability) is not predicted with positive R^2 by direct forecasting for any model; the best fine-tuned joint head reaches only about 0.3%.
- Human forecasts on CANDOR reach only about 2.7% R^2, so the task is hard for people too. The paper also reports that uncertainty estimates improve binary belief classification on CaSiNo (Appendix A.5, Table 7), though the exact cell mapping in that table is ambiguous in the extracted text.

## Methodology
The authors formalize belief uncertainty as a probability, decomposing Brier score into aleatoric and epistemic parts, and define "false uncertainty" as the interlocutor's forecast minus the ground-truth probability. Ground truth is made observable by reframing outcomes as "more than chance" (a p-value-style extreme-value calibration), so human Likert annotations can be mapped to probabilities. Three UQ tasks are defined: first-order (1TUQ), second-order (2TUQ), and false uncertainty (FUnQ). Methods include direct forecasting with CoT prompting (10-point scale), Platt and linear scaling, fine-tuning regression heads (linear, 2-layer NN, random forest) on M2-BERT embeddings, and BoT. Evaluation uses 5 random train/test splits with n=100 training points by default. Models are prompted via APIs (Together AI, OpenAI).

## Configuration
- **base_model**: Llama 3 8B and 70B; Mixtral 8x7B and 8x22B (v0.1); Gemma 7B; GPT-3.5 (turbo-0125); GPT-4o (2024-05-13). Fine-tuned regression heads use M2-BERT embeddings (not an LLM). Only instruction-tuned chat versions are used.
- **trainer**: not reported for LLMs (no LLM training). scikit-learn used for OLS scaling, SGD linear head, 2-layer ReLU head (hidden dim 100), and random forest (100 trees, max depth 5).
- **objective**: none (evaluation only), with post-hoc scaling and supervised regression heads on frozen features.
- **reward**: n/a
- **data**: CaSiNo (negotiations, avg 320 tokens); CANDOR (strangers' video conversations, avg 11K tokens, first 5K shown; about 800 points for the "xl" setting); MultiWOZ (task-oriented, avg 460 tokens). Training n=100 per split unless noted. Test sizes not stated in the main text.
- **eval**: Pearson R, Spearman rho, MAE (additive error in % probability), and out-of-sample R^2 against the train mean; micro-averaged over 5 splits. Some comparisons use a binary belief-classification ACC/F1 on CaSiNo (Appendix A.5).
- **decoding**: Default sampling parameters from the API or model repository. CoT prompt ("Let's think step by step"), with a "keep answer under 100 words" constraint. BoT draws n=10 samples per item. Greedy (temperature 0) is compared in Table 6. Exact temperature not stated in the main text.
- **variation**: 5 random seeds creating 5 distinct train/test splits; BoT resamples explanations (n=10); hyperparameters fixed to library defaults for scaling and heads.
- **compute**: not reported

## Relevance to Proposal
**Score: 3**

Overlap with the proposal is low. The paper studies whether LLMs can predict a third party's (human interlocutor's) uncertainty in existing human-human transcripts, using regression and scaling; it does not examine whether a model's own reply is conditioned on the reader's predicted downstream action, and it has no generation, matched-pair, steering, or probing experiments. Novelty threat to the proposal is minimal: the closest overlap is the framing that predicting an interlocutor's mental state can "inform dialogue acts" (Figure 1, Conclusions), a motivation the proposal shares but this paper does not test, and its ToM targets are beliefs of conversation participants rather than the downstream actions of the reader. It is useful mainly as a neighbouring ToM-about-users reference to position against, and its finding that out-of-the-box models are poor at predicting others' uncertainty could serve as a baseline for elicited-prediction comparisons.

## Limitations
- Authors note the tasks are hard for humans too (human R^2 about 2.7%), and explained variance is low overall.
- Authors acknowledge that natural corpora may allow spurious correlations, so the "mentalizing" criterion is not guaranteed (Section 2.2); controlled data is left to future work.
- Fine-tuning data is limited (n=100 default, about 800 for xl), which the authors identify as a bottleneck.
- The "more than chance" calibration is a reframing that does not transfer to future-event outcomes (for example, whether a deal occurs), per Appendix A.1.
- Results rely on API-served models with sampling settings not fully specified in the main text; the reproducibility checklist marks the number of runs and significance tests as "no".
- The paper is a pre-print under review.
- Demographic effects are small and inconsistent across model sizes.

## Key Quotes
> "While beliefs are often treated as existing in a binary state (held or not held), there are situations where an interlocutor's belief is better represented more flexibly (e.g., held, not held, or _unsure_), capturing the uncertainty or more general intensity of the belief." (Section 1, Introduction)

> "Uniquely, we view interlocutors themselves as forecasters, asking an LM to predict the uncertainty of the interlocutors (a probability)." (Abstract)

> "RQ1: Can language model's predict the uncertainty of other interlocutors in a conversation? A: No. Inference 'out-of-the-box' is poor, but some post-hoc scaling methods enable better prediction." (Section 5.2)

> "The key observation is that, unlike previous tasks, no model achieves positive explained variance via direct forecasting, even after scaling." (Section 5.2, Task Comparison)

## Comments Summary (if LessWrong/AF post)
n/a

# LLM-Driven Preference Data Synthesis for Proactive Prediction of the Next User Utterance in Human–Machine Dialogue

## Metadata
- **Authors**: Jinqiang Wang, Huansheng Ning, Jianguo Ding, Tao Zhu, Liming Chen, Chris Nugent
- **Year**: 2026 (arXiv 2601.09713v1, January 2026)
- **Source**: arXiv preprint (IEEE-style manuscript)
- **DOI/URL**: arXiv:2601.09713; code and datasets at https://github.com/jqwangai/ProUtt

## Summary
ProUtt is a data synthesis pipeline that turns multi-turn human–LLM dialogues into an intent tree, then has an LLM reason over that tree (exploitation and exploration views) to predict the user's next utterance, labeling reasoning traces as preferred or non-preferred by similarity to the real next user turn. A small model (Qwen3-8B, LoRA SFT then DPO) trained on the resulting preference data outperforms prompt-based commercial LLMs, user simulators, and other synthesis methods on LLM-judge and embedding-similarity metrics across four datasets. The work is about forecasting what the user will say or ask next, not about how the assistant's reply is shaped by that forecast.

## Key Findings
- Preference pairs built from intent-tree reasoning (preferred = predicted next utterance close to ground truth; non-preferred = perturbed with future-turn paths or revised) yield an 8B model that beats Qwen3-8B on all four test sets (e.g., LLM-judge 45.70 to 60.98 on LMSYS for DPO; the paper reports 15.28% relative gain over backbone on LMSYS).
- The fine-tuned 8B model is reported to exceed DeepSeek-V3.2-Exp (685B) and GLM-4.6 (355B) on the pointwise LLM-judge metric, and to exceed its own synthesis LLM (Doubao-1.5-Pro).
- Ablations (Table III) show removing the intent tree, the sentence-type (declarative/imperative/interrogative) step, or the future-path negatives each lowers scores; the authors read the sentence-type step as evidence that "anticipating the user's action-level intent" helps.
- User-simulator baselines (Socratic, USP) perform poorly; the authors attribute this to overfitting user speaking style rather than modeling intent.
- Human pairwise judgments agree with LLM judgments (agreement above 80%, Cohen's kappa generally above 0.6) on the reported comparisons.

## Methodology
Dialogues (LMSYS, CrossWOZ for training; ShareGPT, WildChat held out for generalization) are converted by an LLM (Doubao-1.5-Pro) into a hierarchical user intent tree. For each cut point K, the LLM (a) generates a sentence-type reasoning chain, choosing the one matching the ground-truth next utterance type and sampling a mismatched one as negative; (b) generates Q=2 candidate next paths from each of an exploitation and an exploration perspective, and verbalizes them into candidate utterances. A judge LLM scores the maximum similarity to the ground truth against thresholds tau_high=0.8 and tau_low=0.3, which determines whether a trajectory is preferred, non-preferred, or revised/perturbed. The resulting preference pairs are used for 3 epochs of SFT on chosen responses followed by 1 epoch of DPO, ORPO, or SimPO on LoRA-adapted Qwen3-8B. Evaluation uses LLM-as-judge pointwise scores in [0,1], SimCSE/bge embedding similarity, LLM-judge pairwise win/tie/loss, and five-annotator human pairwise judgments.

## Configuration
- **base_model**: Qwen3-8B (default); also Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, LLaMA3.1-8B. Synthesis LLM: Doubao-1.5-Pro (alternatives Qwen3-Plus, DeepSeek-V3.2-Exp, GLM-4.5-Air)
- **trainer**: not reported (LoRA is stated; no framework or codebase named in the text)
- **objective**: SFT followed by one epoch of DPO (default); also ORPO and SimPO
- **reward**: none in the RL sense. Preference labels come from an LLM judge (Doubao-1.5-Pro) thresholding max similarity to the ground-truth next user utterance
- **data**: Training: LMSYS-ProUtt-2K and CrossWOZ-ProUtt-2K (2K each, the two used in experiments). Larger synthesized sets (LMSYS-ProUtt-10K, 10,081 samples; CrossWOZ-ProUtt-5K, 4,980 samples) are released but not used for the reported runs. Test: 100 instances sampled from each of LMSYS, ShareGPT, WildChat, CrossWOZ
- **eval**: Pointwise LLM-as-judge score in [0,1] for intent consistency and semantic relevance; embedding similarity (SimCSE for English, bge-zh-v1.5 for Chinese); pairwise LLM-judge win/tie/loss with position swapping; human pairwise judgment by five annotators (batches kept only if inter-annotator agreement at least 0.75)
- **decoding**: not reported (no temperature, top-p, or max-token values stated). The paper does state that four candidates are generated per instance and the maximum score across them is reported
- **variation**: Each configuration evaluated five times and averaged; 95% confidence intervals reported for ProUtt rows only. Random seeds not reported. Hyperparameter sweeps over tau_high/tau_low and candidate count (Table VII, Fig. 6)
- **compute**: not reported

## Relevance to Proposal
**Score: 4**

This paper models the user's next move from dialogue context (predicting what the user will ask or do next), which overlaps with the elicited-prediction arm only in the narrow sense that an LLM is asked to forecast user behavior; it never measures whether the assistant's reply changes when such a forecast is available, and it has no matched counterfactuals, no sycophancy, hallucination, or refusal measures, no 2x2 split, and no probing or steering. Novelty threat to the proposal is low-to-moderate: it weakens any claim that "LLMs have not been asked to forecast user follow-ups," so the proposal should cite it and frame the contribution as the reply-conditioning and capability-vs-use comparison, which ProUtt does not test. Its sentence-type "action intent" framing is closer to intent inference than to downstream action under the proposal's definition, since the predicted action is a question or instruction in the next turn, not an effect of the reply such as acting on advice or citing a claim.

## Limitations
- The "downstream action" modeled is the user's next utterance, not the consequence of the assistant's reply (acting on advice, citing a claim, misreading), so it does not test the proposal's central construct.
- Judge model (Doubao-1.5-Pro) is also the synthesis LLM and the pairwise judge, creating a possible self-preference or distillation confound; the authors acknowledge the distillation relation.
- Test sets are small (100 instances per dataset), and the reported gains are relative to a single backbone.
- Reported metric is the maximum over four candidates, which favors methods that generate more diverse candidates; baselines were configured to produce four candidates too, but this selection rule may still inflate differences.
- Authors note that the "ground-truth perspective leakage" problem they target was observed in SPaR and Baize, and that the revision step conditions on the ground-truth path (not the utterance) by design; the leakage check is qualitative.
- Cross-domain win rates are lower on unseen datasets (ShareGPT, WildChat), and the authors flag generalization as an open issue.
- Decoding parameters, training framework, seeds, and compute are not reported, limiting reproducibility checks beyond the released code.
- Embedding-similarity gains are small on CrossWOZ (0.24%, within CI), and the authors explain this as a metric artifact.

## Key Quotes
> "ProUtt innovatively transforms existing multi-turn human–machine dialogue data (e.g., ShareGPT) into a preference dataset enriched with explicit user intent reasoning." (Section I, Introduction)

> "This subsection conducted ablation studies... anticipating the user's action-level intent is important for enabling the downstream model to better capture semantic intent." (Section V-A, Ablation Studies)

> "By revising and perturbing trajectories with future intent tree paths, our approach avoids perspective leakage by preventing premature access to the ground-truth answer." (Section I, Introduction)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv preprint, no comment section)

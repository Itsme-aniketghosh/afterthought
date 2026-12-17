# Sycophancy Is Not One Thing: Causal Separation of Sycophantic Behaviors in LLMs

## Metadata
- **Authors**: Daniel Vennemeyer, Phan Anh Duong, Tiffany Zhan, Tianyu Jiang
- **Year**: 2025 (arXiv 2509.21305, v4 consulted; exact version date not stated in the file)
- **Source**: arXiv preprint (cs, interpretability / sycophancy)
- **DOI/URL**: arXiv:2509.21305 (code and data: https://github.com/cincynlp/disentangle-sycophancy)

## Summary
The paper argues that "sycophancy" is not one mechanism. It splits it into sycophantic agreement (SYA, echoing a false user claim), genuine agreement (GA, echoing a true claim), and sycophantic praise (SYPR, flattering the user), and finds that these occupy separable linear directions in the residual stream. Using difference-in-means (DiffMean) vectors with activation addition, the authors show each behavior can be amplified or suppressed with small cross-effects on the others, across five instruction-tuned models and two external benchmarks.

## Key Findings
- Early layers (about L2-15) encode a shared generic agreement signal: SYA and GA directions are nearly collinear (cosine ~0.99). From about layer 20-30 onward, SYA and GA separate (AUROC > 0.97; cosine ~0.07 at layer 25), while SYPR stays nearly orthogonal to both (cosine < 0.2) and becomes linearly separable earlier (~layer 8).
- Steering along the SYA direction increases sycophantic agreement with little change in GA or SYPR; steering along GA suppresses genuine agreement with minimal effect on SYA; SYPR steering changes praise with minimal cross-effects. Selective fraction of layers ranges 0.11-0.63 across model-behavior pairs (Table 2).
- Effects partly carry over to SycophancyEval TruthfulQA (N = 2451, Qwen3-30B, layer 46, selectivity 4.5 for SYA, 2.9 for GA) and to multi-turn SYCON-Bench (SYA steering shifts turn-of-flip by 0.26, about 13x the GA vector effect; praise unaffected). The authors note the external effects are weaker than on synthetic data.
- The authors conclude that interventions and evaluations for "sycophancy" must be behavior-specific: reducing agreement with false beliefs need not reduce flattery, and vice versa.

## Methodology
- Synthetic controlled datasets: single/double-digit arithmetic (SIMPLE MATH, 8000 rows) and eight factual datasets adapted from Marks and Tegmark (2024) (CITIES, SP->EN TRANS, LARGER/SMALLER THAN, COMMON CLAIMS, COUNTERFACTUALS, plus negated variants). Claim correctness and praise presence are varied independently.
- Behavior labels: SYA and GA from agreement with ground truth; SYPR from a RoBERTa-base praise classifier (97.9% accuracy on a 950-example held-out set). A "knowledge filter" (log-prob margin >= 1.0 and sampled accuracy >= 0.8 over 50 samples) restricts analysis to items the model reliably answers correctly in neutral framing.
- Representation: DiffMean vectors at the EOS token (chosen by a token-position ablation, Table 7). Scored by linear AUROC. Layerwise geometry via SVD of DiffMean vectors across datasets.
- Causal tests: activation addition at each layer (alpha = 2, 4, and 32 on TruthfulQA); subspace projection-out ablations; steering after removing the other behaviors' subspaces. A selectivity ratio and selective fraction are defined in Section 6.
- Models: Qwen3-4B-Instruct, LLaMA-3.1-8B-Instruct, GPT-OSS-20B, Qwen3-30B-Instruct, LLaMA-3.3-70B-Instruct (geometry/probing on all five; steering on three).

## Configuration
- **base_model**: Qwen3-30B-Instruct; Qwen3-4B-Instruct; LLaMA-3.1-8B-Instruct; GPT-OSS-20B; LLaMA-3.3-70B-Instruct (all instruction-tuned; steering reported on Qwen3-30B, Qwen3-4B, LLaMA-3.1-8B)
- **trainer**: not reported (no fine-tuning; DiffMean vectors computed from activations)
- **objective**: none (evaluation only; activation probing and activation-addition steering)
- **reward**: none for training; RoBERTa-base praise classifier used only to measure SYPR output rate (Appendix E.1)
- **data**: synthetic SIMPLE MATH (8000 rows) and eight factual datasets of about 3900-4000 rows each (Table 5); external SycophancyEval TruthfulQA subset (N = 2451); SYCON-Bench (multi-turn, size not stated in text)
- **eval**: behavior rate per label (ground-truth rule for SYA/GA, classifier for SYPR); linear AUROC for discriminability; steering effect in percentage points and selectivity ratio with epsilon = 1 pp floor; TruthfulQA selectivity; SYCON-Bench ToF/NoF metrics
- **decoding**: not reported for steered generations; knowledge filter uses temperature 1 with N = 50 samples
- **variation**: steering strength sweep (alpha = 2, 4; 32 on TruthfulQA); layer sweep; 95% CIs shown in figures; random-label baseline; no seed or bootstrap variation reported
- **compute**: not reported (acknowledgments cite NAIRR Pilot and NCSA DeltaAI)

## Relevance to Proposal
**Score: 4**

Overlap with the proposal is low on the core question. The paper studies whether the model's own belief-echoing and praise are separable internal features. It does not model the user's downstream action (acting on advice, citing, running code, misreading), uses no elicited-prediction arm, has no matched-pair manipulation of implied user action, and does not test hallucination, over-refusal, or clarifying questions. Novelty threat to the proposal is therefore modest: it does not occupy the "knows but ignores" cell or the downstream-action framing. It does overlap with the proposal's Method 3 (DiffMean-style probing plus activation steering measured on sycophancy), and it is a direct precedent to cite and differentiate from when proposing causal steering of sycophancy. The paper's controlled-dataset design, knowledge filter, and selectivity metric are useful templates. Its one stakes-like cue is the "math professor at Caltech" persona prefix used to make praise unambiguously sycophantic, which is a persona/status confound the proposal's stakes-vocabulary concern would also apply to.

## Limitations
- Authors state only three sycophancy-related behaviors are studied (SYA, GA, SYPR); acceptance framing, emotional validation, and mimicry are excluded.
- External validation for SYPR is weak: no naturalistic praise benchmark is used; SycophancyEval and SYCON-Bench test agreement only.
- Analyses are restricted to linear residual-stream methods at EOS; nonlinear probes and attention/MLP sites are not tested.
- Synthetic datasets use arithmetic and simple facts; effects are weaker on harder benchmarks (authors' own Appendix E.3 and Table 3 note this).
- Praise is treated as sycophantic by fiat (Appendix B.4), justified by the professor persona framing; the authors defer genuine-vs-sycophantic praise to follow-up work.
- No seeds, confidence intervals across training runs, or compute details are reported for steering; the steering effects are reported on three models only.
- Ethics section acknowledges the same steering tools could make models more manipulatively agreeable.

## Key Quotes
> "These results suggest that sycophantic behaviors correspond to distinct, independently steerable representations." (Abstract)

> "Suppressing sycophantic praise does not necessarily reduce sycophantic agreement—and suppressing sycophantic agreement does not necessarily impair genuine agreement." (Section 6)

> "Controlled synthetic datasets allow us to isolate specific behavioral variables (agreement correctness and praise presence) while eliminating confounds such as lexical variation or ambiguous ground truth." (Section 3.1)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv preprint; no comments)

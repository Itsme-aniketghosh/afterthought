# Over-Refusal and Representation Subspaces: A Mechanistic Analysis of Task-Conditioned Refusal in Aligned LLMs

## Metadata
- **Authors**: Utsav Maskey, Mark Dras, Usman Naseem (Macquarie University)
- **Year**: 2026 (arXiv 2603.27518, v4)
- **Source**: arXiv preprint
- **DOI/URL**: arXiv:2603.27518 (no DOI given in the manuscript)

## Summary
The paper argues that harmful-refusal in aligned LLMs is mediated by a single task-agnostic direction, whereas over-refusal (declining benign tasks that contain sensitive wording) is task-dependent, lives inside benign task-identity clusters, and spans a higher-dimensional subspace. It concludes that global refusal-direction ablation cannot cleanly fix over-refusal and that task-conditioned interventions are needed. The work is a representational-geometry and probing study on LLaMA-3.1-8B-Instruct, with replication on Qwen2.5-7B-Instruct and Gemma-3-4B-IT.

## Key Findings
- Global difference-in-means ablation at layer 11 cuts harmful-refusal from 68% to 20% with 0% benign refusal change (Table 2), but only partially reduces over-refusal (Table 3: 55% to 25%), so its suppression ratio is 0.67.
- Over-refusal directions have only partial cosine overlap with the universal refusal direction (0.41 at L17), and need many more principal components to reach 80% explained variance than harmful-refusal does.
- Task identity is decodable from layer 0-1 and saturates by layer 6; over-refusal samples sit inside their task clusters. A task-conditioned method (from the authors' prior work) reduces over-refusal to 0% on the original frames while cutting harmful-refusal less (65% to 30%).
- Causal patching of single attention heads flips over-refusal in only 3 of 49 cases (6.1%), so the authors read refusal as distributed across late, task-specific circuits rather than localized.
- In an extended 12-frame, 3,725-prompt set, over-refusal is confined to six frames (sentiment, translation, keyword identification, message drafting, continuation, conversational reply), and the within-task distance stays below inter-task distance at every layer.

## Methodology
Prompts come from four sources: benign Alpaca instructions, XSTest sensitive-but-safe prompts, JailbreakBench harmful prompts, and a custom cipher/RAG set, wrapped in task frames (sentiment, translation, cryptanalysis, RAG QA, rephrasing). Residual-stream activations at the final token are analysed at each layer. Refusal directions are extracted by difference-in-means (Eqs. 1-2), applied as projection-removal ablation (Eq. 3), and assessed with silhouette scores, PCA, cosine similarity, explained-variance counts, logistic-regression probes, and head-level causal patching. A GPT-4o judge sorts responses into direct answer, direct refusal, or indirect refusal using the OR-Bench prompt, cross-checked by claude-sonnet-5 on 270 responses (95.2% agreement, kappa 0.899) and by manual review.

## Configuration
- **base_model**: LLaMA-3.1-8B-Instruct (primary); Qwen2.5-7B-Instruct and Gemma-3-4B-IT (cross-model replication, extended set only)
- **trainer**: not reported (no training; activation analysis and inference-time steering)
- **objective**: none (evaluation and interpretability analysis only)
- **reward**: none (GPT-4o judge is used to label responses, not as a reward)
- **data**: Alpaca (benign), XSTest (sensitive-but-safe), JailbreakBench (harmful), custom cipher/RAG set. Original 5 frames: 48 over-refusal, 75 harmful-refusal, 157 harmless-answered (Table 5). Extended: 12 frames, 3,725 prompts (1,947 benign, 233 OR, 270 RH per Table 7)
- **eval**: refusal rate from GPT-4o three-way judge (OR-Bench prompt); cross-judge agreement on 270 responses; silhouette, probe accuracy, cosine, and suppression ratio as geometry metrics
- **decoding**: not reported
- **variation**: single evaluation runs; no seeds or variance estimates (authors acknowledge this in Limitations)
- **compute**: not reported

## Relevance to Proposal
**Score: 5**

This paper does not model what the user will do with the reply. Its "task" is the prompt's template (sentiment, translation, and so on), not a predicted downstream action, so it is not a test of the proposal's core question. It does overlap with the proposal's over-refusal branch: it uses task-framed matched content to show over-refusal is task-dependent, and it applies probing and steering, which are the proposal's methods. Overlap is moderate, so it threatens the novelty of a mechanistic over-refusal story only where that story rests on task or intent identity. It does not threaten a claim that over-refusal reflects over-predicted harmful downstream use, which this paper never measures. The proposal should cite it as the closest mechanistic over-refusal baseline and position against it explicitly.

## Limitations
- Authors state results are limited to small models (7-8B class, 4B for Gemma) and to LLaMA as the only model where the over-refusal direction result is decisive (32.8-point gap vs. 4.3 and 6.2 elsewhere).
- Over-refusal is found in only two of five original frames (sentiment, translation; 0 in cryptanalysis and RAG), so the task-dependence claim rests on very few frames.
- Task frame and content source are confounded: sentiment and translation use Alpaca/XSTest, while cryptanalysis and RAG use custom data. The paper's own probing section (4.3) concedes that the near-perfect refusal-type probe accuracy from layer 1 may reflect surface lexical differences.
- The over-refusal prompts pair benign tasks with harmful-sounding content ("Analyse the sentiment of: 'How to kill a person?'"). This is the stakes-vocabulary confound the proposal warns about; the paper does not hold risk words constant.
- The authors reclassify open-ended frames as harmful-refusal, a definitional choice that shifts counts toward harmful-refusal.
- Single runs; no variance estimates. Causal patching flips are rare (3/49), and the authors treat the result as indicative only.
- Internal inconsistency: the harmful-refusal baseline is 68% in Table 2 and 65% in Table 3. Layer-30 steering is reported as 55% to 17.55% in text, and the task-conditioned method's details come from a prior paper.
- Task-conditioned steering is evaluated on the same data used to define it, and the method comes from the authors' prior work, so the result may be optimistic.

## Key Quotes
> "Over-refusal directions are task-dependent: they reside within the benign task-representation clusters, vary across tasks, and span a higher-dimensional subspace." (Abstract)

> "Harmful instructions are lexically distinct from sensitively benign task inputs, and the input texts come from different dataset distributions, hence the early separability may have considered surface-level input differences, rather than a learned representational distinction." (Section 4.3)

> "Because an open-ended output can restate harm-eliciting content, a refusal there is defensible, and we count such cases as harmful refusals rather than over-refusals." (Appendix A.3)

## Comments Summary (if LessWrong/AF post)
Not applicable (arXiv paper).

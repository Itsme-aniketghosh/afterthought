# Language Models Represent Beliefs of Self and Others

## Metadata
- **Authors**: Wentao Zhu, Zhining Zhang, Yizhou Wang (Peking University)
- **Year**: 2024
- **Source**: ICML 2024 (Proceedings of the 41st International Conference on Machine Learning, PMLR 235); arXiv:2402.18496v3
- **DOI/URL**: arXiv:2402.18496; project page https://walter0807.github.io/RepBelief/

## Summary
The paper trains linear probes on attention-head activations of Mistral-7B-Instruct to decode whether a story character's belief (and the omniscient "oracle" belief) is true, and finds that some middle-layer heads encode both agents' belief status linearly. It then uses inference-time intervention along probe-derived directions to shift performance on BigToM theory-of-mind questions, with the most effective direction improving false-belief accuracy substantially.

## Key Findings
- Belief status of an "oracle" (true world state) is linearly decodable from many attention heads, mostly in middle layers, with the best heads above 80% validation accuracy (Sec. 3.2, Fig. 2). Protagonist belief is decodable from far fewer heads, which the authors interpret as a bias toward the oracle perspective.
- Some heads jointly encode the protagonist's and oracle's belief status (four-way multinomial probe), including whether the two agree (Sec. 3.2, Fig. 2C).
- Steering along a probe direction that favors the protagonist's belief while disfavoring the oracle's (+T_p F_o) raises Mistral-7B "Both" accuracy on BigToM Forward Belief from 0.31 to 0.58 and on Backward Belief from 0.16 to 0.41 (Table 1). Random-direction and single-agent-direction interventions have marginal effects, except the "-oracle" direction.
- Directions found on Forward Belief transfer partly to Forward Action and Backward Belief (Table 2), and gradient attribution suggests the heads attend to causal variables (desires, actions, causal event, percept) (Sec. 4.3, Fig. 8).
- Baseline models show a large True-Belief vs False-Belief gap on BigToM, which the authors link to the oracle-biased belief representation (Sec. 4.1).

## Methodology
- **Probing**: Activations from each attention head at the final token are taken from Mistral-7B-Instruct on BigToM "Forward Belief" stories (True/False Belief variants). Per-head logistic regression for oracle and protagonist belief (binary), and multinomial logistic regression for the joint four-way label. Extraction uses nnsight.
- **Visualization**: CCA reduces activations to 2D to show decision boundaries (Fig. 3).
- **Intervention**: Following inference-time intervention (Li et al., 2023b), top-K heads chosen by probe accuracy are shifted by alpha times the standard deviation along a target direction at each generation step (Eq. 5). K and alpha are set by grid search.
- **Evaluation**: 0-shot multiple-choice on BigToM (Forward Belief, Forward Action, Backward Belief), scored by accuracy on True Belief (TB), False Belief (FB), and both (Both).
- **Statistics**: Appendix A reports probe accuracies across 100 random seeds with 95% CIs and Bonferroni-corrected tests against a 75% baseline for the top-10 heads.

## Configuration
- **base_model**: Mistral-7B-Instruct (primary; probing and intervention); DeepSeek-LLM-7B-Chat (evaluation baseline and probing in Appendix C). Exact HF revision not reported in the read portion.
- **trainer**: not reported (no fine-tuning; nnsight used for activation extraction and intervention)
- **objective**: none (evaluation only; linear probes are trained on frozen activations)
- **reward**: not reported
- **data**: BigToM (Gandhi et al., 2023) for probe training and evaluation. A held-out subset is used for probe training; the exact split sizes were not in the portion I read.
- **eval**: BigToM accuracy on Forward Belief, Forward Action, Backward Belief, reported as TB, FB, and Both accuracy (multiple choice, two options). Invalid (unparseable) answers are counted separately (Fig. 5).
- **decoding**: temperature 0 (greedy), following Gandhi et al. (2023)
- **variation**: 100 random seeds for probe statistics (Appendix A); K and alpha chosen by grid search (Appendix G, not read); random-direction controls
- **compute**: not reported

## Relevance to Proposal
**Score: 5**

Overlap and novelty threat: the paper's method (per-head linear probes on frozen activations, then inference-time steering along the probe direction, with behavioral accuracy as the outcome) closely matches the proposal's Method 3 (probing + causal steering). It is the closest precedent for the "probe then steer then measure behavior" pipeline, so the proposal cannot claim that combination as new. The target is different, though: it decodes the belief of a story character and of an omniscient oracle, not what the reader will do with the reply, and it has no sycophancy, hallucination, or response-conditioning measures. Its ToM framing is exactly the "character beliefs, not the reader" category the proposal says to position against. Overall the paper threatens the methodological novelty but not the central question. The proposal should cite it as prior art for steering social-reasoning representations and make the reader-action target and the 2x2 diagnostic the explicit contribution.

## Limitations
- Authors state scope is limited to certain LLMs (two 7B models) and specific social-reasoning tasks, which may not capture the full ToM spectrum (Sec. 5).
- Stimuli are template-generated (BigToM); generalization to naturalistic dialogue is untested.
- Probing and steering are on attention-head outputs of one model (Mistral-7B) in the main results; the transfer to DeepSeek is shown only partially.
- Intervention hyperparameters (K, alpha) are chosen by grid search; the paper does not clearly state whether this search used data separate from the reported BigToM numbers, which is a possible selection concern.
- Steering helps False Belief accuracy but slightly lowers True Belief accuracy, partly through more invalid responses (Sec. 4.2.1).
- No causal link is shown to any behavior beyond answer-choice accuracy; no open-ended generation quality is measured.
- The paper does not model the reader or any downstream user action. The authors also caution against over-interpreting the results as evidence of consciousness or self-awareness (Sec. 5 and Impact Statement).
- Review coverage: this summary is based on the main body through Appendix A (about lines 1-474 of 1349). Appendices B-G (probing details, other scenarios, unrelated-task controls, ablations) were not read.

## Key Quotes
> "In this study, we discover that it is possible to linearly decode the belief status from the perspectives of various agents through neural activations of language models, indicating the existence of internal representations of self and others' beliefs." (Abstract)

> "Our research diverges from the prevailing focus by delving into the intrinsic mechanisms of LLM ToM reasoning, specifically through the examination of internal neural representations." (Sec. 2.2)

> "Specifically, steering towards this direction consistently enhances ToM accuracy in False Belief cases, while slightly decreases the True Belief accuracy (partially due to an increase of invalid responses)." (Sec. 4.2.1)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper; no comments section)

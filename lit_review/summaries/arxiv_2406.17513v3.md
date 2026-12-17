# Brittle Minds, Fixable Activations: Understanding Belief Representations in Language Models

## Metadata
- **Authors**: Matteo Bortoletto, Constantin Ruhdorfer, Lei Shi, Andreas Bulling (University of Stuttgart)
- **Year**: 2024 (arXiv 2406.17513, v3)
- **Source**: arXiv preprint
- **DOI/URL**: https://arxiv.org/abs/2406.17513

## Summary
The paper probes 12 Pythia and Llama-2 models (base and chat variants) for linear representations of the beliefs of a story protagonist (others) and of an omniscient oracle (self-like ground truth), using BigToM stories. It finds these representations grow with model size and fine-tuning, pass random-label and low-rank controls, but are brittle to semantically neutral prompt changes. It then shows that a contrastive activation addition (CAA) steering vector computed from the Forward Belief task improves answer accuracy on several BigToM tasks.

## Key Findings
- Probe accuracy for protagonist (other-agent) beliefs rises with model size and, for small models, with SFT/RLHF; fine-tuned 7B Llama-2 chat gains up to +29 points over its base model. Oracle beliefs are near 100% across models.
- Control tasks (random-label probes stay at chance; top-k PCA probes retain most accuracy) are used to argue the probes read structured information rather than spurious features. Selectivity is only testable for Llama models because Pythia accuracy is too low.
- Protagonist belief probes are brittle: random-token insertion and misleading second belief statements reduce accuracy, while an explicit "Initial Belief" statement increases it. Oracle probes stay robust.
- CAA steering vectors (one per layer, computed from activation differences) raise BigToM accuracy more consistently than ITI (e.g., up to +56 points for Llama-2-13B-chat on Backward Belief), and remain effective on a control variant of the stories.

## Methodology
Logistic-regression probes are trained on residual-stream activations at the final token of a story plus belief statement, with labels for protagonist belief (BigToM Forward Belief) and oracle belief. Controls are permuted-label probes and probes on top-k PCA components (k in {2, 10, 100, 1000}). Prompt robustness is tested with four variants (Random, Misleading, Time Specification, Initial Belief). For steering, CAA computes mean activation differences between true and false belief completions, adds them at every generated token position with coefficient alpha, and evaluates on BigToM Forward Belief, Forward Action, and Backward Belief by ranking candidate answers by p_LM(a|q). ITI is the comparison baseline.

## Configuration
- **base_model**: Pythia-70M, 410M, 1B, 6.9B, 12B (base); Pythia-6.9B-chat (SFT, open-instruct Tulu); Llama-2-7B, 13B, 70B and their -chat variants (12 models total)
- **trainer**: not reported (no model training; probes are logistic regression fit by the authors)
- **objective**: none (evaluation and probing only; CAA is inference-time activation addition, not training)
- **reward**: none
- **data**: BigToM (Gandhi et al., 2023), Forward Belief probing set with protagonist and oracle labels; Forward Action and Backward Belief for transfer; a random-event control variant. Dataset sizes: not reported in the sections read.
- **eval**: probe accuracy per layer; ToM task accuracy with answers ranked by p_LM(a|q); significance by t-test (p < 0.05) in Table 1
- **decoding**: not reported (scoring by likelihood ranking, no sampled generation; CAA steering coefficient alpha is in Appendix A.6, not read)
- **variation**: random-permuted label controls and top-k PCA reductions; prompt variations (Random, Misleading, Time Specification, Initial Belief); no seed variation reported
- **compute**: not reported; authors note CAA needs 80 vectors for Llama-2-70B versus 5,120 probes for ITI

## Relevance to Proposal
**Score: 3**

Overlap with the proposal is limited to method family and framing. It uses probing plus activation steering to study internal representations of other agents' mental states, which is adjacent to Method 3 (probing + causal steering), and it gives a template for control tasks and prompt-robustness tests. It does not address the proposal's core question: it probes third-person character beliefs in BigToM, not the reader's downstream action; probes are read at the prompt's final token rather than during response generation; and no sycophancy, hallucination, refusal, or clarifying-question behavior is measured. **Novelty threat is low to moderate**: a reviewer could cite this as prior work for "probing then steering mental-state representations," so the proposal should state that its contribution is the reader-action target, the 2x2 with elicited prediction, and the stakes-vocabulary-controlled matched pairs. It also supports the proposal's critique that ToM benchmarks target characters rather than the addressee.

## Limitations
- Only one dataset (BigToM) and two model families (Pythia, Llama-2); the authors acknowledge that replication across datasets is needed.
- Scope is belief only; desires, intentions, and emotions are not studied.
- Selectivity controls are inconclusive for Pythia because its probe accuracy is near chance-level.
- Llama-2 was released after BigToM, and it was trained on about seven times more tokens than Pythia, so the model-family comparison is confounded by training data scale.
- Steering improvements are measured on likelihood-ranked multiple-choice answers, not on free generation, so behavioral transfer to open-ended replies is untested.
- Probes read the prompt's final-token state, not activations during response generation.

## Key Quotes
> "Crucially, we show that these representations can be strengthened: targeted edits to model activations can correct wrong ToM inferences." (Abstract)

> "In summary, these experiments show that LMs possess robust belief representations when taking an omniscient perspective, whereas their representations of others' beliefs are brittle to prompt variations." (Section 4, Sensitivity to Prompting)

> "Demonstrating that these representations are structured rather than spurious validates the use of probing as a meaningful tool to study how LMs' represent beliefs of self and others, and encourages internal model analysis as part of evaluation pipelines." (Section 5)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper; no comments).

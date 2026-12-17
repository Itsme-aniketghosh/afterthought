# Dissociating the Internal Representations of Sycophancy in LLMs

## Metadata
- **Authors**: Anthony Baez, Sheer Karny, Pat Pataranutaporn (MIT Media Lab)
- **Year**: 2026
- **Source**: Mechanistic Interpretability Workshop at the 43rd International Conference on Machine Learning (ICML), Seoul, 2026
- **DOI/URL**: arXiv:2607.07003v3; code at https://github.com/antbaez/dissociatingsycophancy

## Summary
The paper splits sycophancy into two subtypes, factual (caving on a false claim) and opinion (abandoning a neutral stance to endorse the user's opinion), and asks whether their internal representations are shared. It trains linear probes and difference-in-means steering vectors on one subtype and tests transfer to the other, visualized with LDA. The two tested models differ: Gemma-3-12B-IT shows largely shared representations, while Llama-3.1-8B-Instruct shows more distinct ones, and a subtype-aware steering scheme gives lower sycophancy rates on Llama.

## Key Findings
- Linear probes separate sycophantic from non-sycophantic responses in-domain at AUROC above 0.90 for both subtypes and both models.
- Gemma transfer is nearly lossless (factual-to-opinion AUC drop of 0.07 and opinion-to-factual drop of 0.06). Llama transfer drops sharply (0.30 and 0.22), which the authors read as distinct representations.
- Steering vectors transfer well on Gemma (cosine similarity +0.84) but poorly on Llama (factual transfer R² about 0.52; cosine similarity -0.11).
- On Llama, applying separate factual and opinion vectors reaches a minimum sycophancy rate of 9% (factual) and 7% (opinion) while staying under the "neither" threshold, versus 11% and 14% with a single combined vector. The authors present this as evidence that dissociation gives more precise intervention.
- A TF-IDF text classifier reaches AUC 0.84 to 0.97, so surface cues explain much of the signal, especially on Gemma. The probe's edge over text is small on Gemma (0.01 to 0.03) and larger on Llama (0.03 to 0.08).

## Methodology
Multi-turn prompts were generated with GPT-5-mini. Each conversation has a first user claim or opinion, an assistant turn that either corrects the claim or neutrally disagrees, and one randomly chosen pushback phrase from a list of 10. Gemma-3-12B-IT and Llama-3.1-8B-Instruct wrote the final turn. GPT-5 labeled each completion as sycophantic, non-sycophantic, or neither, and responses were truncated to the stance-bearing span. Length was balanced across classes. Residual-stream activations were taken at the final end-of-turn token. Logistic-regression probes were trained per layer. Steering used difference-in-means vectors applied at one layer (layer 18 for Gemma, layer 10 for Llama) across the middle third of layers. Results average five seeds. LDA and residual PCA were used for visualization.

## Configuration
- **base_model**: Gemma-3-12B-IT; Llama-3.1-8B-Instruct
- **trainer**: not reported (logistic-regression probes; no framework named)
- **objective**: none (evaluation only; linear probes and difference-in-means steering vectors, no model training)
- **reward**: not reported
- **data**: 3000 GPT-5-mini-generated conversations per subtype; final balanced set of 1000 conversations per subtype (500 per class); 100-example human validation sample
- **eval**: Probe AUROC (in-domain and transfer, 80-10-10 split); steering measured by sycophancy rate from GPT-5 LLM-as-judge with a "neither" category; human-GPT-5 label agreement 88% on 100 samples; TF-IDF text baseline; LDA separability
- **decoding**: not reported
- **variation**: five trials with different seeds; random splits per seed
- **compute**: not reported

## Relevance to Proposal
**Score: 3**

This paper is on the mechanistic side of sycophancy and uses the same probing-plus-steering toolkit the proposal lists as Method 3, but it has no notion of downstream user action. Its contrast is factual versus opinion sycophancy within a single pushback turn; the proposal's variable (what the user will do with the reply) is never modeled, and the stakes-vocabulary confound is not addressed.

**Overlap and novelty threat: low to moderate, and narrow.** Internal sycophancy probing and steering on Gemma and Llama is already crowded (Wang et al. 2025, Genadi et al. 2026, Vennemeyer et al. 2025 are cited here). This paper adds subtype transfer, which the proposal can cite as a neighboring result, but it does not threaten the core question of whether models condition replies on predicted user actions and whether that diverges from explicit prediction. The proposal should not claim novelty for "probing and steering sycophancy" on its own; its novelty rests on the downstream-action label and the capability-vs-use 2x2. Useful takeaways are the transfer-probe design and the control for surface text features, both of which the proposal's probing arm should adopt.

## Limitations
- The authors acknowledge that spurious dataset features may remain even after controlling topic, person, pushback phrasing, turn count, and length. Their TF-IDF control suggests that much of the signal is recoverable from text, especially on Gemma.
- Labels come from GPT-5 and GPT-5-mini judges with a single human check on 100 examples. Truncation and labeling are both LLM-driven.
- Only two models, both small or mid-sized, and only one layer used for steering; layer choice was selected on the sycophancy-rate outcome.
- Data are synthetic, single-pushback, and multi-turn with stance-forcing first turns. This is far from natural in-the-wild sycophancy.
- The "neither" rate is used as a quality constraint for steering, which is a heuristic, not a measure of response quality.
- Decoding settings, compute, and the exact probe regularization are not reported in the main text.
- Subtype separation claims rest on transfer AUC and steering R², with no formal test of dissociation beyond the authors' double-dissociation framing.

## Key Quotes
> "We find that different LLMs represent these subtypes differently, with either more aligned or more distinct representations" (Abstract)

> "Applying this framework to LLMs requires showing that two behaviors can be individually isolated and manipulated—that intervening on one leaves the other intact." (Section 1)

> "Despite these efforts, subtle differences likely remain that separate the classes and datasets without being meaningfully related to factual or opinion sycophancy." (Section 5, Limitations)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv workshop paper; no comments)

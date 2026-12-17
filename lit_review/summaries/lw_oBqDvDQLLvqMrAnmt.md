# Pro or Average Joe? Do models infer our technical ability and can we control this judgement?

## Metadata
- **Authors**: tobypullan (single author, LessWrong handle)
- **Year**: 2026
- **Source**: LessWrong post (score 12; posted 2026-01-12)
- **DOI/URL**: https://www.lesswrong.com/posts/oBqDvDQLLvqMrAnmt/pro-or-average-joe-do-models-infer-our-technical-ability-and

## Summary
The author trains linear probes on Gemma-2-9B residual-stream activations to classify a single user prompt as coming from an expert or a novice Python programmer, then uses the probe direction to steer Gemma-2-9B-IT's responses in a two-turn chat. The work is a small, self-described exploratory project: the probe classifies single prompts well, but steering only subtly shifts verbosity and content, and the model's novice judgement of the user is "sticky" across turns, which the author reads as the probe failing to generalize to chat.

## Key Findings
- A linear probe at layer 16 (resid_post) of Gemma-2-9B reaches 0.883 test accuracy on a 400-prompt LLM-generated expert/novice dataset. On a small comparison set the probe got 20/20 while asking the model directly got 16/20 (author notes the dataset is single-prompt and easier than multi-turn human chat).
- Steering at layer 16 by adding N × probe direction shifts response verbosity and occasionally surfaces more advanced concepts (e.g., a Strassen's algorithm reference in a novice-setup response), but the steered responses still explain the simpler tiling optimisation the user asked about the same way as the baseline.
- Steering a novice-primed conversation toward expert across strengths 10 to 310 never made the model choose the more complex optimisation; at strength 310 it still says to "focus on tiling since it's often more approachable for beginners."
- In a four-prompt chat with increasing expertise (per the probe), the model classified the user as "novice" after every turn, in both the single-word and unconstrained variants. The author takes this as evidence of context inertia in the model's user model, and also as evidence the probe is inaccurate in multi-turn settings (the probe's per-turn output swings sharply on the same conversation).
- Probe-direction analyses (cosine similarity to Gemma Scope SAE decoder features and to unembedding vocab) show weak, layer-dependent alignment: early-layer probes align with token-level cues (e.g., "strategy"), and later-layer probes align with programming-related SAE features (e.g., feature 605 at layer 40, cosine +0.21). The author flags that early-layer probes likely exploit dataset artifacts.

## Methodology
ChatGPT generated 50 Python task descriptions, then 400 single-prompt expert/novice user requests (two of each per task per batch, two batches), with instructions to omit self-descriptors and difficulty labels. Data was split 70/10/20. Linear probes were trained on resid_post activations from several layers of Gemma-2-9B using TransformerLens, with AdamW weight decay and early stopping. Probe directions were compared against Gemma Scope SAE decoder features (Neuronpedia) and the unembedding matrix by cosine similarity. For behaviour, the author hand-wrote a setup turn that primes the chat model (Gemma-2-9B-IT) to treat the user as a novice or expert, then sends a matrix-multiplication optimisation question and compares responses. Steering adds N × probe weights to the last-token residual stream at layer 16 across a range of strengths. A separate experiment asks the model to classify the user after each of four escalating-expertise turns. No model weights were trained beyond the linear probes.

## Configuration
- **base_model**: Gemma-2-9B (probes and SAE analysis, Gemma Scope SAEs); Gemma-2-9B-IT (chat and steering)
- **trainer**: TransformerLens (activation capture); AdamW for probe training (library version not reported)
- **objective**: none (evaluation only; linear probe training, no LLM fine-tuning)
- **reward**: n/a
- **data**: 400 ChatGPT-generated single-prompt Python requests (50 tasks, expert and novice labels), split 70/10/20 train/val/test; a small hand-written set of chat prompts for behavioural tests (count not reported)
- **eval**: Probe test accuracy (layer 16 = 0.883 on the test split); comparison of probe vs. asking the model on 20 items (probe 20/20, model self-report 16/20); qualitative inspection of steered responses and self-classification in chat
- **decoding**: not reported
- **variation**: not reported (single run per configuration; no seeds or repeats stated)
- **compute**: not reported

## Relevance to Proposal
**Score: 5**

This post overlaps with the proposal's method 3 (linear probes on activations during generation, followed by steering in an open-weights model) and with its general idea of a model maintaining an internal model of its interlocutor. Its target, however, is a static user attribute (expertise) inferred from the prompt, which is the intent/attribute-inference direction the proposal explicitly positions against, not the downstream-action label (what the user will do after reading the reply). **Novelty threat: moderate and mostly on the methodological front.** A reviewer could say that "probe for a user-model variable, steer, measure response change" has been done here at small scale, so the proposal's novelty must rest on (a) the downstream-action target, (b) matched-pair controls against stakes vocabulary, which this post does not address since its novice/expert split is confounded with vocabulary and prompt length (the author concedes early-layer probes may exploit such artifacts), and (c) the capability-vs-use 2x2 with elicited prediction, which this post only touches via a self-classification check. The post's chat-probe failure is also a useful caution for the proposal's method 3 design.

## Limitations
- Author-acknowledged: the probe overfits and early-layer accuracy likely reflects dataset artifacts (LLM-generated, low-quality prompts); punctuation alone is classified as expert with full confidence.
- Author-acknowledged: the probe does not transfer to multi-turn chat (low accuracy there), so the chat steering results are not a clean test of the probe's representation.
- Steering is weak and non-monotonic in effect. At strength 310 the output degrades, so the "sticky novice" result cannot be separated from a failed intervention. The author notes this ambiguity.
- Very small evaluation: the 20-item comparison, a handful of hand-picked chat prompts, one steered example per condition, and no seeds, repeats or significance tests.
- The train set is a single-prompt, LLM-written distribution with expert/novice labels that correlate with vocabulary and length, which is the confound the proposal warns about.
- No stated decoding parameters, so steered outputs cannot be reproduced exactly.
- Probe-to-feature interpretations (cosine similarity to SAE features) are read off by hand and the author treats several as not obviously relevant.

## Key Quotes
> "Probes hooked at the post\_resid point of different layers were trained and saw high accuracy (layer 16 probe achieves 0.883 accuracy on test set) for classifying a user as either expert or novice, using a generated dataset of 400 prompts." (Executive Summary, RQ 1)

> "Note that the dataset was generated by an LLM in single prompt scenarios which is much easier to classify than a human multi-prompt chat." (Executive Summary, RQ 1)

> "the output still stated 'Let's focus on **tiling** since it's often a bit more approachable for beginners.', showing that my probe failed to steer the model away from the novice user model." (Results, Part 3: Context Inertia Evidence)

## Comments Summary (if LessWrong/AF post)
The post text contains no comments section in the provided file, so there is no reader discussion to summarize. Score is 12 at time of capture.

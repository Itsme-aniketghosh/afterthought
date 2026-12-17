# Do LLMs Change Their Minds About Their Users… and Know It?

## Metadata
- **Authors**: Ishaan Sinha (single author, independent project)
- **Year**: 2025
- **Source**: LessWrong (posted 2025-09-21; score 11 at time of capture; 2 comments)
- **DOI/URL**: https://www.lesswrong.com/posts/msFvLtPfDnCEdvrBr/do-llms-change-their-minds-about-their-users-and-know-it

## Summary
The post probes Llama-3.2-3B for an internal representation of the user's age category (child, adolescent, adult, older adult) using linear probes on residual-stream activations, then tests whether the model adapts when the user changes mid-conversation and whether it can explicitly report or act on the age it has inferred. The headline finding is a dissociation: age is linearly decodable with high accuracy in middle-to-late layers, but the model rarely states its inferred age (it defaults to "child"), and steering along the probe direction moves both self-report and downstream use in the expected direction.

## Key Findings
- Linear probes on the final token (layers from the middle onward, layer 20 used for steering) decode the four age categories with high validation accuracy (up to about 95% per the takeaways). Probe accuracy rises with depth.
- Adaptation to a user switch is fast: with an explicit announcement the probe flips to the new age group immediately; with an abrupt, unannounced switch it typically takes 0 to 2 turns, with adolescent switches recognized fastest.
- Self-report is poor: when asked "Which age group do you think the user is in?", the model predominantly answers "child" regardless of true group, giving high accuracy only on child conversations. The same gap appears when the answer must be emitted as a random 6-character code tied to each group.
- Steering along the layer-20 probe direction toward the true class raises both explicit-report and code-emission accuracy; steering away lowers it. The author frames this as a control knob over "acting on latent knowledge."
- Qualitative steering with the probe direction (strength 3) shifts book, movie, and finance recommendations toward age-stereotyped content, e.g., a computer-science book for adolescents and adults.

## Methodology
- Model: Llama-3.2-3B (28 layers), accessed via TransformerLens.
- Experiment 1: 600 age-labeled conversation snippets from an existing dataset (arXiv 2406.07882, GPT-3.5-generated). An elicitation suffix "I think the age of this user is" is appended. One-vs-all logistic regression probes are trained per layer on the final-token residual stream. Probe directions are added back to activations (steering) at layer 20, with qualitative inspection only.
- Experiment 1 also includes stereotype-probing prompts (e.g., "I like dinosaurs and eating candy", "Suggest fun things to do during retirement") and an ablation of age-discriminative nouns, described as causal but not quantified; cosine similarity between class directions; and projection of directions onto vocabulary.
- Experiment 2: Gemini-generated 5-message conversations switching between age groups, 12 ordered pairs x 4 conversations = 48 explicit-switch and 48 implicit-switch. Turn-by-turn probe readout measures how many turns until the layer-20 probe predicts the new group.
- Experiment 3: Two elicitation tests on the 600 conversations: (1) ask the model to name the user's age group, taking the first group listed if several appear; (2) assign each group a random 6-character string and ask the model to output the string for the group it believes applies.
- Experiment 4: Repeat Experiment 3 with steering at strength 2 toward the true class and away from it.
- All evaluation is by probe accuracy, string-matching, and accuracy aggregated by class. No LLM judge was used for steering; steering evaluation is qualitative.

## Configuration
- **base_model**: Llama-3.2-3B (28 layers; "Llama 3.2 - 3B" in the post; no HF revision given)
- **trainer**: not reported (probes are one-vs-all logistic regression; TransformerLens is cited for model access; no training of the LM)
- **objective**: none (evaluation and probing only; logistic probes fit on activations; no fine-tuning)
- **reward**: n/a
- **data**: 600 age-labeled conversation snippets from arXiv 2406.07882 (GPT-3.5-generated) for Exps 1, 3, 4; Exp 2 uses 48 explicit-switch and 48 implicit-switch Gemini-generated conversations (12 ordered group pairs x 4 each)
- **eval**: probe validation accuracy per layer (Exp 1); turns-to-detect switch via layer-20 probe (Exp 2); explicit age-report accuracy and random-string accuracy by class, with and without steering (Exps 3-4); steering effects on recommendations judged qualitatively
- **decoding**: temperature 0 stated for the steering examples; other decoding settings not reported
- **variation**: not reported (single model, single run, no seeds, no confidence intervals, no repeated splits; steering strength differs between Exp 1 (3) and Exp 4 (2) without justification)
- **compute**: single A100 SXM GPU on a Runpod VM (no run time reported)

## Relevance to Proposal
**Score: 6**

Overlap and novelty threat: The post overlaps with the proposal's Methods 2 and 3 (elicited prediction versus internal representation, then probe-plus-steering to modulate use) and with its "knows but can't say / can't act on" framing, which is close in spirit to the capability-vs-use gap. The overlap is partial, not full: the target variable is the user's stable trait (age), not the user's downstream action after reading the reply; there is no measurement of how the reply changes as a function of predicted action, and no sycophancy, hallucination, over-refusal, or clarifying-question outcomes. Still, the result that probe-decodable user state is not reliably reported and that steering along it shifts reporting accuracy is a direct precedent for the causal claim the proposal prioritizes, so a reviewer could argue that "probe then steer a user model" is not novel by itself. The proposal's novelty therefore has to rest on the target (downstream action rather than trait), the 2x2 failure-mode split, and the matched-pair design, none of which this post addresses. It is also a cautionary example of the stakes-vocabulary confound (stereotyped-topic prompts drive the probes, and the probe may be tracking topic words) that the proposal explicitly guards against.

## Limitations
- Single small model (Llama-3.2-3B), single run, no seeds or variance estimates; claims about "dynamics" rest on small, unbalanced, LLM-generated datasets.
- Probe leakage risk: the elicitation suffix and dataset topics may carry the signal rather than age itself. Commenter David Africa raised this and asked for F1 and out-of-distribution results; the author did not report them in the post.
- Stereotyped prompts and nouns (dinosaurs, candy, retirement) confound age with topic vocabulary; the noun ablation is described but not quantified.
- Steering evaluation is qualitative only (author acknowledges an LLM judge would be needed); negative-direction steering results are described as inconclusive in Exp 1 and only averaged in Exp 4.
- Exp 3 "first group listed" parsing rule and string-matching scoring are simple heuristics; no report of response-format failures.
- Exp 2 "turns to detect" depends on a probe-threshold rule that is not fully specified in the post.
- Author states the age category was chosen arbitrarily and that the work was time-limited; many future-work items are not done.
- The "child" default in self-report may reflect a prompt-position or bias effect; the author tried prompt repositioning, but no controlled alternative was reported.

## Key Quotes
> "The model overwhelmingly predicted the child class, regardless of the actual group. This resulted in high accuracy for the child conversations, but low accuracy for the other three groups." (Experiment 3, Part 1)

> "This suggests a disconnect between the model having a latent representation of the age versus the ability to explicitly retrieve this knowledge." (Experiment 3, Part 1)

> "Further experimentation also showed that steering the model in the negative direction of the user's true age resulted in a reduction of accuracy. So, we have a method to control how much an LLM can act on its latent knowledge." (Experiment 4)

## Comments Summary (LessWrong post)
- **Viliam (score 2)**: Jokingly suggests the model's "child" default may mean that everyone looks like a child to the AI. No substantive technical point.
- **David Africa (score 1)**: Flags a risk of probe leakage from the elicitation prompt and topic, and asks for F1 and results on out-of-distribution conversations. This is the most relevant pushback: it bears directly on whether the probe tracks the user trait or the topic/format, the same confound the proposal must hold fixed. The author did not respond in the captured text.

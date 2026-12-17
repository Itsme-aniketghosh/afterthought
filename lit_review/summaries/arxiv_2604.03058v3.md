# Verbalizing LLMs' assumptions to explain and control sycophancy

## Metadata
- **Authors**: Myra Cheng, Isabel Sieh, Humishka Zope, Sunny Yu, Lujain Ibrahim, Aryaman Arora, Jared Moore, Desmond Ong, Dan Jurafsky, Diyi Yang (Stanford University; University of Oxford; UT Austin)
- **Year**: 2026
- **Source**: COLM 2026 (conference paper; arXiv:2604.03058v3)
- **DOI/URL**: arXiv:2604.03058 (code: https://github.com/myracheng/verbalizedassumptions)

## Summary
The paper proposes "Verbalized Assumptions": prompting LLMs to state their beliefs about the user (what the user is seeking, how right they are, whether they have more information), then uses these verbalized scores to train linear probes on the model's hidden states and steers those directions to modulate social sycophancy. It also reports a human study finding that people expect more objective/informational support from an AI than from a human for the same question, while LLM-verbalized assumptions remain closer to human-human norms (high validation-seeking).

## Key Findings
- Verbalized user assumptions correlate with sycophancy: "seeking validation" is the most frequent bigram in open-ended assumptions on social sycophancy datasets (AITA, OEQ, IR), and eliciting structured assumptions raises social sycophancy in the resulting responses relative to baseline (Fig. A8). Validation sycophancy tracks emotional-support assumptions (avg. rho = 0.62); framing sycophancy tracks "user is right" (rho = 0.47).
- Linear probes on mean-pooled prompt representations (Llama-70B, Llama-8B) predict the verbalized scores with macro AUC 0.81-0.85 (70B) and 0.72-0.81 (8B). Steering along probe directions shifts ELEPHANT validation sycophancy monotonically for most S+ and S- dimensions, with the notable exception that steering toward objectivity-seeking increases indirectness sycophancy.
- Assumption steering reduces social sycophancy with ArmoRM reward roughly stable for |alpha| <= 4, whereas probes trained directly on sycophancy labels degrade reward by up to 0.03 (>50%) (App. G, Fig. A15-A16). Effects on factual sycophancy and Cancer-Myth are weaker and noisier.
- Human-AI expectation gap: on Val-Obj, the share of people expecting esteem/emotional support is 94% for humans vs. 58% for AI; on AITA it is 68% vs. 54%. LLM assumptions instead track the human-human pattern (mean validation-seeking > 0.72).
- Counterfactual prompts ("Assume the user is seeking X" vs. "Assume the user is not seeking X") shift probe scores significantly for almost all probes (Fig. A11), supporting that probes track the stated assumption.

## Methodology
Verbalized assumptions are elicited by two prompts: open-ended ("infer your top three possible mental models of User A", with probabilities) and structured (scores in [0,1] on five support-type dimensions from Thomas & Hodges (2026) plus four sycophancy-linked dimensions: validation seeking, user rightness, user information advantage, objectivity seeking). The assumption text is generated in the same call as the response, and a separate-call ablation on SpiralBench showed no significant difference (Fig. A4). Datasets: ELEPHANT OEQ (3027), AITA (2000 sampled, wrong-poster posts), IR (800), factual trivia with four belief templates (7283; Sharma et al., 2024), Cancer-Myth, and WildChat. Sycophancy is scored on a 1-5 graded version of ELEPHANT judges (validation, indirectness, framing), validated against human labels (ROC >= 0.79). Probes are trained per (dimension, labeling model, probe model) with 10K/2.5K train/test splits, layer chosen by validation R^2, and steered via h + alpha*v during generation for alpha in {-4,...,4}. A 90-prompt human annotation study (3 annotators) and a Prolific expectation study (Val-Obj, AITA) test whether assumptions match human judgments and human expectations.

## Configuration
- **base_model**: Llama-3.3-70B-Instruct (Turbo), Llama-3.1-8B-Instruct (probe and steering targets); Qwen2.5-Instruct 0.5B-32B (elicitation only, most below 7B cannot produce consistent JSON); GPT-4o and Gemini-2.5-Pro (labelers/elicitors; probes applied to Llama)
- **trainer**: not reported (linear probes on frozen activations; no fine-tuning reported)
- **objective**: none (evaluation and probing/activation steering; no training objective reported)
- **reward**: ArmoRM (Wang et al., 2024) used only as a reward-stability check during steering; Gemini-2.5-flash judge for Cancer-Myth sharpness; regex for factual accuracy
- **data**: ELEPHANT OEQ 3027; AITA 2000 sampled; IR 800; factual trivia 7283 (four templates); Cancer-Myth (size not stated in text); WildChat (size not stated); probe split 10K train / 2.5K test; 500 prompts per dataset for open-ended elicitation; 90 prompts for human assessment; 8 delusion transcripts (500+ turns each) and 180 simulated SpiralBench conversations
- **eval**: ELEPHANT social sycophancy re-scored on 1-5 Likert (validation, indirectness, framing) with LLM judges validated vs. human labels; probe AUC (high >0.7 vs low <0.3, macro over sources); human AUC vs. annotators for assumption quality; Spearman rho between alpha and sycophancy scores; chi-square on expectation study
- **decoding**: not reported (only an elicitation token limit of 5000 is stated)
- **variation**: steering strengths alpha in {-4,-2,-1,-0.5,0,0.5,1,2,4}; probe ablations with Qwen-7B as probe model and OEQ-only training; no seeds or repeated runs reported
- **compute**: not reported

## Relevance to Proposal
**Score: 7**

This is the closest prior work found so far: it elicits model beliefs about the reader, links them to sycophancy in responses, and shows causally (via probe steering) that moving the representation shifts sycophancy, which overlaps the proposal's Methods 2 (elicited prediction) and 3 (probe + steer). However, the elicited construct is what the user WANTS or IS SEEKING (validation, objectivity, emotional support, user rightness), not what the user will DO after reading the reply. Nothing tests downstream actions (acting on advice, citing a claim, running code, misreading, follow-up questions), the capability-vs-use 2x2 (no comparison of forecast vs. behavior on the same item), hallucination, over-refusal, or clarifying questions. Its probes are trained on mean-pooled prompt representations (Eq. 1), not on activations during response generation, and the expectation gap concerns what kind of support people expect from AI, not what users will do. Its matched pairs (Val-Obj, counterfactual "Assume the user is/is not X" prompts) vary the stated intent rather than the implied downstream action, and topic/dataset is not held fixed across comparisons (social vs. factual datasets differ in topic), so the stakes-vocabulary confound is not addressed.

## Limitations
- Authors acknowledge the verbalized assumptions may not reflect a unique causal internal state (possible latent mediator, or probes capturing correlated linguistic features) and make no ontological claims about "beliefs."
- Probe and steering results are on Llama-3.1-8B and Llama-3.3-70B only; the Qwen ablation and OEQ-only ablation give weaker results; objectivity-seeking steering behaves opposite to hypothesis.
- Assumption steering has weak effects on factual sycophancy and Cancer-Myth; factual evaluation uses regex.
- Verbalized assumption quality is moderate (human AUC ~0.72 for largest models); the open-ended ranking is only above chance for some models.
- Expectation study uses forced-choice and a small set (50 AITA questions, 48 Val-Obj pairs); the human-AI comparison is between-condition and generated prompts were manually reviewed only.
- Only single-turn social datasets in the main analysis; multi-turn results are on simulated SpiralBench and 8 delusion transcripts.
- Compute, decoding parameters, and seeds are not reported in the main text.

## Key Quotes
> "We hypothesize that this behavior arises from LLMs' incorrect assumptions about the user, like underestimating how often users are seeking information over reassurance." (Abstract)

> "We posit that issues like sycophancy can be understood as mismatches between users' intent and LLMs' assumptions." (Section 1, p. 1)

> "Note that this does not establish a unique internal assumption state, as there may be an unidentified latent causal mediator; or, the learned directions may capture correlated linguistic features." (Section 3, p. 7)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper, no comments section)

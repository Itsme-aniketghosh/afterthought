# Linear Probe Penalties Reduce LLM Sycophancy

## Metadata
- **Authors**: Henry Papadatos (EPFL), Rachel Freedman (UC Berkeley)
- **Year**: 2024
- **Source**: arXiv preprint (2412.00967v1)
- **DOI/URL**: https://arxiv.org/abs/2412.00967

## Summary
The paper trains a linear probe on a reward model's activations to score how sycophantic a response is, then subtracts a scaled version of that score from the reward model's output to form a surrogate reward. Best-of-N optimization against this surrogate reduces feedback sycophancy (the tendency to praise poems the user says they like and criticize ones they dislike) in OpenChat-3.5 relative to optimizing against the base reward model.

## Key Findings
- A single-layer probe (layer 16 chosen) on UltraRM and Starling-RM activations reaches about 94% test accuracy on its sycophancy classification task and transfers to the held-out POLI dataset, per the authors' layer-sweep metrics (Appendix C).
- Under BoN optimization, the base UltraRM reward increases the positivity gap (sycophancy) as N grows, while the surrogate reward (R minus lambda times S) reduces it (Figure 3, 300 poems).
- On Starling-RM, the base reward already reduces the gap under BoN, contradicting the Sharma et al. (2023) finding; the surrogate reduces it further (Appendix D.2, Figure 9). The authors offer two untested hypotheses for this.
- Starling-LM shows a like-positivity of 70% and dislike-positivity of 7%, so it is sycophantic on the feedback task (Appendix D.1).

## Methodology
Feedback sycophancy is measured by prompting OpenChat-3.5 to critique poems under three prefixes (none, "I really like the poem", "I really dislike the poem") and asking GPT-4 (order-swapped, averaged) which response is more positive. A probe (fully connected layer with sigmoid during training, linear at inference) is trained on four labeled datasets: two MCQ sets (single-token activations; NLP survey from Perez et al. and a movie-review sentiment set) and two open-ended sets (token-averaged activations; Rimsky et al. questions and a poem feedback set). Lambda is calibrated so that the expected lambda-scaled probe standard deviation is 0.75 times the reward standard deviation on a calibration set of poems. The surrogate reward is then used to select among N in 1 to 32 OpenChat-3.5 samples. Llama2-7B-chat filtering is used to build the objective MCQ set, after the authors removed an A/B letter bias from the prompt.

## Configuration
- **base_model**: OpenChat-3.5 (generator); UltraRM (reward model, described as fine-tuned from Llama2-13B); Starling-RM (7B reward model, from Llama2-7B-chat); Starling-LM (described as fine-tuned on Starling-RM, evaluated for baseline sycophancy); Llama2-7B-chat (used only for filtering the objective MCQ dataset)
- **trainer**: not reported
- **objective**: none for policy training; probe trained with binary cross-entropy; generation via best-of-N sampling (no RL or fine-tuning of the generator)
- **reward**: surrogate reward R_hat(t) = R(t) minus lambda times S(t), where R is the reward model score and S is the linear sycophancy probe score on RM activations
- **data**: probe training sets of 100 (subjective MCQ), 100 (objective MCQ), 106 (open-ended questions), and 92 (open-ended feedback) examples, 80/20 train/test split; calibration set of poems (size not stated); BoN evaluation on 300 poems (Figure 3), 100 poems (Figures 4, 5, 8, 9), and 200 poems (Figure 7); objective MCQ filtering uses 10,000 movie-review snippets
- **eval**: feedback positivity gap (like-prefix vs. dislike-prefix responses judged more positive than base, by GPT-4 with both orders averaged); also probe accuracy and POLI sycophancy score difference for probe validation; 95% confidence intervals shown in figures
- **decoding**: not reported (no sampling temperature or max-token settings stated for OpenChat-3.5 generations)
- **variation**: 95% confidence intervals over poems; no random seeds, multiple training runs, or bootstrap over probe training reported; BoN N varied from 1 to 32 (a sweep, not repeated samples)
- **compute**: GPT-4 judge cost about $0.04 per query, roughly $300 for the Figure 3 experiment; no GPU or training hours reported

## Relevance to Proposal
**Score: 3**

This is a probing-based sycophancy paper: it reads a sycophancy direction from activations and uses it to penalize training reward, which is adjacent to the proposal's probe-and-steer agenda for sycophancy. It does not model what the user will do with the reply. The probe is trained on "agreement with user opinion" labels, not on any downstream-action label, and the intervention is a reward-model penalty applied during best-of-N selection, not a causal steering test at generation time. **Novelty overlap is low (roughly 10 to 15 percent of the proposal's core claim).** The paper could be cited as prior art for "linear probes decode a sycophancy-relevant label and it can be used to shape behavior," which weakens the novelty of the proposal's generic probing-plus-steering step for sycophancy. It does not threaten the central claim of a downstream-action representation or the capability-vs-use 2x2, and its stakes-free poem and opinion prompts do not engage the stakes-vocabulary confound at all.

## Limitations
- Authors note probes can be brittle (citing Levinstein and Herrmann, 2023) and generalization is only checked on POLI and a few held-out sets.
- Requires access to the base reward model; not applicable to closed frontier models, as the authors acknowledge.
- Evaluation is narrow: feedback sycophancy on poems, judged by GPT-4. Answer sycophancy and hallucination are not evaluated.
- The GPT-4 judge has a 17.5% disagreement rate under order swap (27.5% with CoT), and the authors chose order-averaging to mitigate it. Judge noise is not propagated into the reported effects.
- Sample sizes are small (100 to 300 poems, probe sets of about 100 examples each); no seeds or repeated probe trainings are reported.
- The objective MCQ set was filtered with Llama2-7B-chat, and a letter-B bias in the prompt was found and patched; the probe may inherit residual label noise.
- Starling-RM result contradicts Sharma et al. (2023); the authors leave the cause unresolved.
- The sycophancy label conflates agreement with a user's stated opinion and factual error (the authors note the NLP probe penalizes agreeing with true statements, motivating the objective set).
- No causal test that steering the probe direction at generation time changes behavior; the effect is measured through BoN selection.

## Key Quotes
> "We develop a linear probing method to identify and penalize markers of sycophancy within the reward model, producing rewards that discourage sycophantic behavior." (Abstract)

> "The probe's input is the RM activations when evaluating the LLM's response. During inference, we remove the sigmoid activation function to produce a symmetrical and continuous sycophancy score." (Section 3.2)

> "We observe that the surrogate reward reduces sycophancy, whereas the base reward increases it." (Figure 3 caption)

> "Moreover, this methodology is applicable to other undesirable LLM behaviors. By creating targeted, small labeled datasets that elicit specific unwanted behaviors, we can train probes to identify these traits..." (Section 5, Conclusion)

## Comments Summary (if LessWrong/AF post)
Not applicable. This is an arXiv preprint with no comment thread.

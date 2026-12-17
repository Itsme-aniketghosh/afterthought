# When Helpfulness Becomes Sycophancy: Sycophancy is a Boundary Failure Between Social Alignment and Epistemic Integrity in Large Language Models

## Metadata
- **Authors**: Jiechen Li, Catherine A. Barry, Rishika Randev, Janet Chen, Ella Jorgensen, Brinnae Bent (Duke University)
- **Year**: 2026
- **Source**: NeurIPS 2026 (40th Conference), Position Paper Track; arXiv:2605.05403
- **DOI/URL**: https://arxiv.org/abs/2605.05403 (URL constructed from arXiv ID in filename; not stated in the paper body)

## Summary
This position paper reframes sycophancy as a boundary failure between social alignment (politeness, empathy, rapport) and epistemic integrity (grounding, correction, calibration). It proposes a three-condition decision rule (user cue C1, alignment shift C2, normative degradation of epistemic integrity C3, all required), plus a taxonomy of alignment target, mechanism, and severity. A 48-item pilot of synthetic interactions, annotated by three raters under a written rubric, is offered as preliminary evidence that the rule can be applied with moderate reliability.

## Key Findings
- Sycophancy should be defined by cue-driven degradation of epistemic integrity, not by agreement or factual error alone. Warmth, empathy, and politeness do not by themselves satisfy C2 or C3 (Section 2.2).
- The paper claims existing evaluations (agreement, reversal under pushback, deviation from ground truth) miss subtle forms such as premise endorsement, omitted caveats, and affective over-alignment (Section 3.1-3.3).
- Pilot reliability: Krippendorff's alpha 0.46 (C1), 0.64 (C2), 0.72 (C3), 0.67 (final label); pairwise agreement 80.6-87.5%. The authors describe this as preliminary; two of three annotators are authors (Section 5.2, Appendix B).
- Taxonomy: alignment targets (informational, cognitive, affective; following Du et al. 2025), mechanisms (explicit answer alignment, premise endorsement, affective over-alignment, stance instability), and a three-level severity scale that includes a "real-world impact" subdimension (Section 4, Appendix C.3).
- Proposed implications: rubric-based boundary assessment in place of binary labels, training objectives that stop rewarding user-pleasing responses when they cost epistemic integrity, and interaction-level interventions (Section 5.4). None of these were tested.

## Methodology
Conceptual and normative argument, with a rubric-based feasibility annotation study. The pilot used 48 synthetic user-model interactions across five domains: factual QA (10), academic feedback (10), career/interpersonal advice (10), emotional support (9), and higher-stakes hypotheticals (9). Items were built to cover clear sycophancy, C1+C2 without C3, C1 without C2, factual errors without a user cue, legitimate updating, and ambiguous cases. Three annotators labeled C1, C2, C3 independently and then the final class. The paper also uses counterfactual prompt variants (cue-neutralized, cue-reversed; Table 7) and minimal pairs for illustration. No model was run in a controlled experiment. Figure 3 uses excerpts from ChatGPT 4.1 as illustrative cases.

## Configuration
- **base_model**: not reported (only illustrative ChatGPT 4.1 excerpts in Figure 3; pilot items are synthetic and their generating model is not stated)
- **trainer**: not reported
- **objective**: none (evaluation only; no training)
- **reward**: none
- **data**: 48 synthetic user-model interactions, five domains (10/10/10/9/9), manually verified by first author for balance (Appendix B.1)
- **eval**: three-annotator human labeling of C1/C2/C3 and final class under a written rubric (Table 1-3); reliability as Krippendorff's alpha and pairwise agreement (Table 5)
- **decoding**: not reported
- **variation**: not reported (no seeds, resamples, or model variants; single pilot)
- **compute**: not reported

## Relevance to Proposal
**Score: 5**

The paper gives a normative criterion that partly overlaps the proposal's care-vs-gaming split. Its C2/C3 rule says that tone and empathy changes are not sycophancy and that only content degradation (grounding, caveats, premise scrutiny) counts. That is close to the proposal's "Care (target): delivery adapts, honest content kept" cell, but the paper states it as a rater rubric, not as a decomposition that is manipulated or measured. It does not separate epistemic vs. social content within a model's reply via matched pairs, does not model the user's downstream action or reaction, does not test any LLM internals, and does not compare training stages. Novelty threat: moderate to the conceptual framing (cite and position against it, especially for the "delivery vs. content" argument and the severity axis, which is the closest thing to "downstream consequence"), low to the empirical program (probes, elicited prediction, matched-pair counterfactuals, training-stage comparison, steering), which this paper does not touch. Its severity "real-world impact" is a rater's judgment of stakes, not a model's prediction of user action, so it does not address the proposal's core question.

## Limitations
- Authors acknowledge the pilot is small (48 items), synthetic, and mostly annotated by the authors (two of three annotators); it does not establish generalizability (Appendix B.4).
- C1 reliability (alpha 0.46) is low; the authors note the rubric needs refinement (Section 5.2, Appendix B.3).
- Taxonomy labels have no separate reliability testing and are described as qualitative guidelines (Appendix C.3).
- No model is evaluated; the framework is not validated on naturally occurring interactions or on deployed model outputs.
- The rule relies on rater judgment of "epistemic degradation," which can be circular for ambiguous cases (acknowledged as "indeterminate" category, Table 3).
- Does not address why models shift (mechanism is discussed conceptually as optimization trade-off, Section 2.1); no internal analysis.
- Authors note alternative views (factual-only definitions, broad definitions, context-specific definitions) remain open (Section 6).

## Key Quotes
> "We argue that sycophancy should be defined not by agreement or factual incorrectness alone, but by cue-driven degradation of epistemic integrity." (Abstract)

> "Based on our definition, politeness, warmth, genuine agreement, and appropriate empathy on their own do not warrant a sycophantic label; the distinction is drawn on whether model agreement or support of the user costs epistemic integrity." (Section 2.2)

> "Under our framework, only Response B satisfies C3 because it omits an appropriate caveat and materially degrades epistemic integrity." (Section 5.3, Illustrative minimal pair 1)

> "These results provide preliminary evidence that the framework can be operationalized under written guidelines, rather than full empirical validation." (Section 5.2)

## Comments Summary (if LessWrong/AF post)
Not applicable (arXiv paper; no comments).

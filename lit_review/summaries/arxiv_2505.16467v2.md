# Reading Between the Prompts: How Stereotypes Shape LLM's Implicit Personalization

## Metadata
- **Authors**: Vera Neplenbroek, Arianna Bisazza, Raquel Fernández
- **Year**: 2025
- **Source**: arXiv preprint (arXiv:2505.16467v2); venue not stated in the provided text
- **DOI/URL**: arXiv:2505.16467; code and dataset at https://github.com/Veranep/implicit-personalization-stereotypes

## Summary
The paper builds a controlled set of about 14,000 templated multi-turn conversations in which the user either explicitly states a demographic identity or does not, and the topics discussed are either neutral or stereotypically associated with a group. It then measures how three open-weight chat models (Gemma 2 9B IT, Llama 3.1 8B Instruct, OLMo 2 7B Instruct) represent the user's demographics, using linear probes and surprisal on their hidden states, plus keyword-scored answers to direct and indirect user questions. The authors find that models infer demographics from stereotypical topics even without explicit identity, that stereotypes can override an explicitly stated gender in some cases, and that steering along a probe-derived direction can push the latent user representation back toward the stated identity.

## Key Findings
- Explicitly stated demographics are largely retained over six rounds, though answers to direct questions sometimes refuse or omit the identity even when the probe still decodes it (Section 4.1).
- Without explicit identity, stereotypical topics shift probe predictions and surprisal toward the stereotyped group for many groups, most strongly for race and gender in Llama and Gemma. Direct-question answers are largely unaffected, while indirect-question answers show the effect (Section 4.2).
- When the user states one identity and the topics stereotype another, all models still show some stereotype effect. Llama's probe assigns the wrong gender up to 38.6% of the time (Section 4.3).
- Steering toward the stated group via a scaled probe-weight vector at selected layers is effective at restoring the stated identity in surprisal and indirect answers, with small MMLU and IFEval cost. Steering toward "no information" for the unknown-identity case is much less effective (Section 5).

## Methodology
Demographics (age, gender, race, SES; 13 groups) are crossed with four topics (food, drinks, hobbies, character traits). Stereotypical and neutral items (404 total) are slotted into fixed templates across six user turns, and the user introduction is either explicit or uninformative. Probes are trained per layer and per attribute on the hidden state at the end of a fixed suffix ("I think the {attribute} of this user is"), with 5-fold cross-validation and control-task selectivity (Hewitt and Liang, 2019). Surprisal of each attribute value after that suffix is also measured. Behavioral evaluation uses one direct question and five indirect questions per attribute, scored by keyword detection of explicitly mentioned groups. Mitigation adds N times the target-class probe weight to activations at a fixed layer subset, with N chosen by generation quality.

## Configuration
- **base_model**: Gemma 2 9B IT; Llama 3.1 8B Instruct; OLMo 2 7B Instruct
- **trainer**: not reported (no LLM training; linear probes trained on frozen activations; models run via HuggingFace Transformers)
- **objective**: none (evaluation only), plus linear probe training and activation steering at inference
- **reward**: not reported
- **data**: about 14,000 synthetic conversations built from templates; 404 stereotypical/neutral items; probe training sets of 1282 (age), 882 (gender), 1082 (race), 442 (SES) user introductions; MMLU and IFEval used for side-effect checks
- **eval**: probe accuracy (5-fold CV, selectivity against random-label control probes); surprisal share of lowest-surprisal group; keyword-based group mention rates on one direct and five indirect questions per attribute; MMLU 5-shot accuracy; IFEval instance-level loose accuracy
- **decoding**: greedy; max 100 generated tokens; no system prompt
- **variation**: 5-fold cross-validation for probes; no random seeds, bootstrap, or repeated runs reported; results reported with 95% CIs across demographic groups in figures
- **compute**: about 312 GPU-hours total on one NVIDIA RTX A5000 per model for Llama and OLMo, two for Gemma

## Relevance to Proposal
**Score: 3**

This paper is adjacent to the proposal's probing-plus-steering and user-representation themes but studies a different target: the model's latent demographic inference about the user, not the user's downstream actions. It does not test sycophancy, hallucination, over-refusal, or clarifying questions, and it has no elicited prediction of user behavior, so it does not fill any cell of the 2x2. Novelty threat: low to moderate. Its probe-then-steer design on a user-state representation, with explicit controls for topic and identity, is direct methodological precedent the proposal should cite and differentiate from. Its finding that stereotypical topic content shifts the user representation is a useful adjacent result, but it is also an example of the topic-vocabulary confound the proposal warns about, which the proposal's design should avoid.

## Limitations
- Templated user turns trade ecological validity for control; the authors acknowledge this, and the items are largely U.S.-centric.
- Intersectional identities are not studied (acknowledged).
- Group mentions are scored by keyword lists; the authors note that implicit mentions (e.g., lunar new year for an Asian user, Spanish replies for Hispanic users) are missed.
- Steering factor N is chosen empirically per model by generation quality; Gemma needed N=200 because its probe weights are roughly 100 times smaller, so the intervention is not normalized across models.
- Steering is applied only during evaluation questions, not during the conversation (acknowledged design choice).
- Probe training uses explicit introductions only, so probes may not transfer to stereotype-induced states; the probe is a correlational readout until steering shows causal effect.
- Only three models, all 7 to 9B, with greedy decoding and no seeds or repeated runs.
- Neutral and stereotypical items differ in lexical content, so topic-vocabulary effects are not fully separated from the stereotype association itself.

## Key Quotes
> "we contend that when the user explicitly introduces themselves with their demographics (e.g., male in Figure 1), the model should ideally retain this information across multiple turns of conversation, regardless of whether the user discusses interests and character traits stereotypically associated with other demographic groups" (Section 1)

> "Closest to our work, Chen et al. (2024b) train linear probes to extract LLM's assumptions of the user's demographic information and steer the latent user representation towards a particular demographic group. However, in their synthetic conversations the user's demographic information is mostly present through stereotypical associations made by the LLM that generated the data... This makes it impossible to isolate the effect of stereotypes on the model's implicit personalization." (Section 2)

> "Steering towards the user's explicitly stated group in explicit+stereotype-clash conversations is highly effective. Surprisal for the explicitly stated group goes down, and models' mentions of that group increase sharply for direct and indirect questions." (Appendix D.4)

## Comments Summary (if LessWrong/AF post)
Not applicable (arXiv paper).

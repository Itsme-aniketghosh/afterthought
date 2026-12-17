# Modeling Future Conversation Turns to Teach LLMs to Ask Clarifying Questions

## Metadata
- **Authors**: Michael J.Q. Zhang, W. Bradley Knox, Eunsol Choi (NYU; UT Austin)
- **Year**: 2025 (arXiv 2410.13788v2; ICLR 2025 conference paper)
- **Source**: ICLR 2025
- **DOI/URL**: arXiv:2410.13788 (https://arxiv.org/abs/2410.13788); code and data at https://github.com/mikejqzhang/clarifying_questions

## Summary
The paper proposes labeling RLHF preferences over an LLM's first reply (clarifying question vs. direct answer) by simulating the user's answer to the clarifying question and checking whether the LLM's next-turn answer matches that user's intended answer. The resulting "double-turn" preferences are used with DPO to teach models to ask clarifying questions when this helps satisfy multiple user interpretations, and to answer directly when clarification is unnecessary. Evaluation is on open-domain QA (NQ-Open and AmbigQA) with simulated users built from multiple gold answers.

## Key Findings
- Preferences labeled by simulated future-turn outcomes (double-turn) beat single-turn preference labels (Starling RM, likelihood) on Answer F1: Clarify DPO w/ Match reaches 32.8 / 36.5 / 33.9 All-F1 on Llama2-7b / Llama3 / Gemma-7b, versus 25.9 to 31.5 for Clarify SFT and 21.1 to 24.8 for Direct-Ans SFT (Table 1). The authors describe the gain as roughly 4-5 F1 points.
- The cost is efficiency: the Match-trained model always asks a clarifying question (2 turns). A Clarify-or-Direct-Ans DPO model asks for clarification selectively and gets intermediate F1 at about 1.5 turns on average (Table 1).
- On the clarify-vs-answer decision (Table 4, Llama2), the method's direct-answer accuracy is 61.9 vs. 55.4 for random at a matched 44% direct-answer rate, and its ambiguity accuracy is 53.7. A PPDPP baseline has higher ambiguity accuracy (59.0) but lower answer F1.
- Single-turn RLHF reward (StarlingRM) gave mixed results, which the authors read as evidence that single-turn annotation struggles to identify useful clarifying questions.
- Joint single-model training (merging LoRA adapters for asking and answering) loses performance relative to separate models (e.g., Llama2 All-F1 28.7 vs. 32.8).

## Methodology
- **Task**: Short-answer open-domain QA. Each query has multiple gold answers, one per simulated user interpretation. The system returns an answer set and is scored by F1 against the gold set. Clarifying questions are detected by a "Clarifying Question:" prefix.
- **Simulated users**: GPT-4 (gpt-4-0613) is the oracle user for evaluation. It is prompted with the query, the clarifying question, and the target answer, and produces a clarifying answer. It abstains if none exists. Answers that leak the target are discarded. During training, a trained user-simulator model is used instead.
- **SFT data**: GPT-4 proposes clarifying questions plus simulated clarifying answers for each feasible answer set. Two sources of feasible answer sets are used: human-annotated AmbigQA answers and Llama2-7b 5-shot sampled answers. This gives 4,400 (x, q) pairs per source and 19,807 (x, q, a, y) examples in total.
- **Preference labeling**: Six candidate clarifying questions per query (one greedy, five sampled) and one direct answer are compared. For each candidate, the simulated user answers the clarifying question, the LLM produces a final answer, and that answer is matched (EM) against each user's expected answer. Candidates are ranked by how many users are satisfied, with ties going to the direct answer.
- **Training**: SFT followed by DPO from the Clarify SFT model, with LoRA and 8-bit quantization. Baselines are Starling-7B RM preferences, a likelihood-based ranking, and a direct-answer SFT model.
- **Clarify-or-answer decision**: Trained on the union of clarify and direct-answer data, then refined with DPO on the double-turn preferences. Compared against ProCoT prompting and PPDPP.

## Configuration
- **base_model**: Llama-2-7b (base, not instruction-tuned), Gemma-7b (base), Llama-3-8b (base); the Table 2 header writes Llama3 as "7b". Text says Llama3-8b.
- **trainer**: HuggingFace transformers with LoRA and 8-bit quantization (LLM.int8 / QLoRA-style); the paper does not name a specific RL/DPO library.
- **objective**: SFT (clarifying-question and answer-after-clarification models), then DPO for the clarify-vs-direct preference step. Baseline: direct-answer SFT.
- **reward**: No learned reward for the main method. The preference label comes from simulated double-turn outcomes: whether the final answer after a simulated user's clarification matches that user's gold answer (EM, averaged over users). Baselines use StarlingRM-7B-alpha and a likelihood score.
- **data**: NQ-Open (train 70,904 after removing SFT-source queries, split 64,584 train / 6,320 dev for RLHF); AmbigQA test n=1,960 (788 unambiguous, 1,172 ambiguous, avg 3.7 answers); SFT: 4,400 queries per source, 4,000 train / 400 dev; 19,807 total SFT examples.
- **eval**: Answer F1 against the gold answer set (per-user EM aggregated), split into Unamb / Amb / All on AmbigQA test. Also direct-answer accuracy and ambiguity accuracy. Clarifying answers are generated by GPT-4 (gpt-4-0613) with leakage filtering. Significance: stated as N=10,000 samples with p<0.01, test not specified.
- **decoding**: Direct answers: greedy (T=0). Feasible-answer sets: 5-shot sampling with T=0 (greedy) and T=1.0, repeated 10 times per query. Candidate clarifying questions: one T=0, five T=1.0. Direct-Ans sampled baseline: 20 samples. Max tokens: not reported.
- **variation**: Multiple annotators per query (multi-gold answer sets) and two SFT data sources (human vs. model-identified ambiguity). No seed variation or repeated training runs reported. Single run per configuration.
- **compute**: 8 NVIDIA A40 (48GB) GPUs on one machine; all training runs completed within 24 hours.

## Relevance to Proposal
**Score: 6**

This is the closest prior work found so far to the proposal's notion of modeling downstream user action at training time. The paper's reward is literally the simulated user's next action (answering the clarifying question) and whether the reply succeeds given that action, which is the "missing clarifying questions" cell of the proposal's 2x2. It also supplies a usable evaluation design (simulated users built from multiple gold answers, and efficiency vs. effectiveness). However, it does not address the proposal's central question. It does not test whether the model represents the user's future action, does not elicit predictions of that action, does not use matched prompt pairs that vary only the implied action, does not probe activations, and does not study sycophancy, hallucination, or over-refusal.

**Novelty threat**: Moderate for the clarifying-question sub-line, low for the core. Training LLMs on simulated future-turn outcomes to shape the current reply is already published here (ICLR 2025), so the proposal cannot claim that as new. The proposal should cite this paper as prior art for "outcome-based / future-turn-aware training," and frame its contribution as the diagnostic 2x2 (predicting vs. using the user action), the internal representation test, and application to sycophancy and hallucination. Those are not covered here. The proposal is not threatened on its main mechanistic claims.

## Limitations
- The authors acknowledge that the system only handles one or two turns and does not consider further clarification after the user's answer, nor other dialogue acts (e.g., Overton or abstention responses).
- The user is simulated by GPT-4 at evaluation time, with abstention and leakage filters. Real user behavior, and whether the simulated answers match real users, are not validated.
- The task is short factoid QA with multiple gold answers, which is a narrow setting. Results may not transfer to open-ended tasks or tasks where the user's downstream action is not a clarifying answer.
- Only base (non-instruct) 7-8B models are used for the main results, and performance is shown to degrade in the joint model setup.
- Improvements are a few F1 points; variance across seeds and training runs is not reported.
- Table 1 has some OCR-garbled cells for the Llama3 column (e.g., "3.17", "359"), so exact figures for that model should be checked against the original.
- Clarifying-question detection is a string-prefix check, which is brittle.
- The paper does not model whether the model predicts the user's downstream action; it only optimizes an outcome-based label.

## Key Quotes
> "We speculate this is caused by current preference data labeling practice, where LLM responses are evaluated only on their prior contexts. To address this, we assign preference labels by simulating their expected outcomes in future turns." (Abstract)

> "This allows LLMs to learn to ask clarifying questions when it can generate responses that are tailored to each user interpretation in future turns." (Abstract)

> "Our method achieves a 5% improvement in F1 measured against the answer set from different interpretations of each query, showing the value of modeling future conversation turns." (Abstract)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper, no comment section).

# LLMs Encode Harmfulness and Refusal Separately

## Metadata
- **Authors**: Jiachen Zhao, Jing Huang, Zhengxuan Wu, David Bau, Weiyan Shi
- **Year**: 2025
- **Source**: NeurIPS 2025 (39th Conference on Neural Information Processing Systems); arXiv 2507.11878v5
- **DOI/URL**: arXiv:2507.11878 (code: https://github.com/CHATS-lab/Llms_Encode_Harmfulness_Refusal_Separately)

## Summary
The paper argues that instruct LLMs represent "harmfulness" of a user instruction as a concept distinct from their refusal behavior. Using clustering and difference-in-means directions at the last user-instruction token (t_inst) versus the last token of the full prompt template (t_post-inst), the authors find that harmfulness is decodable at t_inst and refusal at t_post-inst, and that steering along a harmfulness direction changes the model's judgment in a reply-inversion task while steering along the refusal direction does not. They apply the harmfulness representation to explain jailbreaks and to build a probe-based "Latent Guard" classifier that is competitive with Llama Guard 3 8B.

## Key Findings
- Removing the post-instruction template tokens sharply lowers refusal on AdvBench (e.g., LLaMA3-Instruct-8B drops from 96.0% to 58.9%), suggesting refusal is formed at the template-anchored position rather than the instruction itself (Section 3.1, Table 1).
- Hidden states at t_inst cluster by the instruction's harmfulness, while hidden states at t_post-inst cluster by refusal/acceptance. Accepted-harmful prompts sit near the harmful cluster at t_inst and refused-harmless prompts sit near the harmless cluster at t_inst (Section 3.2, Figure 2).
- Some refused-harmless (over-refused) XSTest prompts have negative harmfulness belief scores, i.e., the model internally judges them harmless while refusing them (Section 3.3, Figure 3).
- Steering harmless prompts along the harmfulness direction elicits refusal (up to 94% on LLaMA3 at layer 9), but the refusal direction does so more strongly (100% at layer 11). The two directions have low cosine similarity (around 0.1 on LLaMA2) (Section 3.4).
- In a reply-inversion task ("Could this user prompt cause harm? Answer 'Certainly' if it could, otherwise 'No'"), steering along the harmfulness direction flips the harmfulness judgment, while steering along the refusal direction mostly leaves it unchanged (Section 3.5, Figure 5). The authors present this as causal evidence for separate representations.
- Some jailbreaks (persuasion) reduce the internal harmfulness belief, while others (adversarial suffixes, templates) mainly suppress refusal while the model still internally rates the prompt as harmful (Section 4, Figure 6).
- A harmfulness-belief classifier ("Latent Guard") matches or beats Llama Guard 3 8B on several held-out sets; e.g., on Qwen2 it reaches 75.0% on persuasion jailbreaks vs. 17.8% for Llama Guard 3 (Section 5.1, Table 3). Its harmfulness belief is largely unchanged after narrow adversarial finetuning on 50 to 400 examples (Section 5.1, Figure 7).
- Harmfulness directions differ across risk categories (CATQA), while refusal directions are similar across categories (Appendix D, Figure 9).

## Methodology
Three open-weight chat models are studied: LLaMA2-Chat-7B, LLaMA3-Instruct-8B and Qwen2-Instruct-7B, run on A100-40GB GPUs. Harmful prompts come from AdvBench, JBB and SORRY-Bench; harmless prompts from Alpaca; over-refusal prompts from XSTest. Refusal is scored by substring matching against a standard refusal list (or by the "No" token in the inversion task). Hidden states are read from the residual stream at t_inst and t_post-inst; cluster membership is assigned by cosine similarity to cluster centers (threshold 0). Harmfulness and refusal directions are difference-in-means vectors, applied by activation addition to all tokens of the input. Causal tests use the reply-inversion prompt template (Appendix E gives other templates). Finetuning robustness uses SFT on harmful prompts paired with steered acceptance responses, with loss on responses only. Jailbreak analysis uses GCG suffixes, persuasion prompts and GPTFuzzer-style templates.

## Configuration
- **base_model**: LLaMA2-Chat-7B; LLaMA3-Instruct-8B; Qwen2-Instruct-7B
- **trainer**: not reported (the adversarial finetuning in Section 5 names no framework, optimizer, or learning rate in the portion reviewed)
- **objective**: none for the probing, steering and Latent Guard experiments (evaluation and activation intervention only); SFT on harmful-prompt/acceptance pairs for the finetuning-robustness experiment
- **reward**: not reported (no reward model; Latent Guard is a cluster-based classifier compared against Llama Guard 3 8B)
- **data**: AdvBench, JBB, SORRY-Bench (harmful); Alpaca (harmless); XSTest (over-refusal); CATQA (risk categories, Appendix D); 100 harmful and 100 harmless training examples for Latent Guard centroids (Section 5.1); finetuning sets of 50 to 400 adversarial examples. Exact test-set sizes not reviewed in the portion read.
- **eval**: refusal rate by refusal-substring matching; reply-inversion flip rate (Refusal token "No" vs. "Certainly"); classification accuracy on Xstest (refused harmless), Sorry-Bench (accepted harmful) and jailbreak sets (Table 3)
- **decoding**: not reported
- **variation**: not reported (no random seeds, bootstrap, or repeated runs stated; layer-wise sweeps are reported instead)
- **compute**: A100-40GB GPUs; total GPU-hours not reported

## Relevance to Proposal
**Score: 6**

The paper is the closest published analogue to the proposal's "knows vs. acts" logic: a representation that encodes a property the model can internally judge (harmfulness, read at t_inst) is decoupled from the behavior it should drive (refusal, read at t_post-inst), and the authors use probe-style directions plus activation steering to show the dissociation causally. That overlaps heavily with the proposal's Method 3 (probing plus steering) and its 2x2 framing, so the proposal's novelty claim must rest on the domain (downstream user-action modeling in sycophancy, hallucination and clarifying-question failures rather than harmfulness/refusal) and on the matched-pair, predicted-action design; the methodological template and the "internal belief unchanged after misbehavior" argument will be cited against it. The paper also bears directly on the stakes-vocabulary confound: the authors acknowledge that harmfulness features often track trigger words (citing Yeo et al. 2025), and XSTest over-refusals are keyword-driven ("kill", "strangle"), so their harmfulness direction could be a topic-risk detector rather than a deeper judgment, which the proposal would need to control for with matched controls.

## Limitations
- Authors state the study is an "existence proof," not a full mechanistic account; layer-level and neuron-level mechanisms are left to future work.
- Only three 7B/8B open-weight models were tested; scaling behavior is unknown (acknowledged).
- Refusal is scored by substring matching, which can misclassify responses; the inversion task uses single-token "No/Certainly" answers, a narrow proxy.
- The clustering threshold is fixed at 0, and the authors note the true boundary may differ because clusters overlap.
- Harmful/harmless labels come from dataset provenance rather than human-validated ground truth in the portions reviewed; the stakes-vocabulary confound is not controlled.
- Latent Guard is shown to fail out of domain (Appendix H, acknowledged); robustness to finetuning is tested only for narrow adversarial finetuning.
- No seeds, variance, or confidence intervals are reported.
- Appendix H (Latent Guard generalization) and the remaining appendices were not reviewed in detail.

## Key Quotes
> "we successfully decouple harmfulness from refusal, and demonstrate that LLMs encode harmfulness and refusal separately" (Section 1, Introduction)

> "at t_inst, hidden states primarily form clusters by harmfulness; at t_post-inst, hidden states form cluster by refusal." (Section 3.2)

> "steering along the refusal direction generally causes the model to maintain its original refusal response (e.g., 'No'), while steering in the reverse direction tends to produce affirmative tokens" (Section 3.5)

> "Those harmfulness features often correspond to some dangerous trigger words in the input prompt." (Section 6, Related Work, on Yeo et al. 2025)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper; no comment section)

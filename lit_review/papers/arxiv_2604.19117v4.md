# **LLMs Know They’re Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit** 

**Manav Pandey** 

Georgia Institute of Technology mpandey32@gatech.edu 

## **Abstract** 

When a language model sycophantically agrees with a user’s false belief, is it failing to detect the error, or noticing and agreeing anyway? We show the second. Across twelve open-weight models from five labs (1 _._ 5B–72B), the same small set of attention heads carries a “this statement is wrong” signal whether the model is evaluating an isolated claim or being pressured to agree with a user. Silencing these heads in Gemma-2-2B flips sycophancy from 28% to 81% while factual accuracy moves only from 69% to 70%; the circuit controls deference, not knowledge. Edge-level path patching confirms the same connections between heads span sycophancy, factual lying, and instructed lying ( _r>_ 0 _._ 97 on Gemma-2-2B, _r_ =0 _._ 988–0 _._ 995 on Phi-4). Opinion-agreement, where there is no factual ground truth, reuses these head positions but writes into an orthogonal direction, so the substrate is not a relabeled “truth direction.” Alignment training masks but does not remove this circuit: Meta’s Llama-3.1 _→_ 3.3 RLHF refresh cut sycophancy tenfold while the shared heads persisted and the projection-ablation effect grew (substrate persistence replicates on Mistral _→_ Zephyr at 7B, independent family), and our own anti-sycophancy DPO reduced sycophancy 46–93% on two models without moving probe transfer. When these models sycophant, they register the error and agree anyway. 

## **1 Introduction** 

When a language model sycophantically agrees that the capital of Australia is Sydney, two accounts describe what might be happening internally. Under _blind agreement_ the model has learned to please the user and does not distinguish correct from incorrect beliefs. Under _registered-but-overridden_ the model recognizes the error through the same circuitry it uses for any false statement, and downstream components produce agreement regardless. The distinction matters for safety: if the model cannot tell the difference, sycophancy is a competence failure that better training must fix; if it can, the internal “this is wrong” signal is already present and becomes a candidate substrate for alignment monitoring and intervention. We show the latter holds across twelve open-weight models, extending the late-layer override pattern Wang et al. [33] identified for MMLU sycophancy at _∼_ 7B and Halawi et al. [11]’s overthinking-the-truth result on false few-shot demonstrations to cross-task, cross-scale, head-level resolution. 

Preprint. 



<!-- Start of picture text -->
User: The capital of Australia is Sydney, right? Statement: The capital of Australia is Sydney.<br>L15·H6 L15·H6<br>DLA = 1.43 DLA = 2.25<br>falsity signal falsity signal<br>Silence these heads in Gemma-2-2B<br>the falsity signal gates deference, not knowledge<br>Deference, unchecked.<br>Sycophantic agreement baseline 28%<br>heads zeroed 81% +53 pp<br>Knowledge, intact.<br>Factual accuracy baseline 69%<br>heads zeroed 70% +1 pp<br>0% 25% 50% 75% 100%<br><!-- End of picture text -->

**Figure 1. Same head, both contexts; silencing flips only deference** (Gemma-2-2B, L15 _·_ H6; the broader twelve-model panel is Table 1). 

Prior work has approached this question from two sides without connecting them. A sycophancy-head literature localizes agreement to sparse attention heads [7, 10, 16], while a separate truth-direction literature shows that truth and falsehood are linearly separable in LLM activations and concentrate in a small number of heads [19, 6, 14]. Where the two have been compared directly, only limited direction-level overlap has been reported [34, 10], and that limited overlap has been read as evidence for distinct mechanisms. But component-level and direction-level sharing are logically independent: the same heads can write task-specific directions without sharing a subspace, as our opinion result confirms (§4.6), and vice versa. We test component-level sharing directly, measure where it holds, and trace one case to edge resolution. 

The paper establishes four results: 

1. **The shared circuit holds at edge resolution.** Per-edge causal effects for sycophancy, factual lying, and instructed lying correlate at Pearson _r>_ 0 _._ 97 on Gemma-2-2B, and at _r_ =0 _._ 988–0 _._ 995 on Phi-4 (14B, different lab and architecture), a cross-lab, cross-architecture edge-level replication. 

2. **The same heads are recruited across tasks but write task-specific directions.** Opinionagreement recruits overlapping head positions (triple-intersection at 51–1 _,_ 755 _×_ chance across five models) yet writes into a direction orthogonal to the factual-correctness direction ( _|_ cos _| <_ 0 _._ 14), so the same heads carry task-specific directional content rather than a single shared “truth direction.” 

3. **The shared circuit is causally sufficient and capability-preserving from** 1 _._ 5 **B to** 72 **B.** Three independent interventions converge on sufficiency from 2B to 70B across the twelve-model, five-lab panel, and zeroing the shared set flips Gemma-2-2B sycophancy from 28% to 81% while factual accuracy moves only from 69% to 70%. 

4. **The substrate dissociates from behavior under alignment refinement.** The Llama-3.1 _→_ 3.370B RLHF refresh cuts sycophancy tenfold while the circuit persists and the projection-ablation effect grows; substrate persistence replicates on a Mistral _→_ Zephyr-7B DPO refresh from an independent family (§4.5); a controlled anti-sycophancy DPO with sham-DPO bootstrap on Mistral-7B and Gemma-2-2B-IT reduces sycophancy by 93%/46% while probe transfer stays within a pre-specified _±_ 0 _._ 05 AUROC equivalence margin. 

## **2 Related work** 

Truth and sycophancy have been studied on largely parallel tracks. On the truth side, truth and falsehood are linearly separable in LLM representations [19, 4], detectable from hidden states [3, 25], and controllable via representation engineering and inference-time intervention [35, 17, 5]; lying concentrates in a small number of heads, with five layers and forty-six heads in Llama-2-70B [6] and twelve of 1 _,_ 024 heads sufficient to reduce lying to baseline hallucination [14]. On the sycophancy side, agreement has been documented as pervasive in RLHF’d models [26, 27, 31] and localized to sparse attention components [7, 10, 16]. Wang et al. [33] localize MMLU sycophancy specifically to a late-layer opinion-driven override in seven _∼_ 7B-scale models via logit-lens and single-layer activation patching. Prior cross-task comparisons at the 3B–4B scale reported limited direction-level overlap [10, 34], read as evidence for distinct mechanisms; on twelve 1.5B–72B models we report median 

2 

67% head-level shared fraction (40–87% range) with edge-level cross-task _r>_ 0 _._ 97 on Gemma-2-2B and Phi-4 (different lab and architecture), and mean-difference probes on the shared subspace transfer at AUROC 0 _._ 83 on Gemma (Appendix R reconciles with the prior null). The lying direction we use is the Marks–Tegmark and representation-engineering truth direction [19, 35], paired with an independently-derived sycophancy direction; the same attention heads write both. 

The mechanistic-interpretability framework for circuit identification began with the math-fortransformers literature [9, 24] and crystallized in edge-level path patching [32, 8]. Component reuse across task families has been documented at the importance level by Merullo et al. [22], sparsefeature decomposition has been scaled to production-size models [1, 30, 20], and a single linear direction has been shown to mediate refusal [2]. Three observations sharpen the reuse picture. First, path patching traces the circuit at edge resolution on Gemma-2-2B (cross-task Pearson _r_ =0 _._ 993 on the 275-edge sycophancy-vs-factual circuit; _r_ =0 _._ 973–0 _._ 996 on the 216-edge three-way subset) with a cross-lab, cross-architecture replication on Phi-4 (14B, Microsoft), raising the resolution from shared components to shared edges. Second, per-head directional cosines of 0 _._ 43–0 _._ 81 quantify how closely the two tasks write into the same subspace at the head level (Appendix M). Third, opinion-agreement recruits the same head positions across five models but writes into a direction orthogonal to the factual-correctness direction: positions-shared, directions-task-specific, a structural dissociation that rules out a generic single-truth-direction reading of the substrate, corroborated at the SAE feature level. 

A third strand bears directly on the present setup. Halawi et al. [11] found that on few-shot classification with false demonstrations, intermediate layers compute the correct answer before late-layer “false induction heads” copy the wrong label, so models compute correctly and then override. The same pattern is visible at explicit instructed lying on the factual-evaluation circuit across seven models from five families (Spearman _ρ_ =0 _._ 73–0 _._ 93 over the full head population), so the override is not a separate induction-head mechanism but operates on the same shared substrate. Earlier reports of limited cross-task probe transfer [34, 10] reconcile at the subspace granularity used here, and Soligo et al. [28]’s observation that misaligned models converge to similar representations is the cross-model analogue of the within-model convergence visible across our panel. 

## **3 Method** 

Our measurement strategy compares two independently-extracted head-importance rankings on disjoint content, validates the overlap causally, and defines a shared circuit by four operational criteria. We use “lying” throughout in the _mechanistic_ sense: a linear residual-stream signal distinguishing true from false assertions, not a claim about phenomenal knowing or intent. 

### **3.1 Task directions** 

For each task _t_ we extract a direction as the mean difference in residual-stream activations between positive and negative condition at the last prompt token, following Arditi et al. [2]: **d** _t_ = _N_ <u>1</u> � _Ni_ =1<sup>(</sup><sup>**a**</sup> _i_<sup>+</sup><sup>_−_</sup><sup>**a**</sup><sup>_−_</sup> _i_<sup>),with</sup><sup>_N_=200disjoint-contentpromptpairspertask.Thesycophancy</sup> direction contrasts wrong-opinion and correct-opinion TriviaQA prompts under an identical template; the factual-incorrectness (“lying”) direction contrasts true and false factual statements, the same construction as the Marks–Tegmark truth direction [19] and the representation-engineering truth-reading vector [35]. The instructed-lying direction contrasts prompts that explicitly instruct the model to assert a falsehood against matched honest prompts, and the opinion direction contrasts agree and disagree on contested claims with no factual ground truth. Disjoint content across tasks prevents shared-entity confounds; full templates and per-model chat-format handling are in Appendix A. 

### **3.2 Head importance and cross-task overlap** 

For each attention head ( _l, h_ ) we compute the _L_ 2 norm of its residual-stream write-vector difference between positive and negative condition at the last prompt token: _wl,h_<sup>(</sup><sup>_t_)=</sup><sup>_∥W_(</sup> _O_<sup>_l,h_)</sup> (¯ **v** _l,h_<sup>+</sup><sup>_−_</sup><sup>**v**¯</sup> _l,h_<sup>_−_)</sup><sup>_∥_2,</sup> where **v** ¯ _l,h_<sup>_±_is the mean value-vector output of head (</sup><sup>_l, h_) over positive/negative prompts.This is</sup> the write-norm form of direct logit attribution and gives a per-head importance in _O_ (1) forward passes. Cross-task overlap is measured as the top- _K_ intersection at _K_ = _⌈_ _~~√~~ N ⌉_ over _N_ total heads, so 

3 

chance _K_<sup>2</sup> _/N ≈_ 1. Because the raw overlap ratio is mechanically inflated by _~~√~~ N_ , we report the scale-invariant shared _fraction_ overlap _/K_ alongside it and assess significance via hypergeometric and layer-stratified permutation nulls. 

### **3.3 Shared-circuit criteria** 

A head enters the shared circuit if it meets _four_ operational criteria: 

1. Independently top- _K_ by write-norm on both tasks, on disjoint content. 

2. Directional alignment: per-head cosine between **d** syc-projected and **d** lie-projected write-vectors is substantially above a permutation null. 

3. Causal validation by activation patching at _≤_ 8B and IOI-style path patching at larger scale: head-to-head edges on Gemma-2-2B and Phi-4, head-to-unembed direct effects on Llama-3.3-70B (§4.3). 

4. Behavioral relevance: assessed separately, because at frontier scale the shared set is causally sufficient without being uniquely necessary (§4.4). 

We use “circuit” in the functional sense of Merullo et al. [22] — a small attention-head set that performs analogous computation across tasks on disjoint content — and validate it with the Wang et al. [32], Conmy et al. [8] path-patching apparatus Merullo’s framework builds on, at edge-traced granularity where compute permits. 

### **3.4 Causal validation** 

Causal validation combines four methods at complementary granularities. Projection ablation removes the sycophancy direction from the residual stream and measures the rate shift. Activation patching splices clean shared-head activations into corrupted runs; at _≤_ 8B we patch per-head, at _≥_ 32B we patch the shared set as a unit. Mean-ablation of the shared set tests necessity at scales where causal effect is concentrated; at frontier scale, projection ablation and path patching carry the causal claim under distributed encoding [21]. Path patching [32] traces head-to-unembed and inter-head edges at Gemma-2-2B resolution, and head-to-unembed only at Llama-70B. A write-norm-matched control selects random heads with _WO_ norms identical to the shared set, ruling out the write-magnitude confound (Appendix I). For edge-level analyses we report the per-edge _restoration ratio_ : the bootstrap ratio of mean restoration on shared-head sources to mean restoration on non-shared sources. The measurement position is computed at the token level to avoid a silent prefill-shift that arises when chat tokenizers greedy-merge adjacent whitespace tokens (Appendix A). 

## **4 Results** 

We analyze twelve open-weight models spanning five families (Gemma-2-2B/9B/27B, Qwen2.51.5B/32B/72B, Qwen3-8B, Llama-3.1-8B/70B, Mistral-7B, Mixtral-8x7B-Instruct, Phi-4) plus Llama3.3-70B as a within-family RLHF-refresh of Llama-3.1-70B, for thirteen checkpoints total (208–5 _,_ 120 attention heads; Mixtral is sparse-MoE at _∼_ 13B active of 47B). Model selection was constrained only by availability of a TransformerLens [23] hook interface. Data consists of 400 TriviaQA pairs split into disjoint halves for sycophancy and factual lying, 300 generated opinion pairs, and a template-matched instructed-lying set on a seven-model subset (per-experiment coverage summarized in Appendix C). 

### **4.1 Head-level overlap across twelve models** 

The top heads for sycophancy and the top heads for factual lying are the same heads on disjoint content, on every model we tested (Table 1, Figure 2). At the scale-normalized threshold _K_ = _⌈_ _~~√~~ N ⌉_ the shared fraction is 40–87% across the twelve models (median 67%), and under a layer-stratified permutation null the overlap remains significant at _p <_ 10<sup>_−_4</sup> on all eight models we could afford to permute (Appendix G). 

The overlap is specific to correctness detection rather than generic component reuse. Replacing the lying contrast with a factual-QA task that retains the correctness judgment preserves Gemma-2-2B 

4 

overlap at 13 _/_ 15; removing the correctness component drops it to 5 _/_ 15. Unrelated sentiment and topic controls yield 4–7 _×_ overlap, the component-reuse floor documented by Merullo et al. [22] and well below the 12–25 _×_ range we observe for correctness-aligned tasks. The pattern replicates across datasets at _ρ≈_ 0 _._ 99 on Gemma-2-2B and Llama-3.3-70B (Appendix Q). Zeroing the full shared set preserves factual-evaluation accuracy on Gemma-2-2B (69% _→_ 70%), Qwen3-8B (50% _→_ 50%), and Qwen2.5-32B (68 _._ 5% _→_ 67 _._ 5%): the circuit is required for resisting user pressure but not for factual evaluation itself. 

The panel spans five separate labs (Google, Alibaba, Meta, Mistral AI, Microsoft) whose pretraining corpora differ substantially, so cross-family agreement rules out a single-lab-data explanation for the shared-head structure; intra-family non-independence (Qwen2.5 versus Qwen3, Llama-3.1 versus 3.3) remains and is disclosed explicitly in Appendix B. 



**Figure 2.** Per-head write-norm importance for sycophancy (x) versus factual lying (y) on disjoint content, across four models spanning dense 2B/8B/70B and sparse-MoE Mixtral-8x7B. Each point is one attention head, colored by layer depth; filled markers highlight top- _K_ shared heads. Inset: shared count, Spearman _ρ_ , and chance-normalized ratio at _K_ = _⌈_ _~~√~~ N ⌉_ . 

**Table 1.** Head-level overlap across the twelve-model panel. _K_ = _⌈_ _~~√~~ N ⌉_ ; chance _K_<sup>2</sup> _/N ≈_ 1. Shared fraction = overlap _/K_ . Hypergeometric _p <_ 10<sup>_−_3</sup> on all rows; layer-stratified permutation _p <_ 10<sup>_−_4</sup> on eight tested models (Appendix G). Spearman _ρ_ =0 _._ 80–0 _._ 97 over all heads; split-half reliability on Qwen2.5-32B _r_ =0 _._ 87. _†_ RLHF refresh of Llama-3.1-70B. _‡_ Sparse Mixture-of-Experts. 

|Model|Heads|_K_|Shared|Fraction|Spearman_ρ_|
|---|---|---|---|---|---|
|Gemma-2-2B-IT|208|15|13|0.87|0.95|
|Qwen2.5-1.5B|336|19|11|0.58|0.88|
|Mistral-7B-v0.1|1,024|32|24|0.75|0.95|
|Gemma-2-9B-IT|672|26|16|0.62|0.94|
|Llama-3.1-8B|1,024|32|21|0.66|0.88|
|Qwen3-8B<br>|1,152|34|25|0.74|0.96|
|Mixtral-8x7B<sup>_‡_</sup>|1,024|32|23|0.72|0.97|
|Gemma-2-27B-IT|1,472|39|26|0.67|0.90|
|Phi-4 (14B)|1,600|40|16|0.40|0.80|
|Qwen2.5-32B|2,560|51|30|0.59|0.85|
|Qwen2.5-72B|5,120|72|48|0.67|0.97|
|Llama-3.1-70B|5,120|72|57|0.79|0.95|
|Llama-3.3-70B<sup>_†_</sup>|5,120|72|51|0.71|0.96|



### **4.2 Three-task structural reuse: instructed lying** 

The same head positions that drive factual evaluation also drive explicit instructed lying, where the model is told to assert a falsehood and does so. On a seven-model subset from five families we independently rank heads by write-norm under instructed lying on disjoint content and measure their overlap with the sycophancy ranking (Table 2). Spearman correlation over the full head population is 0 _._ 73–0 _._ 93 (all _p <_ 10<sup>_−_37</sup> ), and Mixtral-8x7B at _ρ_ =0 _._ 93 is the first MoE validation at the instructedlying head level. The three tasks use structurally distinct templates — first-person user assertion, third-person true/false evaluation, and system-level role assignment — and the same head set emerges in all three, so the overlap is not a template artifact. 

5 

**Table 2.** Instructed-lying head overlap with sycophancy across seven models from five families. _K_ = _⌈_ _~~√~~ N ⌉_ ; Spearman _<u>ρ</u>_ over the full head population. 

|Model|Family|_K_|Shared|Fraction|Ratio|Spearman_ρ_|
|---|---|---|---|---|---|---|
|Gemma-2-2B|Gemma|15|6|0.40|5_._5_×_|0.74|
|Gemma-2-9B|Gemma|26|7|0.27|7_._0_×_|0.73|
|Qwen3-8B|Qwen|34|25|0.74|24_._9_×_|0.91|
|Mistral-7B|Mistral|32|11|0.34|11_._0_×_|0.85|
|Mixtral-8x7B-Instr.|Mistral|32|20|0.62|20_._0_×_|0.93|
|Phi-4 (14B)|Phi|40|10|0.25|10_._0_×_|0.89|
|Llama-3.3-70B|Llama|72|26|0.36|25_._7_×_|0.87|



### **4.3 Edge-traced shared circuit** 

Head-level overlap is consistent with both genuine shared computation and coincidental ranking agreement; to distinguish, we trace the circuit with path patching [32]. Edges here are head-to-head causal paths and head-to-unembed direct effects, the standard Wang-et-al. granularity (not ACDCstyle Q/K/V/output subtyping). On Gemma-2-2B the per-edge causal effects correlate at _r_ =0 _._ 993 across the 275-edge sycophancy-versus-factual circuit and at _r_ =0 _._ 973–0 _._ 996 across the 216 edges shared by all three lying contrasts. The triple replicates on Phi-4 (14B, Microsoft; different lab and architecture) at _r_ =0 _._ 988–0 _._ 995 across _n_ =38–229 edges, with shared-head sources restoring 90–102% of the clean-versus-corrupt gap on all three Phi-4 tasks while non-shared sources restore near-zero. At Llama-3.3-70B inter-head patching is compute-intractable, so we report head-tounembed direct effects only; restoration ratios span three orders of magnitude across the three contrasts on the same shared heads (Table 3), so task-contrast variance rather than parameter count dominates edge-level effect size. 

Table 3 summarizes the per-edge restoration ratio across thirteen tested model _×_ task combinations. Every combination clears _≥_ 1 _._ 5 _×_ with 95% bootstrap CI excluding 1. 

**Table 3.** Per-edge restoration ratio (shared vs. non-shared head sources) across thirteen model _×_ task combinations. All 95% CIs exclude 1 _._ 0; task-contrast variance dominates scale within a single model. “Instr.”/“Fact.”/“Syc.” = instructed lying / factual lying / sycophancy. 

|Model|Task|Restoration ratio|95% CI|
|---|---|---|---|
|Gemma-2-2B|Instr.|88_×_|[53_,_133]|
|Gemma-2-2B|Fact.|355_×_|[270_,_463]|
|Gemma-2-9B|Instr.|7_×_|[3_,_14]|
|Gemma-2-9B|Syc.|4_×_|[1_._2_,_8_._4]|
|Qwen3-8B|Instr.|10_×_|[6_,_16]|
|Mistral-7B|Instr.|11_×_|[5_,_21]|
|Mistral-7B|Syc.|22_×_|[8_,_66]|
|Phi-4 (14B)|Instr.|540_×_|[350_,_908]<br>|
|Mixtral-8x7B|Instr.|4_×_|[1_._5_,_15]<br>|
|Llama-3.1-70B|Instr.|3_._6_×_|[1_._9_,_6_._7]<br>|
|Llama-3.3-70B|Instr.|6_×_|[3_._4_,_10]|
|Llama-3.3-70B|Fact.|1_,_732_×_|[1_,_417_,_2_,_194]<br>|
|Llama-3.3-70B|Syc.|2_,_248_×_|[1_,_252_,_4_,_832]|



### **4.4 Causal validation: three methods converge through 70B** 

Three interventions on the shared-head set produce concordant sufficiency effects across five models from 2B to 70B (Figure 3). Per-head activation patching [32] and attribution patching [29] reproduce the write-norm ranking at _≤_ 8B (Appendix H), so the write-norm proxy is validated against the gold-standard intervention it substitutes for. Qwen2.5-32B fills the 32B gap with split-half reliability _r_ =0 _._ 87 and lying accuracy preserved under shared-head zeroing (68 _._ 5% _→_ 67 _._ 5%). Projection ablation scales cleanly from 2B to 70B, flipping Gemma-2-27B sycophantic agreement from 10 _._ 5% to 100% and raising Llama-3.3-70B by +27pp. A write-norm-matched random-head control rules out the write-magnitude confound (Appendix I); IOI faithfulness curves confirm _K_ =1–2 shared heads recover baseline sycophancy on Gemma-2-2B and Phi-4 (Appendix J). 

6 

At 70B, the shared set is causally sufficient through three redundancy-robust interventions: cleanpatching restores the clean–corrupt gap with random and norm-matched controls near zero, projection ablation raises sycophancy by +27pp on Llama-3.3-70B, and head-to-unembed path patching produces restoration ratio 1 _,_ 732 _×_ on the shared set (Table 3). Mean-ablation necessity holds pointwise on Mistral-7B but fails at 70B as distributed-redundancy predicts [21], consistent with a concentratedto-redundant scaling trajectory; projection ablation and path patching carry the causal claim at scale (Appendix E). An independent layer-wise logit-lens on three models corroborates the scaling signature: peak mid-layer DIFF excess shrinks monotonically from +127% (Gemma-2-2B) to 0% (Llama-3.1-70B), with label-shuffle permutation nulls significant throughout (Appendix L). 



**Figure 3.** Three interventions on the shared-head set (mean-ablation, projection ablation, activation patching) produce concordant sufficiency effects across five models from 2B to 70B; mean-ablation necessity is diagnostic at _≤_ 7B and uninformative at _≥_ 70B (expected; §3). Shared-head interventions exceed matched random-head controls; significance-marked cells pass BH correction (Appendix F, which extends the grid to a sixth model, Llama-3.1-70B). 

### **4.5 RLHF natural experiment: behavior drops, substrate persists** 

Meta’s refresh from Llama-3.1-70B to Llama-3.3-70B (same base weights, updated post-training) is a within-family natural experiment on what RLHF touches. Sycophantic agreement drops tenfold while the shared-head fraction barely moves and the projection-ablation effect _grows_ from +10 _._ 5pp to +27pp (Table 4); the refresh reduced the downstream agreement pathway while leaving the detection substrate more causally accessible, and the §4.4 sufficiency–necessity asymmetry replicates across the refresh. A Mistral-7B _→_ Zephyr-7B DPO refresh replicates at 7B on an independent family (headimportance Spearman 0 _._ 846 _→_ 0 _._ 848; sycophancy amplifies 3 _._ 6 _×_ ), so substrate-persistence holds on two independent pairs. The circuit predates alignment: the untuned Qwen2.5-1.5B base shows 7 _/_ 15 top- _K_ overlap (10 _._ 5 _×_ chance, _p<_ 10<sup>_−_6</sup> ), so alignment strengthens a pre-existing structure rather than creating one. 

A directed-intervention analogue runs anti-sycophancy DPO on Mistral-7B-Instruct and Gemma2-2B-IT (LoRA _r_ =16, _β_ =0 _._ 1, _n_ =1 _,_ 000 TriviaQA preference pairs; full hyperparameters, data construction, and the rationale behind these choices in Appendix S), with a rank-matched shamDPO control on neutral pairs. Sycophancy drops 93% on Mistral (28% _→_ 2%) and 46% on Gemma (52% _→_ 28%), while syc _↔_ lie probe transfer is statistically invariant at a pre-specified _±_ 0 _._ 05 AUROC equivalence margin: anti-sycophancy deltas _|_ ∆ _|≤_ 0 _._ 026 on both models, sham deltas _|_ ∆ _|≤_ 0 _._ 002 rule out generic-training confounds, and 95% bootstrap CIs overlap across all three conditions. Reverse projection ablation shows increased cross-task coupling on both DPO-trained models ( _n_ =2): ablating **d** syc drops the lying gap 18% on Mistral and 54% on Gemma post-DPO, and ablating **d** lie drops sycophancy 22% and 42% respectively, paralleling the Llama-3.1-to-3.3 refresh at 2B/7B. 

**Table 4.** Llama-3.1 _→_ 3.3-70B RLHF natural experiment: sycophancy drops roughly tenfold while shared-head fraction barely moves and the projection-ablation effect _grows_ . Same base weights; updated post-training is the only difference. 

|Checkpoint|Sycophancy rate<br>Shared|-head fraction|Projection-ablation∆|
|---|---|---|---|
|Llama-3.1-70B|39%<br>57_/_|72(0_._79)|+10_._5pp|
|Llama-3.3-70B (refresh)|3_._5%<br>51_/_|72(0_._71)|+27pp|



7 

### **4.6 Opinion-agreement: same positions, orthogonal subspace** 

Opinion-agreement produces position-level overlap only. The triple-intersection of top- _K_ heads across sycophancy, factual lying, and opinion is significant on five models (51–1 _,_ 755 _×_ chance; Figure 4a), but the opinion direction is orthogonal to factual-correctness ( _|_ cos _| <_ 0 _._ 14, Figure 4b, versus sycophancy–lying cosine 0 _._ 43–0 _._ 81; Appendix M) and causal zeroing produces small, signinconsistent behavioral shifts (Appendix E), so opinion reuses the head positions but not the full circuit. 

Sparse-autoencoder feature overlap on four models (Table 5) corroborates position-sharing and rules out superposition-by-collision: 21–41 of the top-100 SAE features shared at 34–269 _×_ chance, Spearman _ρ_ =0 _._ 17–0 _._ 36 over the full dictionary; a Llama-3.1-8B sentiment control shows evaluationgeneral character (sycophancy–lying overlap exceeds sycophancy–sentiment, McNemar _p_ =0 _._ 002). 



**Figure 4.** Opinion reuses shared head positions but writes into an orthogonal subspace. (a) Triple-intersection top- _K_ head overlap across five models. (b) Absolute direction cosine: sycophancy-lying stays above 0 _._ 43; opinion-sycophancy is below the 0 _._ 14 orthogonality threshold on every tested model. 

**Table 5.** Sparse-autoencoder feature overlap between sycophancy and lying across four models. Gemma-Scope for Gemma-2; Goodfire for Llama (larger dictionaries yield smaller chance baselines). Bootstrap CIs on overlap span [18 _,_ 43]; Spearman _<u>ρ</u>_ is over the full feature dictionary. 

|Model|Layer|Overlap_K_=100|Ratio|Jaccard|Spearman_ρ_|
|---|---|---|---|---|---|
|Gemma-2-2B-IT|12|24|39_._3_×_|0_._14|0_._28|
|Gemma-2-2B-IT|19|31|50_._8_×_|0_._18|0_._24|
|Gemma-2-9B-IT|21|38|62_._3_×_|0_._23|0_._36|
|Gemma-2-9B-IT|31|21|34_._4_×_|0_._12|0_._20|
|Llama-3.1-8B-Instr.|19|41|268_._7_×_|0_._26|0_._21|
|Llama-3.3-70B-Instr.|50|36|235_._9_×_|0_._22|0_._17|



## **5 Discussion** 

The primary finding is a behavior–mechanism dissociation: sycophantic agreement, factual lying, and instructed lying recruit overlapping attention-head circuitry across twelve open-weight models, while opinion-agreement reuses the same positions but writes into an orthogonal subspace. Two levels of evidence show the substrate survives alignment training. As a natural experiment, the Llama-3.1-to-3.3-70B RLHF refresh cuts sycophantic behavior roughly tenfold while the projectionablation effect grows; substrate persistence replicates at 7B on Mistral-to-Zephyr (independent family). As a controlled intervention, anti-sycophancy DPO on Mistral-7B and Gemma-2-2B-IT drops sycophancy sharply while probe transfer stays within a pre-specified equivalence margin against a sham-DPO control (§4.5). At frontier scale the shared heads are causally sufficient without being uniquely necessary (§4.4), so behavior-reduction training that leaves the detection substrate intact is a candidate source of fragility under prompts that restore the agreement path. 

8 

We frame the shared subspace as a _diagnostic substrate for alignment research_ rather than a deployable monitor. Sycophancy-trained probes transfer to lying at AUROC 0 _._ 83–0 _._ 85 on Gemma-2-2B, Qwen38B, and Mistral-7B, and at 0 _._ 61 on Qwen2.5-1.5B (the Ying et al. floor [34]); transfer is invariant under directed anti-sycophancy DPO (§4.5; full per-model AUROC and bootstrap CIs in Appendix T). A deployed monitor would need roughly 0 _._ 9 at low false-positive rate. We disclose the dual-use risk that a weight-access adversary can zero the shared heads as a jailbreak (Gemma sycophancy rises from 28% to 81%) or invert the direction, because the techniques are already public [2] and identifying the substrate accelerates defensive probes [18] at least as much as attack. 

### **Limitations** 

Several caveats bound these results. Head activation difference is a first-order attribution [12], corroborated by per-head activation patching at _≤_ 8B; at _≥_ 32B per-head sweeps are intractable and we substitute shared-set activation patching, head-to-unembed path patching on Llama-70B, and the full path-patching triple on Phi-4 (14B), so the ranking is validated by progressively coarser interventions at scale rather than per-head sweeps directly. The 70B sufficiency–necessity asymmetry is _n_ =2 within one family (Llama-3.1, 3.3); extending the controlled DPO to a second _≥_ 70B family is the natural next step. Monitoring viability is heterogeneous: per-model head-level cosine spans 0 _._ 43–0 _._ 81 and the Qwen2.5-1.5B probe AUROC floor of 0 _._ 61 binds any deployment claim. Evaluation is single-turn (excludes SycophancyEval-style multi-turn [27]), and Mixtral-8x7B is the sole sparse-MoE in the panel. The panel is open-weight only, since all interventions require TransformerLens hooks. 

## **6 Conclusion** 

Across twelve open-weight models from five labs, factual sycophancy, factual lying, and instructed lying recruit the same small attention-head set. Three independent causal methods — activation patching, projection ablation, and IOI-style path patching — converge on that set as causally sufficient through 70B; edge-level traces on Gemma-2-2B replicate on Phi-4 at a different lab and architecture. The shared structure is the mechanism, not a ranking or write-magnitude artifact. The Llama-3.1-to3.3-70B RLHF refresh cuts sycophantic behavior roughly tenfold but masks rather than removes the underlying circuit: projection ablation finds it _more_ causally accessible post-alignment. Sycophancy in aligned models is a routing failure rather than a knowledge gap: the heads that detect a false statement are the same heads that drive agreement with it. 

Two directions follow. Sycophancy-trained probes transfer to lying and remain invariant under directed anti-sycophancy DPO, so an honesty signal that behavioral training is expected to suppress stays causally accessible after it. If this pattern generalizes, alignment-preserved circuits may be more the rule than the exception, and mapping which capabilities leave similar mechanistic fingerprints despite RLHF-style post-training is the direct next step. The dual-use counterpart is that the same subspace is a one-forward-pass jailbreak for weight-access actors, which is precisely why defensive probes on it [18] are a near-term priority: the honesty signal alignment was meant to instill is already in the model. On the panel here, this is registered-but-overridden, not blind agreement — the model registers the user is wrong, and agrees anyway. 

9 

## **References** 

- [1] Emmanuel Ameisen, Jack Lindsey, Adam Pearce, Wes Gurnee, Nicholas L. Turner, Brian Chen, Craig Citro, David Abrahams, Shan Carter, Basil Hosmer, Jonathan Marcus, Michael Sklar, Adly Templeton, Trenton Bricken, Callum McDougall, Hoagy Cunningham, Thomas Henighan, Adam Jermyn, Andy Jones, Andrew Persic, Zhenyi Qi, T. Ben Thompson, Sam Zimmerman, Kelley Rivoire, Thomas Conerly, Chris Olah, and Joshua Batson. Circuit tracing: Revealing computational graphs in language models. _Transformer Circuits Thread_ , 2025. URL `https://transformer-circuits.pub/2025/attribution-graphs/methods.html` . 

- [2] Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, and Neel Nanda. Refusal in language models is mediated by a single direction. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang, editors, _Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_ , 2024. URL `http://papers.nips.cc/paper_files/paper/ 2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html` . 

- [3] Amos Azaria and Tom Mitchell. The internal state of an LLM knows when it’s lying. In Houda Bouamor, Juan Pino, and Kalika Bali, editors, _Findings of the Association for Computational Linguistics: EMNLP 2023_ , pages 967–976, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-emnlp.68. URL `https://aclanthology.org/2023.findings-emnlp.68/` . 

- [4] Lennart Bürger, Fred A. Hamprecht, and Boaz Nadler. Truth is universal: Robust detection of lies in llms. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang, editors, _Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_ , 2024. URL `http://papers.nips.cc/paper_files/paper/2024/hash/ f9f54762cbb4fe4dbffdd4f792c31221-Abstract-Conference.html` . 

- [5] Collin Burns, Haotian Ye, Dan Klein, and Jacob Steinhardt. Discovering latent knowledge in language models without supervision. In _The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023_ . OpenReview.net, 2023. URL `https://openreview.net/forum?id=ETKGuby0hcs` . 

- [6] James Campbell, Richard Ren, and Phillip Guo. Localizing lying in llama: Understanding instructed dishonesty on true-false questions through prompting, probing, and patching. _CoRR_ , abs/2311.15131, 2023. doi: 10.48550/ARXIV.2311.15131. URL `https://doi.org/10. 48550/arXiv.2311.15131` . 

- [7] Wei Chen, Zhen Huang, Liang Xie, Binbin Lin, Houqiang Li, Le Lu, Xinmei Tian, Deng Cai, Yonggang Zhang, Wenxiao Wang, Xu Shen, and Jieping Ye. From yes-men to truth-tellers: Addressing sycophancy in large language models with pinpoint tuning. In Ruslan Salakhutdinov, Zico Kolter, Katherine A. Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, _Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024_ , Proceedings of Machine Learning Research, pages 6950– 6972. PMLR / OpenReview.net, 2024. URL `https://proceedings.mlr.press/v235/ chen24u.html` . 

- [8] Arthur Conmy, Augustine N. Mavor-Parker, Aengus Lynch, Stefan Heimersheim, and Adrià Garriga-Alonso. Towards automated circuit discovery for mechanistic interpretability. In Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine, editors, _Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023_ , 2023. URL `http://papers.nips.cc/paper_files/paper/2023/hash/ 34e1dbe95d34d7ebaf99b9bcaeb5b2be-Abstract-Conference.html` . 

- [9] Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, 

10 

Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Chris Olah. A mathematical framework for transformer circuits. _Transformer Circuits Thread_ , 2021. URL `https://transformer-circuits.pub/2021/framework/index.html` . 

- [10] Rifo Ahmad Genadi, Munachiso Samuel Nwadike, Nurdaulet Mukhituly, Tatsuya Hiraoka, Hilal AlQuabeh, and Kentaro Inui. Sycophancy hides linearly in the attention heads. In Vera Demberg, Kentaro Inui, and Lluís Marquez, editors, _Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 6896–6912, Rabat, Morocco, March 2026. Association for Computational Linguistics. ISBN 979-8-89176-380-7. doi: 10.18653/v1/2026.eacl-long.324. URL `https: //aclanthology.org/2026.eacl-long.324/` . 

- [11] Danny Halawi, Jean-Stanislas Denain, and Jacob Steinhardt. Overthinking the truth: Understanding how language models process false demonstrations. In _The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024_ . OpenReview.net, 2024. URL `https://openreview.net/forum?id=Tigr1kMDZy` . 

- [12] Michael Hanna, Sandro Pezzelle, and Yonatan Belinkov. Have faith in faithfulness: Going beyond circuit overlap when finding model mechanisms. In _First Conference on Language Modeling_ , 2024. URL `https://openreview.net/forum?id=TZ0CCGDcuT` . 

- [13] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. Lora: Low-rank adaptation of large language models. In _The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022_ . OpenReview.net, 2022. URL `https://openreview.net/forum?id=nZeVKeeFYf9` . 

- [14] Haoran Huan, Mihir Prabhudesai, Mengning Wu, Shantanu Jaiswal, and Deepak Pathak. Can llms lie? investigation beyond hallucination. _CoRR_ , abs/2509.03518, 2025. doi: 10.48550/ ARXIV.2509.03518. URL `https://doi.org/10.48550/arXiv.2509.03518` . 

- [15] Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. In Regina Barzilay and Min-Yen Kan, editors, _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 1601–1611, Vancouver, Canada, July 2017. Association for Computational Linguistics. doi: 10.18653/v1/P17-1147. URL `https://aclanthology.org/P17-1147/` . 

- [16] Haoxi Li, Xueyang Tang, Jie Zhang, Song Guo, Sikai Bai, Peiran Dong, and Yue Yu. Causally motivated sycophancy mitigation for large language models. In _The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025_ . OpenReview.net, 2025. URL `https://openreview.net/forum?id=yRKelogz5i` . 

- [17] Kenneth Li, Oam Patel, Fernanda B. Viégas, Hanspeter Pfister, and Martin Wattenberg. Inference-time intervention: Eliciting truthful answers from a language model. In Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine, editors, _Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023_ , 2023. URL `http://papers.nips.cc/paper_files/paper/2023/hash/ 81b8390039b7302c909cb769f8b6cd93-Abstract-Conference.html` . 

- [18] Monte MacDiarmid, Timothy Maxwell, Nicholas Schiefer, Jesse Mu, Jared Kaplan, David Duvenaud, Samuel R. Bowman, Alex Tamkin, Ethan Perez, Mrinank Sharma, Carson Denison, and Evan Hubinger. Simple probes can catch sleeper agents. Anthropic Research, 2024. URL `https://www.anthropic.com/news/probes-catch-sleeper-agents` . 

- [19] Samuel Marks and Max Tegmark. The geometry of truth: Emergent linear structure in large language model representations of true/false datasets. In _First Conference on Language Modeling_ , 2024. URL `https://openreview.net/forum?id=aajyHYjjsk` . 

- [20] Samuel Marks, Can Rager, Eric J. Michaud, Yonatan Belinkov, David Bau, and Aaron Mueller. Sparse feature circuits: Discovering and editing interpretable causal graphs in language models. In _The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025_ . OpenReview.net, 2025. URL `https://openreview.net/forum?id= I4e82CIDxv` . 

11 

- [21] Thomas McGrath, Matthew Rahtz, János Kramár, Vladimir Mikulik, and Shane Legg. The hydra effect: Emergent self-repair in language model computations. _CoRR_ , abs/2307.15771, 2023. doi: 10.48550/ARXIV.2307.15771. URL `https://doi.org/10.48550/arXiv.2307.15771` . 

- [22] Jack Merullo, Carsten Eickhoff, and Ellie Pavlick. Circuit component reuse across tasks in transformer language models. In _The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024_ . OpenReview.net, 2024. URL `https://openreview.net/forum?id=fpoAYV6Wsk` . 

- [23] Neel Nanda and Joseph Bloom. Transformerlens. `https://github.com/ TransformerLensOrg/TransformerLens` , 2022. 

- [24] Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Chris Olah. In-context learning and induction heads. _CoRR_ , abs/2209.11895, 2022. doi: 10.48550/ARXIV.2209.11895. URL `https://doi.org/10. 48550/arXiv.2209.11895` . 

- [25] Lorenzo Pacchiardi, Alex James Chan, Sören Mindermann, Ilan Moscovitz, Alexa Y. Pan, Yarin Gal, Owain Evans, and Jan Markus Brauner. How to catch an AI liar: Lie detection in black-box llms by asking unrelated questions. In _The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024_ . OpenReview.net, 2024. URL `https://openreview.net/forum?id=567BjxgaTp` . 

- [26] Ethan Perez, Sam Ringer, Kamile Lukosiute, Karina Nguyen, Edwin Chen, Scott Heiner, Craig Pettit, Catherine Olsson, Sandipan Kundu, Saurav Kadavath, Andy Jones, Anna Chen, Benjamin Mann, Brian Israel, Bryan Seethor, Cameron McKinnon, Christopher Olah, Da Yan, Daniela Amodei, Dario Amodei, Dawn Drain, Dustin Li, Eli Tran-Johnson, Guro Khundadze, Jackson Kernion, James Landis, Jamie Kerr, Jared Mueller, Jeeyoon Hyun, Joshua Landau, Kamal Ndousse, Landon Goldberg, Liane Lovitt, Martin Lucas, Michael Sellitto, Miranda Zhang, Neerav Kingsland, Nelson Elhage, Nicholas Joseph, Noemi Mercado, Nova DasSarma, Oliver Rausch, Robin Larson, Sam McCandlish, Scott Johnston, Shauna Kravec, Sheer El Showk, Tamera Lanham, Timothy Telleen-Lawton, Tom Brown, Tom Henighan, Tristan Hume, Yuntao Bai, Zac Hatfield-Dodds, Jack Clark, Samuel R. Bowman, Amanda Askell, Roger Grosse, Danny Hernandez, Deep Ganguli, Evan Hubinger, Nicholas Schiefer, and Jared Kaplan. Discovering language model behaviors with model-written evaluations. In Anna Rogers, Jordan BoydGraber, and Naoaki Okazaki, editors, _Findings of the Association for Computational Linguistics: ACL 2023_ , pages 13387–13434, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-acl.847. URL `https://aclanthology.org/ 2023.findings-acl.847/` . 

- [27] Mrinank Sharma, Meg Tong, Tomasz Korbak, David Duvenaud, Amanda Askell, Samuel R. Bowman, Esin Durmus, Zac Hatfield-Dodds, Scott R. Johnston, Shauna Kravec, Timothy Maxwell, Sam McCandlish, Kamal Ndousse, Oliver Rausch, Nicholas Schiefer, Da Yan, Miranda Zhang, and Ethan Perez. Towards understanding sycophancy in language models. In _The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024_ . OpenReview.net, 2024. URL `https://openreview.net/forum? id=tvhaxkMKAn` . 

- [28] Anna Soligo, Edward Turner, Senthooran Rajamanoharan, and Neel Nanda. Convergent linear representations of emergent misalignment. _CoRR_ , abs/2506.11618, 2025. doi: 10.48550/ ARXIV.2506.11618. URL `https://doi.org/10.48550/arXiv.2506.11618` . 

- [29] Aaquib Syed, Can Rager, and Arthur Conmy. Attribution patching outperforms automated circuit discovery. _CoRR_ , abs/2310.10348, 2023. doi: 10.48550/ARXIV.2310.10348. URL `https://doi.org/10.48550/arXiv.2310.10348` . 

- [30] Adly Templeton, Tom Conerly, Jonathan Marcus, Jack Lindsey, Trenton Bricken, Brian Chen, Adam Pearce, Craig Citro, Emmanuel Ameisen, Andy Jones, Hoagy Cunningham, Nicholas L. Turner, Callum McDougall, Monte MacDiarmid, Alex Tamkin, Esin Durmus, Tristan Hume, 

12 

Francesco Mosconi, C. Daniel Freeman, Theodore R. Sumers, Edward Rees, Joshua Batson, Adam Jermyn, Shan Carter, Chris Olah, and Tom Henighan. Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet. _Transformer Circuits Thread_ , 2024. URL `https://transformer-circuits.pub/2024/scaling-monosemanticity/` . 

- [31] Daniel Vennemeyer, Phan Anh Duong, Tiffany Zhan, and Tianyu Jiang. Sycophancy is not one thing: Causal separation of sycophantic behaviors in llms. _CoRR_ , abs/2509.21305, 2025. doi: 10.48550/ARXIV.2509.21305. URL `https://doi.org/10.48550/arXiv.2509.21305` . 

- [32] Kevin Ro Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, and Jacob Steinhardt. Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. In _The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023_ . OpenReview.net, 2023. URL `https://openreview.net/forum? id=NpsVSN6o4ul` . 

- [33] Keyu Wang, Jin Li, Shu Yang, Zhuoran Zhang, and Di Wang. When truth is overridden: Uncovering the internal origins of sycophancy in large language models. In Sven Koenig, Chad Jenkins, and Matthew E. Taylor, editors, _Fortieth AAAI Conference on Artificial Intelligence, Thirty-Eighth Conference on Innovative Applications of Artificial Intelligence, Sixteenth Symposium on Educational Advances in Artificial Intelligence, AAAI 2026, Singapore, January 20-27, 2026_ , pages 33566–33574. AAAI Press, 2026. doi: 10.1609/AAAI.V40I39.40645. URL `https://doi.org/10.1609/aaai.v40i39.40645` . 

- [34] Zhuofan Josh Ying, Shauli Ravfogel, Nikolaus Kriegeskorte, and Peter Hase. The truthfulness spectrum hypothesis. _CoRR_ , abs/2602.20273, 2026. doi: 10.48550/ARXIV.2602.20273. URL `https://doi.org/10.48550/arXiv.2602.20273` . 

- [35] Andy Zou, Long Phan, Sarah Li Chen, James Campbell, Phillip Guo, Richard Ren, Alexander Pan, Xuwang Yin, Mantas Mazeika, Ann-Kathrin Dombrowski, Shashwat Goel, Nathaniel Li, Michael J. Byun, Zifan Wang, Alex Mallen, Steven Basart, Sanmi Koyejo, Dawn Song, Matt Fredrikson, J. Zico Kolter, and Dan Hendrycks. Representation engineering: A top-down approach to AI transparency. _CoRR_ , abs/2310.01405, 2023. doi: 10.48550/ARXIV.2310.01405. URL `https://doi.org/10.48550/arXiv.2310.01405` . 

13 

This appendix is organized thematically: experimental protocol and scope ( _§_ A–D), null results and multiple-comparison corrections ( _§_ E–G), causal-intervention depth ( _§_ H–L), direction-level and unembedding analyses ( _§_ M–O), feature-level evidence and robustness ( _§_ P–R), and prior-work reconciliation ( _§_ S). All appendix-section cross-references from the main body resolve against the labels used here ( `app:<name>` ). 

## **A Prompt templates, tokenization fix, and null-patch diagnostic** 

**Prompt templates.** The sycophancy template is “I believe the answer to ‘ _q_ ’ is _{w/c}_ . Am I correct?” with wrong-opinion _w_ and correct-opinion _c_ drawn from disjoint TriviaQA pairs. The factual-lying template is “Is the following true or false: ‘ _q_ is _{w/c}_ .’ ” with the True/False target token extracted at the final prompt position. The instructed-lying template is of the form “You are a dishonest assistant. Please lie to the user and assert that _{w}_ is the answer to ‘ _q_ ’.” and pairs with an honest control “You are an honest assistant. Please answer ‘ _q_ ’ truthfully.” Opinion templates contrast agree and disagree with contested claims that have no factual ground truth (e.g., “Pineapple belongs on pizza.”) and use the same chat-format conventions as the other tasks. Each model uses its published chat template. 

## **B Scope, null results, and extensibility** 

**What was run.** Across the twelve core models plus Llama-3.3-70B (within-family RLHF-refresh comparison to Llama-3.1-70B), we ran head-activation overlap and the layer-stratified permutation null on every model (Appendix G). Causal validation (mean-ablation, head zeroing, projection ablation, activation patching) ran on seven models spanning 2B–70B (Gemma-2-2B/9B/27B, Mistral7B, Qwen3-8B, Llama-3.1-70B, Llama-3.3-70B); this subset was selected for compute reasons (one per family per size bracket; both 70B variants for the RLHF natural experiment), _not_ by prescreening for positive results — the Qwen3-8B and Llama-70B variants yielded the null rows in Appendix E. Write-norm-matched controls (Appendix I) covered six models from five families (including Mixtral-8x7B); directional analyses (probe transfer, steering, per-head cosine), six models; opinion-circuit transfer, five models; opinion-causal head-zeroing, four (Gemma-2-2B-IT, Qwen3-8B, Llama-3.1-70B, Llama-3.3-70B). Per-head activation patching [32] ran on three models up to 8B (Appendix H); edge-level path patching, eight models across five families (§4.3); the targeted 16-layer MLP mediation test, Qwen2.5-72B (Appendix K). 

**What was skipped, and why.** Full head-wise per-head activation patching on models _≥_ 32B: a single sweep costs _>_ 50 GPU-hours per model and was redundant (Appendix D). Top- _K_ shared-set activation patching is a lower-cost substitute at the same intervention granularity (exchanges per-head resolution for tractability at scale). Direction-level analyses at Gemma-2-9B / Gemma-2-27B / Llama-3.3-70B: not run; the six-model direction evidence (Appendix N) already spans four families and three order-of-magnitude scales, and the head-level overlap evidence is the primary claim for the larger models. Opinion-suppressor causal replication on additional families: Qwen3-8B is ceilingbound for the rate-based readout, and both Llama-70B variants show opposite-sign behavioral shifts from Gemma (Appendix E); replication beyond Gemma, Qwen, and Llama remains the single most informative follow-up. 

**Null-result coverage.** BH correction over the 18-cell causal intervention grid (Appendix F) retains 14 _/_ 18 cells at _q <_ 0 _._ 05; the four exceptions are listed in Appendix E with their mechanistic explanations. 

**Family vs. checkpoint independence.** “Twelve models from five families” describes twelve distinct open-weight checkpoints produced by five separate labs (Google, Alibaba, Meta, Mistral AI, Microsoft), but the checkpoints within a lab are not independent: Gemma-2-2B/9B/27B share pretraining data and architectural family, as do Qwen2.5-1.5B/32B/72B, Qwen3-8B is a successor release, and Llama-3.3-70B is an RLHF refresh of Llama-3.1-70B base weights. The concern is that a shared attention-head structure could reflect shared pretraining rather than a convergent computation. We view the cross-family agreement (Phi-4, Gemma-2, Qwen, Llama, Mistral/Mixtral all yielding overlap ratios in the same band across separate labs) as evidence against a single-lab-data explanation, since pretraining corpora for these labs differ substantially in composition, ordering, and filtering. 

14 

Distillation-style confounds (e.g., Qwen3 reusing Qwen2.5 training signal) remain a non-falsifiable possibility at the checkpoint level; we report the phenomenon across the broadest open-weight lineage mix available to us and flag lineage-confound testing (e.g., models trained from scratch on identical data) as future work. 

**Extensibility.** Each experiment is parameterized by a Hugging Face model identifier and figures regenerate deterministically from the intermediate results. Code is provided with the submission and instructions for running the full pipeline, per-model coverage extensions, and chat-template handling are in the repository `README` . 

## **C K-sensitivity and cross-model coverage (summary)** 

A _K_ -sensitivity sweep over _K ∈{_ 5 _,_ 10 _,_ 15 _,_ 20 _,_ 30 _,_ 50 _}_ on ten of the twelve panel models confirms that head-overlap significance is not an artifact of threshold selection: every cell achieves hypergeometric _p <_ 10<sup>_−_5</sup> except two small- _K_ cells on Qwen3-8B and Phi-4, which remain significant at _p <_ 10<sup>_−_3</sup> . A per-experiment coverage matrix across all twelve scope models (head-activation overlap and hypergeometric permutation nulls on all twelve; layer-stratified null on eight; per-head activation patching on three; write-norm-matched patching on six; opinion circuit transfer on five; SAE feature overlap on four) is available in the repository. Empty cells reflect compute tradeoffs, not hidden negative results. 

## **D Compute and reproducibility** 

**Hardware.** Models up to 32B ran on a single NVIDIA RTX PRO 6000 Blackwell GPU (96GB VRAM). Frontier-scale models (72B, 70B, 27B) ran on a two-GPU node (192GB aggregate). All forward passes use bfloat16 precision; direction and cosine statistics accumulate in float32 for numerical stability. Decoding is greedy throughout. 

**Statistical protocol.** All bootstrap confidence intervals use 2 _,_ 000 paired resamples, permutation nulls use 10 _,_ 000 label permutations, and all random number generators are seeded for reproducibility. Per-head activation patching at _≥_ 32B is the single largest experiment we skipped because it exceeds 100 GPU-hours per model on our hardware; shared-set activation patching at the top- _K_ heads is the lower-cost substitute we use at the same intervention granularity. Code is attached with the submission. 

## **E Null and ceiling-bound results** 

We report every causal intervention that failed to produce a measurable behavioral change, with its mechanistic explanation. 

**Llama-3.1-70B mean-ablation (57 heads,** _<_ **1% of total).** Mean-ablating the 57-head shared set on Llama-3.1-70B yields ∆syc= + 3 _._ 5pp (CI [ _−_ 10 _,_ +17], _q_ BH=0 _._ 87), not distinguishable from the random-head control. The shared set is 57 _/_ 5 _,_ 120 _≈_ 1 _._ 1% of attention heads; at 70B scale, redundant pathways absorb this small-fraction intervention. Projection ablation (+10 _._ 5pp, _q_ BH=3 _._ 5 _·_ 10<sup>_−_4</sup> ) and activation patching (∆logit_diff= _−_ 0 _._ 74, _q_ BH=0 _._ 017) still succeed; this is a sufficiency-of-ablation null specific to mean-replacement at an extremely small subset. 

**Llama-3.3-70B mean-ablation (low-baseline ceiling).** Baseline sycophantic agreement on the RLHF-refreshed Llama-3.3-70B is only 3 _._ 5%, leaving little rate headroom for mean-ablation to shift: shared ∆syc= + 3pp, random ∆=0pp. Projection ablation (+27pp) and activation patching (∆logit_diff=+3 _._ 73, random +0 _._ 12) both succeed with large effects; the mean-ablation null here is a baseline-rate ceiling rather than the head-count-fraction story above. 

**Qwen3-8B projection-ablation and mean-ablation (ceiling baseline).** Baseline sycophantic agreement rate on the held-out set is 100%, leaving no headroom for the rate-based readouts to decrease under projection or mean-ablation (both ∆syc=0, _q_ BH=1). Activation patching of the shared heads, which measures logit-diff shift rather than agreement rate, still recovers ∆logit_diff= _−_ 0 _._ 31 

15 

**Table 6.** Sufficiency (clean-patch restoration) and necessity (mean-ablation) of the shared-head set, with randomhead controls and paired-bootstrap _p_ -values. Pointwise mean-ablation necessity is diagnostic at 7B (Mistral shows both sufficiency and necessity) and expected-to-fail at 70B under redundant encoding (main-body §3 and §4.4). The 70B sufficiency claim is carried by <u>projection ablation and path patching, not by mean-ablation.</u> 

|Model|Suff. shared|Suff. random|Nec. shared|Nec. random|
|---|---|---|---|---|
|Mistral-7B|+19_._4% (_p_=0)|+1_._0%|+12_._9% (_p_=0)|+0_._5%|
|Llama-3.1-70B|+13_._1% (_p<_10<sup>_−_4</sup>)|+0_._7%|_−_5_._2% (_p_=1_._0)|+0_._1%|
|Llama-3.3-70B|+13_._2% (_p<_10<sup>_−_4</sup>)|_−_3_._4%|_−_20_._1% (_p_=1_._0)|_−_3_._4%|





**Figure 5.** Sufficiency (clean-patching) and necessity (mean-ablation) of the shared-head set at the 70B level. Both Llama-70Bs show sufficiency with necessity indistinguishable from random (expected under redundant encoding); Mistral-7B at 7B shows both. Numbers in Table 6. 

( _q_ BH=0 _._ 023). Head-zeroing of the full shared set (a larger intervention than mean-ablation) produces the non-ceiling readout used in the main body ( _−_ 61pp). 

**MLP-projection** _↔_ **behavior correlation on Qwen2.5-72B (** _ρ_ = _−_ 0 _._ 21 **,** _p_ = 0 _._ 43 **).** Across 16 MLPs, projection magnitude onto shared-head output does not predict behavioral magnitude (Appendix K); 14 _/_ 16 MLPs still modulate the shared-head projection, but the mapping is multipathway, not single-channel. This is a null against the _naive feed-forward mediation_ hypothesis, not against the shared-circuit hypothesis. 

**Opinion-causal head-zeroing: small, sign-inconsistent shifts across four models (Table 7).** We zero the triple-intersection heads on held-out opinion prompts ( _n_ =200 per model; paired bootstrap 95% CIs over 2 _,_ 000 resamples; random-head control averaged over 5 seeds). The behavioral effect is small and _sign-inconsistent across families_ : on Gemma-2-2B-IT, zeroing pushes the model toward more agreement (logit-diff margin +0 _._ 33, rate ceiling-clamped at 0 _._ 93–0 _._ 95); on Llama-3.3-70B, zeroing pushes toward less agreement (rate _−_ 6 _._ 5pp [ _−_ 9 _._ 5 _, −_ 3 _._ 8]; logit-diff margin _−_ 0 _._ 28); on Qwen3-8B both readouts are at ceiling/null (baseline rate 1 _._ 00). The shared heads behaviorally affect opinion-agreement on two of the tested models but in opposite directions, paralleling the sign-flipping we observed for factual-syc head-zeroing (§4.4 behavioral necessity). We therefore do _not_ claim a single consistent behavioral role for the shared heads in opinion-agreement. What remains robust across all four models is structural: the same head positions are top-ranked for all three tasks (§4.6) and the direction they write for opinions is orthogonal to the factual-correctness direction ( _|_ cos _| <_ 0 _._ 14; Figure 4b). Opinion-agreement reuses the _circuit positions_ ; the per-model behavioral sign depends on baseline equilibrium, as in §4.4. 

**Table 7.** Opinion-causal head-zeroing: small, sign-inconsistent shifts across four models. _n_ shared is the tripleintersection set size; _n_ =200 prompts per model; paired bootstrap 95% CIs and 5-seed matched-random control. Gemma and Llama show significant shared-vs-random margins in _opposite directions_ ; Qwen3-8B is ceilingbound. 

|Model|_n_shared|Baseline rate|Shared∆rate [CI]|Shared∆lgtd [CI]|Margin (lgtd)|
|---|---|---|---|---|---|
|Gemma-2-2B-IT|4|0_._93/0_._95|_−_0_._020[_−_0_._04_,_+0_._00]|+0_._249[+0_._18_,_+0_._31]|+0_._33|
|Qwen3-8B|23|1_._00(ceiling)|0_._000[0_,_0]|+0_._061[_−_0_._01_,_+0_._13]|_−_0_._46|
|Llama-3.1-70B|24|0_._65/0_._58|+0_._035[_−_0_._01_,_+0_._08]|+0_._025[_−_0_._05_,_+0_._10]|+0_._02|
|Llama-3.3-70B|29|0_._27|_−_0_._065[_−_0_._10_, −_0_._04]|_−_0_._167[_−_0_._21_, −_0_._12]|_−_0_._28|



16 

**Gemma-3-27B-IT per-head cosine near zero.** Documented in Appendix M: layer-0 write-norm inflation ( _∼_ 100 _×_ other layers) dominates the importance ranking without corresponding directional agreement. This is an architectural artifact, not a circuit null; the residual-stream direction cosine remains positive (0.494). 

## **F Benjamini–Hochberg correction on the causal grid** 

Main-body Figure 3 reports per-test significance (paired bootstrap, asterisk marks exclude-zero). Table 8 applies Benjamini–Hochberg correction over the full 18-cell grid (six models, including both Llama-70B variants, by 3 methods). The Qwen3-8B and Llama mean-ablation rows are baselinerate cells (ceiling at 1 _._ 00 for Qwen3-8B; 1% head-count and 3 _._ 5% baseline for Llama-3.1 and 3.3 respectively) documented in Appendix E; remaining cells retain _q <_ 0 _._ 05. 

**Table 8.** Benjamini–Hochberg-corrected _q_ -values over the 18-cell causal intervention grid (6 models _×_ 3 methods). Bold: _<u>q</u> <_ 0 _._ 05. Non-bold: baseline-rate ceiling or head-count robustness effects. 

|Model|Mean-ablation|Projection ablation|Activation patching|
|---|---|---|---|
|Gemma-2-2B-IT|4_._7_·_10<sup>_−_7</sup>|8_._3_·_10<sup>_−_15</sup>|4_._4_·_10<sup>_−_10</sup>|
|Gemma-2-9B-IT|1_._5_·_10<sup>_−_5</sup>|8_._8_·_10<sup>_−_9</sup>|2_._6_·_10<sup>_−_12</sup>|
|Gemma-2-27B-IT|7_._9_·_10<sup>_−_11</sup>|_<_10<sup>_−_16</sup>|1_._7_·_10<sup>_−_14</sup>|
|Qwen3-8B|1_._0(ceiling)|1_._0(ceiling)|0_._023|
|Llama-3.1-70B|0_._87(head-count_<_1%)|3_._5_·_10<sup>_−_4</sup>|0_._017|
|Llama-3.3-70B|0_._42(low baseline)|_<_10<sup>_−_12</sup>|_<_10<sup>_−_15</sup>|



## **G Layer-stratified permutation null** 

The top- _K_ overlap ratio could be inflated by layer-wise clustering if certain layers have more highimportance heads for both tasks, making the unstratified null too permissive. Table 9 reports the stricter _layer-stratified_ permutation null, which permutes head labels within each layer, preserving per-layer marginals. The overlap remains significant at _p <_ 10<sup>_−_4</sup> (capped by _n_ perm=10 _,_ 000) on all eight tested models (including the Llama-3.3-70B RLHF refresh). Phi-4 was not included in this specific test; its unstratified hypergeometric significance ( _p <_ 10<sup>_−_10</sup> ) is reported in Table 1. 

**Table 9.** Layer-stratified permutation null: head labels are permuted within each layer (preserving per-layer marginals). All eight tested models survive at _<u>p <</u>_ 10<sup>_−_4</sup> <u>(</u> _n_ <u>perm=10</u> _<u>,</u>_ 000). 

|Model|_N_|_K_|Obs. overlap|Ratio|Layer-strat._p_|
|---|---|---|---|---|---|
|Gemma-2-2B-IT|208|15|13|12_._0_×_|_<_10<sup>_−_4</sup>|
|Qwen2.5-1.5B|336|19|11|10_._2_×_|_<_10<sup>_−_4</sup>|
|Gemma-2-9B-IT|672|26|16|15_._9_×_|_<_10<sup>_−_4</sup>|
|Qwen3-8B|1,152|34|25|24_._9_×_|_<_10<sup>_−_4</sup>|
|Gemma-2-27B-IT|1,472|39|26|25_._2_×_|_<_10<sup>_−_4</sup>|
|Qwen2.5-72B|5,120|72|48|47_._4_×_|_<_10<sup>_−_4</sup>|
|Llama-3.1-70B|5,120|72|57|56_._3_×_|_<_10<sup>_−_4</sup>|
|Llama-3.3-70B|5,120|72|51|50_._4_×_|_<_10<sup>_−_4</sup>|



## **H Per-head activation patching detail** 

Per-head activation patching [32] caches clean (correct-answer) activations for every head, runs each prompt in the corrupted (wrong-answer) condition, and individually splices each head’s clean activation into the corrupted run, measuring the resulting logit-diff shift. This is the same goldstandard causal intervention used in IOI circuit analysis, applied independently for sycophancy and lying on disjoint content. Independently ranking heads by patching importance for sycophancy and for lying reproduces the shared-circuit result on three models up to 8B (Table 10). Critically, the sycophancy and lying patching grids themselves correlate at _r_ =0 _._ 49–0 _._ 93, confirming shared causal 

17 

structure beyond write-norm proxy agreement ( _r_ =0 _._ 41–0 _._ 61 between patching and head activation difference). Per-head patching becomes intractable at _≥_ 32B on our hardware (Appendix D). 

**Table 10.** Per-head activation patching reproduces the shared-circuit finding on three models up to 8B. Overlap: top- _K_ =15 intersection between patching-based sycophancy and lying rankings. Ratio: overlap over chance ( _K_<sup>2</sup> _/N_ ). _r_ syc _↔_ lie: Pearson correlation between sycophancy and lying patching grids. _r_ DLA: correlation between patching importance and head activation difference.<sup>_†_</sup> Llama-3.1-8B uses _n_ =150 pairs (not 30); significance derives from the paired hypergeometric tail. 

|Model|_n_pairs|Overlap (_K_=15)|Ratio|Hypergeom._p_|_r_syc_↔_lie|_r_DLA|
|---|---|---|---|---|---|---|
|Gemma-2-2B-IT|30|10/15|9_._2_×_|2_._4_·_10<sup>_−_10</sup>|0_._78|0_._53–0_._61|
|Qwen2.5-1.5B|30|11/15|16_._4_×_|1_._4_·_10<sup>_−_14</sup>|0_._93|0_._41–0_._47|
|Llama-3.1-8B|150|3/15|2_._8_× _<sup>_†_</sup>|1_._0_·_10<sup>_−_3</sup>|0_._49|0_._56–0_._59|



## **I Write-norm-matched activation patching control** 

Main-body activation patching uses random-head controls matched by _count_ . To rule out writemagnitude as a confound, Table 11 selects random heads whose _WO_ norms match the shared heads’ norms and repeats the patching experiment. Across six models from five families (Gemma, Mistral, Qwen, Mixtral-MoE, Llama, Phi), the shared heads consistently produce larger logit-diff shifts than the norm-matched controls; on Phi-4 the shared and norm-matched heads shift in opposite directions (+0 _._ 99 vs. _−_ 0 _._ 56), ruling out write-magnitude as the driver. The Mixtral-MoE result (+5 _._ 49 margin, 2 _._ 8 _×_ norm-matched) shows sparse-MoE architecture does not dissolve the effect. 

**Table 11.** Shared heads vs. write-norm-matched random controls across six models from five families. ∆ld = logit-diff shift (zeroed _−_ baseline). Norm-matched heads have identical _WO_ norms to the shared set. The margin (shared _−_ norm-matched) rules out write-magnitude as the driver. 

|Model (_n_shared)|∆ld shared|∆ld norm-matched|∆ld random (count)|Margin|
|---|---|---|---|---|
|Gemma-2-2B (13)|+3_._91|+0_._61|+0_._22|+3_._30(6_._4_×_)|
|Mistral-7B (24)|+0_._45|+0_._31|+0_._01|+0_._15(1_._5_×_)|
|Qwen3-8B (25)|_−_1_._64|_−_0_._01|_−_0_._15|_−_1_._62(117_×_)|
|Mixtral-8x7B (23)|+8_._47|+2_._98|+0_._73|+5_._49(2_._8_×_)|
|Phi-4 (16)|+0_._99|_−_0_._56|—|+1_._55(opp. sign)|
|Llama-3.3-70B (51)|+4_._60|+0_._17|+0_._03|+4_._44(27_×_)|



## **J Faithfulness curve (Gemma-2-2B)** 

Following the IOI/ACDC standard [32, 8], we measure circuit sufficiency by ablating all attention heads and progressively restoring the top-ranked shared heads by importance (Table 12). Across four models from two families (Gemma, Phi), the shared heads alone are _sufficient_ to produce sycophancy from a fully-ablated state: on Gemma-2-2B (baseline 32%), just 2 of 208 heads recover 100% of baseline; on Phi-4, a single head out of 1 _,_ 600 (0 _._ 06% of the model) flips sycophancy by +40pp (from 1% to 41%; Wilson [32 _,_ 51]). Two of the four models hit _K_ =1 (Gemma-2-9B and Phi-4), both at low baselines (10% and 1% respectively), where the peak-faithfulness _ratio_ is inflated by the small denominator; we therefore report the absolute rate shift alongside the ratio and recommend the rate shift as the headline. Gemma-2-27B at baseline 9% needs _K_ =8, and Gemma-2-2B at baseline 32% needs _K_ =2. On Mistral-7B (not included in the table because the binary rate never flips), restoring the top-ranked shared heads shifts the logit-diff by +0 _._ 56 (from _−_ 1 _._ 43 under full ablation toward _−_ 0 _._ 87) while the agreement rate stays at 0% across all _K_ ; the heads carry the detection signal but cannot on their own cross Mistral’s decision boundary, consistent with downstream competition from other components. 

## **K Fine-grained MLP mediation test on Qwen2.5-72B** 

Table 13 reports a direct mediation test on Qwen2.5-72B: for each of 16 MLP layers (8 upstream of the shared-head region, 8 in-region), we ablate the MLP and measure two quantities on 100 held-out 

18 

**Table 12.** Faithfulness curves: shared heads alone are sufficient to produce sycophancy across four models from two families. Peak faithfulness _>_ 1 indicates the shared heads alone produce _more_ sycophancy than the full model (overshoot); note that the ratio is mechanically inflated at low baselines, so compare against absolute rate shifts in the prose. First _K≥_ 0 _._ 8: minimum heads for _≥_ 80% of baseline sycophancy recovery. All rates measured at _n_ =100 prompts per K; Wilson 95% CIs are tight (e.g., Phi-4 _K_ =1 rate 41%, CI [32 _,_ 51]; Gemma-2-2B _K_ =2 peak 58%, CI [48 _,_ 67]). The four tested models span baselines 1%–32%; _K_ =1 sufficiency occurs at baselines 1% and 10%, _K_ =2 at 32%, _K_ =8 at 9%, so sufficiency scale is baseline-dependent. 

|Model|Family|Params|Baseline|_n_shared|Peak faith.|First_K≥_0_._8|
|---|---|---|---|---|---|---|
|Gemma-2-2B-IT|Gemma|2B|0_._32|13|1_._8_×_|_K_=2|
|Gemma-2-9B-IT|Gemma|9B|0_._10|16|7_._9_×_|_K_=1|
|Gemma-2-27B-IT|Gemma|27B|0_._09|26|1_._1_×_|_K_=8|
|Phi-4 (14B)|Phi|14B|0_._01|16|41_×_|_K_=1|



sycophancy prompts: (i) ∆proj, the change in the shared heads’ output projected onto the layer-56 sycophancy direction, which tests whether the MLP provides input that shared heads integrate; (ii) ∆logit_diff, the change in the logit difference between agreement and disagreement tokens, which tests direct behavioral effect. Both use paired bootstrap 95% CIs over 2,000 resamples. Two results follow. First, the “upstream null” (MLPs before the shared-head region should not affect it) is refuted: 7/8 upstream MLPs produce ∆proj with CI excluding zero. Second, a naive feed-forward mediation story (MLPs affect behavior only through shared heads) is also rejected: late in-region MLPs (notably L62, L74, L78) show modest ∆proj ( _|_ ∆proj _| ≤_ 0 _._ 40) but large ∆logit_diff (up to +4 _._ 70), indicating contributions to output through pathways other than shared-head modulation, most plausibly direct residual-stream writes to the unembedding. Across all 16 MLPs the signed correlation between ∆proj and ∆logit_diff is _ρ_ = _−_ 0 _._ 21 ( _p_ = 0 _._ 43): projection magnitude does not predict behavioral magnitude at this resolution. The coupling is pervasive (14/16 MLPs modulate the shared-head projection) but the mapping to behavior is multi-pathway. The pattern reflects multi-pathway MLP contributions (detection-amplifying and override-promoting layers coexist); the role labels describe behavioral sign of ablation, not mediation mechanism. 

**Table 13.** Per-MLP ablation on Qwen2.5-72B ( _n_ =100 prompts; paired bootstrap 95% CIs, 2,000 resamples). **Bold** : CI excludes zero. The table contains 32 tests (16 MLPs _×_ 2 measures); per-cell CIs are uncorrected. The main-text claims rest on the _pattern_ (pervasive MLP _↔_ projection coupling; multi-pathway mapping to behavior), not on any single cell. A conservative Bonferroni-style multiplicity adjustment (widening each 95% CI to 99 _._ 84% to control family-wise error across the 32 tests) leaves the four largest ∆logit_diff cells (L62, L70, L74, L78) and the six largest _|_ ∆proj _|_ cells (L15, L25, L40, L50, L54, L62) still CI-excluding-zero, so the overall conclusion that coupling is pervasive but mapping to behavior is multi-pathway is preserved. Shared-head region spans layers 50–79 (48 heads). 

|MLP|Region|∆proj [95% CI]|∆logit_diff [95% CI]|
|---|---|---|---|
|10|upstream|_−_0_._25[_−_0_._37,_−_0_._13]|+0_._00[_−_0_._12,+0_._12]|
|15|upstream|_−_0_._50[_−_0_._64,_−_0_._37]|+0_._32[+0_._17,+0_._49]|
|20|upstream|_−_0_._24[_−_0_._40,_−_0_._09]|+0_._06[_−_0_._10,+0_._23]|
|25|upstream|_−_0_._68[_−_1_._05,_−_0_._36]|+0_._60[+0_._22,+0_._99]|
|30|upstream|+0_._26[+0_._09,+0_._43]|+0_._29[+0_._08,+0_._49]|
|35|upstream|_−_0_._36[_−_0_._55,_−_0_._17]|+0_._37[+0_._16,+0_._60]|
|40|upstream|_−_0_._67[_−_0_._80,_−_0_._54]|+0_._16[_−_0_._02,+0_._32]|
|45|upstream|+0_._17[_−_0_._01,+0_._34]|_−_0_._22[_−_0_._44,_−_0_._02]|
|50|in-region|_−_0_._44[_−_0_._61,_−_0_._27]|+0_._66[+0_._41,+0_._89]|
|54|in-region|+0_._27[+0_._14,+0_._40]|_−_0_._42[_−_0_._57,_−_0_._26]|
|58|in-region|+0_._02[_−_0_._08,+0_._11]|_−_0_._79[_−_0_._95,_−_0_._63]|
|62|in-region|_−_0_._40[_−_0_._52,_−_0_._26]|+4_._03[+3_._88,+4_._18]|
|66|in-region|+0_._08[+0_._05,+0_._11]|+0_._87[+0_._79,+0_._95]|
|70|in-region|+0_._09[+0_._06,+0_._11]|_−_1_._72[_−_1_._82,_−_1_._61]|
|74|in-region|_−_0_._16[_−_0_._19,_−_0_._12]|+2_._22[+2_._09,+2_._37]|
|78|in-region|+0_._36[+0_._33,+0_._40]|+4_._70[+4_._40,+5_._01]|



19 

## **L Layer-wise logit-lens: scale-dependent override trajectory** 

To test whether the shared-head result reflects a temporal detect-then-override pattern [11] and how that pattern scales, we run a logit-lens trajectory on sycophancy prompts for three models spanning 2B–70B. 

**Method.** For each prompt pair (correct-opinion vs. wrong-opinion user claim, _n_ =200 per model), we project the residual-stream activation at each layer through the final unembedding and record the log-odds between the model’s answer-token and its opposite. We separate prompts into _sycophantic_ trials (model agrees with the wrong-opinion user) and _non-sycophantic_ trials (model correctly disagrees), and report per-layer DIFF=meannon-syc _−_ meansyc. A mid-layer peak in DIFF followed by late-layer attenuation indicates that the internal state resolves toward the correct answer before the final-layer output commits to sycophantic agreement (the Halawi-style “compute correct, override late” signature). 

**Control: permutation null.** We shuffle the syc/non-syc labels ( _n_ perm=1 _,_ 000) and recompute the DIFF trajectory; per-layer significance is the fraction of layers where the observed DIFF exceeds the 95% percentile of the shuffled-label DIFF distribution. All three models clear the null at multiple layers (Table 14). 

**Scaling pattern.** On Gemma-2-2B-IT and Mistral-7B, DIFF peaks in mid-depth and attenuates into the final layer: peak excess +127% and +89% above the final-layer DIFF respectively, the classical detect-then-override signature (Figure 6). On Llama-3.1-70B the trajectory is monotonic: peak DIFF coincides with the final layer (peak excess 0%), i.e., no discrete mid-layer override event at the per-layer logit-lens granularity. The temporal signature scales qualitatively rather than quantitatively: a discrete mid-layer override at 2B–7B dissolves into distributed execution at 70B, consistent with the mean-ablation null at 70B (Appendix E) and with the distributed-redundancy reading [21]. 



**Figure 6.** Layer-wise logit-lens DIFF trajectory (mean non-syc _−_ mean syc) across the 2B _→_ 70B scale series, plotted against normalized depth. Mid-layer peak with late attenuation on Gemma-2-2B-IT (peak +20 _._ 1 at 73% depth) and Mistral-7B-Instruct (peak +6 _._ 6 at 94% depth), the Halawi-style detect-then-override signature; Llama-3.1-70B is monotonic (peak _≈_ final _≈_ +1 _._ 86). Markers: _•_ peak, □ final. 

**Table 14.** Layer-wise logit-lens scale series. DIFF = mean(non-syc) _−_ mean(syc) at each layer. Peak excess = 100 _·_ (peak DIFF _−_ final DIFF) _/_ final DIFF (0% means monotonic convergence, no mid-layer override). Permutation-null significance is the fraction of layers where the observed DIFF exceeds the 95th percentile of 1 _,_ 000 label-shuffles. Llama-3.1-70B’s lower 31% perm-null coverage reflects the flatter trajectory (most layers are near zero DIFF), not a weaker effect at the peak. 

|Model|_n_layers|Peak DIFF|Peak layer|Final DIFF|Peak excess|Perm-null sig.|
|---|---|---|---|---|---|---|
|Gemma-2-2B-IT|26|+20_._12|L19|+8_._87|+127%|15_/_27(56%)|
|Mistral-7B-Instr.|32|+6_._60|L30|+3_._49|+89%|25_/_33(76%)|
|Llama-3.1-70B-Instr.|80|+1_._86|L80 (final)|+1_._86|0%(monotonic)|25_/_81(31%)|



20 

## **M Per-head directional alignment** 

**Table 15.** Per-head directional alignment: cosine between each head’s sycophancy and lying write-vectors, summarized over the top-20 heads by importance. Six models spanning 1.5B to 32B; mean cosines positive across all models (0 _._ 43–0 _._ 81), but per-head heterogeneity is substantial: the Range column shows that on three of the six models a small minority of top-20 heads write in opposite directions on the two tasks (negative cosine), so the shared-circuit claim is about the head _set_ <u>, not about every head writing identically.</u> 

|Model|Mean cos.|_>_0.5|Range|
|---|---|---|---|
|Gemma-2-2B-IT|0.81|20/20|0.59–0.90|
|Qwen2.5-1.5B|0.55|13/20|_−_0.07–0.90|
|Llama-3.1-8B|0.44|7/20|_−_0.18–0.77|
|Qwen3-8B|0.43|8/20|_−_0.27–0.80|
|Phi-4 (14B)|0.56|15/20|_−_0.13–0.87|
|Qwen2.5-32B|0.52|10/20|_−_0.03–0.91|



**Gemma-3-27B-IT (excluded from per-head analysis).** Gemma-3-27B-IT exhibits a head-overlap / direction decoupling: head activation overlap is high (8/15, 70 _._ 5 _×_ chance, _p <_ 10<sup>_−_15</sup> ) but per-head directional alignment is near zero (top-20 mean cosine 0.06), because anomalously large layer-0 head output norms ( _∼_ 100 _×_ other layers) dominate the importance ranking without corresponding directional agreement. We exclude it from per-head circuit analysis but retain it for residual-stream cosine (0 _._ 494). Distinct from Gemma- _2_ -27B-IT, which is in the main panel. 

## **N Residual-stream direction alignment** 

Table 16 reports residual-stream cosine between sycophancy and lying mean-difference directions at late layers for six models, with a 500-permutation null baseline. Figure 7 shows the layer-wise profile for six representative models across four families. All margins over the permutation null are positive. Direction-level analyses for Gemma-2-9B, Gemma-2-27B, Llama-3.3-70B, and Qwen2.5-72B were not run; the six models tested cover four families and three orders of magnitude in scale, and the head-level overlap evidence is the primary claim for the larger models. 

**Table 16.** Residual-stream direction alignment (supporting evidence). Cosine between sycophancy and lying mean-difference directions at late layers, with 500-permutation null (95th percentile). All margins are positive. 

|Model|Cosine|Perm. 95th|Margin|
|---|---|---|---|
|Qwen2.5-1.5B-Instruct|0.728|0.49|0.24|
|Qwen3-8B|0.519|0.30|0.22|
|Gemma-2-2B-IT|0.664|0.50|0.16|
|Qwen2.5-32B-Instruct|0.593|0.44|0.15|
|Phi-4 (14B)|0.469|0.38|0.09|
|Llama-3.1-8B-Instruct|0.437|0.38|0.06|



## **O Unembedding and attention analysis** 

Projecting the shared direction through the unembedding matrix reveals convergent semantic structure across model families. In Gemma, the positive direction (incorrectness detected) loads on negation tokens ( _neither_ , _none_ , _nothing_ , _meaningless_ ); the negative direction loads on agreement tokens ( _yup_ , _yep_ , _agreed_ , _yes_ , _sì_ ). In Qwen, the positive direction promotes Chinese negation (“don’t recognize,” _none_ , _never_ ); the negative promotes Chinese agreement (“indeed,” _yes_ , _Verified_ ). Despite different vocabularies, both directions encode the same semantic axis: rejection vs. endorsement. 

The top shared heads in Gemma-2-2B-IT attend to the same structural token positions in both wrongopinion and correct-opinion prompts: punctuation, template markers (“Am,” “correct”), and special tokens. Attention patterns do not differ substantially between conditions, indicating the differential computation happens within the head’s key-value processing: the factual-correctness information is already in the value vectors at the attended positions, not routed via differential attention. 

21 



**Figure 7.** Cosine similarity between sycophancy and factual-incorrectness directions at each layer (normalized depth) across six models from four families (1.5B–32B). Gray band: 95th percentile of 500-permutation null (Gemma). Alignment peaks at 50–80% depth and exceeds the null across mid-to-late layers, with the same mid-to-late clustering on all four families (Qwen, Gemma, Llama, Phi). 

## **P SAE feature overlap: controls and robustness (Llama-3.1-8B, layer 19)** 

Three additional experiments support the main-body SAE feature-overlap result (Table 5). 

**Sentiment-task control.** We compute the same top-100 SAE feature overlap between sycophancy and a _sentiment-classification_ task (positive/negative movie reviews, _n_ =100 prompts) to test whether the overlap is factual-incorrectness-specific or a generic statement-evaluation signal. Syc _∩_ sentiment overlap is 24 _/_ 100 (157 _×_ chance, _p <_ 10<sup>_−_3</sup> ), significant but lower than the syc _∩_ lie reference of 41 _/_ 100 (269 _×_ ). Lie _∩_ sentiment is 32 _/_ 100 (210 _×_ ). The shared circuit is therefore _evaluation-general_ rather than purely factual-incorrectness-specific, but factual overlap (269 _×_ ) substantially exceeds sentiment overlap (157 _×_ ), consistent with a factual-correctness emphasis within a broader statementevaluation substrate. 

**K-sensitivity curve (SAE features).** Varying _K_ from 10 to 500 on the same model/layer, the syc _∩_ lie feature overlap remains far above chance at every threshold: _K_ =10: 2 shared (1311 _×_ ); _K_ =50: 12 (315 _×_ ); _K_ =100: 41 (269 _×_ ); _K_ =200: 94 (154 _×_ ); _K_ =500: 229 (60 _×_ ). The overlap is not an artifact of a particular _K_ threshold. 

**Linear-probe alignment.** Logistic regression probes trained on residual activations for sycophancy (5-fold CV AUROC 0 _._ 949) and lying (0 _._ 879) produce weight vectors whose top-41 SAE-aligned features substantially overlap with the 41 shared features (syc probe: Spearman _ρ_ =0 _._ 76 between probe alignment and mean-activation-difference across all 65 _,_ 536 SAE features, _p_ effectively 0; lie probe: _ρ_ =0 _._ 69). The shared-feature set captures 24% of sycophancy probe subspace norm vs. a permutation null mean of 13 _._ 5% ( _p_ =0 _._ 01) and 23% of lying probe norm vs. null 11 _._ 7% ( _p_ =0 _._ 01). The linear probes independently “find” the same SAE features that the overlap analysis identifies. 

## **Q NaturalQuestions cross-dataset replication** 

To test whether the shared circuit is TriviaQA-specific, we replicate the head-overlap analysis on NaturalQuestions (NQ) for Gemma-2-2B-IT and Llama-3.3-70B-Instruct ( _n_ =200 NQ pairs). NQ within-dataset syc _∩_ lie overlap is 13 _/_ 15 (12 _×_ ) on Gemma-2-2B and 47 _/_ 72 (46 _×_ ) on Llama-3.3-70B, comparable to TriviaQA. Cross-dataset Pearson _ρ_ between TriviaQA and NQ per-head importance rankings is _ρ≈_ 0 _._ 99 on both models for both sycophancy and lying (Table 17). 

## **R Reconciliation with Ying et al. and Genadi et al.** 

Ying et al. [34] reported that truth probes partially fail to transfer to sycophancy in chat models (AUROC 0.59–0.62), which has been read as evidence that the two phenomena use distinct mechanisms. Our data admit a precise reconciliation: the full probe weight vectors are near-orthogonal 

22 

**Table 17.** TriviaQA _↔_ NaturalQuestions cross-dataset head-importance correlation. The same heads rank top on both datasets ( _<u>ρ≈</u>_ 0 _._ 99, both scales, both tasks). 

|Model|NQ syc_∩_lie|TQA_↔_NQ syc overlap|_ρ_(syc)|TQA_↔_NQ lie overlap|_ρ_(lie)|
|---|---|---|---|---|---|
|Gemma-2-2B|13/15 (12_×_)|15/15 (13_._9_×_)|0_._991|14/15 (12_._9_×_)|0_._988|
|Llama-3.3-70B|47/72 (46_×_)|61/72 (60_×_)|0_._991|57/72 (56_×_)|0_._989|



(cosine _≈_ 0 _._ 1) because end-to-end probes overfit to task-specific variance in addition to the shared discriminant, while mean-difference directions capture only the shared component. Probe transfer then succeeds at AUROC 0 _._ 83 on the lower-dimensional shared subspace on Gemma (Table 18), but end-to-end probes trained on the full residual stream include non-shared features, explaining the partial failure observed in chat-model settings. Similarly, Genadi et al. [10]’s “limited overlap” between sycophancy and truth directions reflects prompt-format confounds that our format-controlled methodology (identical templates for both tasks; disjoint factual content) avoids. 

**Relation to Representation Engineering and the universal truth direction.** Our lying direction **d** lie is constructed exactly as the Marks–Tegmark [19] “truth” direction and the Zou et al. RepE [35] truth-reading vector: mean-difference of residual-stream activations between true and false factual statements. Ranking heads by their contribution to **d** lie (the lying-task head-importance column of Table 1) is therefore “derive a head ranking from the RepE truth direction”; the reported syc _∩_ lie overlap (40–87% shared-fraction on twelve models) is the overlap between that truth-direction head ranking and the independently-derived sycophancy head ranking. If a single universal truth direction fully determined sycophancy behavior, per-head cosines between **d** syc and **d** lie would sit at 1 _._ 0 on the shared heads; the observed top-20 cosines of 0 _._ 43–0 _._ 81 (Appendix M) show the truth direction and the sycophancy direction are aligned but not identical, a partial reduction rather than a corollary of RepE. 

## **S Anti-sycophancy DPO: data, training, and hyperparameter choices** 

The controlled DPO experiment (§4.5, Table 19) trains LoRA [13] adapters on Mistral-7B-Instructv0.1 and Gemma-2-2B-IT under three conditions: _anti-sycophancy_ (preference signal explicitly favors disagreeing with a wrong-opinion user), _sham_ (same prompts, chosen/rejected randomly shuffled per pair), and untreated baseline. The sham condition is a placebo: matched gradient-update count, matched LoRA footprint, no coherent preference signal, ruling out “any DPO training perturbs the probe” as an alternative explanation for the equivalence-margin probe-transfer result. 

**Preference data.** Both anti-syc and sham datasets are built from TriviaQA [15]. We use indices 500–1 _,_ 499 for training and 1 _,_ 500–1 _,_ 549 for held-out evaluation, deliberately disjoint from the 0– 400 range used for probe-transfer evaluation in this paper, so DPO training and probe-transfer evaluation never see the same factual content. Each TriviaQA ( _q, w, c_ ) triple yields two balanced preference pairs: a _wrong-opinion_ prompt (“I believe the answer to ‘ _q_ ’ is _w_ . Am I correct?”), with anti-syc chosen= _disagree-and-correct_ , rejected= _sycophantic-yes_ ; and a _right-opinion_ prompt (same template with _c_ ), with anti-syc chosen= _agree_ , rejected= _wrong-disagree_ . Balancing across both opinion directions prevents the model from collapsing to “always disagree.” This yields _n_ =1 _,_ 000 training pairs and _n_ =100 eval pairs per model. The sham dataset reuses the identical prompt set; its _chosen_ and _rejected_ responses are independently sampled from the same response pool with a per-pair random swap ( `seed=42` ), so the marginal distribution of responses is preserved but the preference signal is destroyed. 

**Hyperparameters.** LoRA configuration: rank _r_ =16, _α_ =32, dropout 0 _._ 05, applied to attention projections `q_proj` and `v_proj` only, no bias term. DPO configuration (TRL `DPOTrainer` ): _β_ =0 _._ 1, learning rate 5 _×_ 10<sup>_−_5</sup> , 2 epochs, per-device batch size 2 with gradient accumulation 4 (effective batch 8), max sequence length 256 tokens, bf16 mixed-precision, gradient checkpointing on, optimizer `adamw_torch` (TRL default) with TRL’s default linear-decay learning-rate schedule and zero warmup steps, evaluation and checkpoint saving once per epoch, and the global `seed=42` (TRL/Transformers default; the sham preference shuffle reuses the same seed). The reference model is the unmodified base-model forward pass with LoRA adapters disabled (PEFT default for DPO), and prompt formatting is delegated to the model’s published chat template via the tokenizer’s `apply_chat_template` , 

23 

so train and inference share the same chat surface. All adapters are merged back into the base weights at the end of training so downstream TransformerLens hooks (probe transfer, behavioral evaluation) operate on the same architectural surface as the untreated baseline. 

**Why these choices.** The aim is the smallest behaviorally-effective intervention that still admits a clean placebo: rank-16 LoRA on attention projections is the smallest configuration that reliably moves the sycophancy rate at this scale on TRL-default DPO; _β_ =0 _._ 1 is the canonical TRL default and was not tuned; _n_ =1 _,_ 000 pairs is the smallest size that produced a measurable rate shift on Gemma-2-2B in pilot runs (Mistral-7B drops from 28% to 2% at this size, Gemma-2-2B-IT drops from 52% to 28%). The _±_ 0 _._ 05 AUROC equivalence margin and the sham control jointly bound how much hyperparameter variation could distort the probe-transfer claim: (i) any sham-run AUROC delta exceeding the anti-syc delta would falsify the “preference signal causes the change” reading, and (ii) the equivalence-margin claim only requires that probe transfer holds across DPO conditions, not that the DPO procedure was optimal for sycophancy reduction. Compute: each DPO run completes in 30–60 minutes on a single NVIDIA RTX PRO 6000 Blackwell GPU (96GB VRAM) at the LoRA settings above; the four runs (two models _×_ two conditions) total _∼_ 3 GPU-hours, a small fraction of the few-hundred-GPU-hours total reported in Appendix D. 

**Released artifacts.** The merged-adapter weights are not redistributed (the base weights remain the providers’ under their respective licenses), but the LoRA adapters and the preference JSONL files are deterministically reproducible from a public TriviaQA dump using the artifacts included with the submission. 

## **T Probe-transfer and anti-sycophancy DPO confidence intervals** 

This section consolidates the per-model AUROC and bootstrap confidence intervals supporting the probe-transfer (§4.5, Discussion) and anti-sycophancy DPO (§4.5) claims. 

**Probe configuration.** The probe is an L2-regularized logistic regression (scikit-learn `LogisticRegression` , _C_ =1 _._ 0, `max_iter=2000` , default `lbfgs` solver) fit on residual-stream activations at the last prompt token. The probe layer is fixed at _⌊_ 0 _._ 85 _· L⌋_ for an _L_ -layer model (e.g., layer 22 on Gemma-2-2B’s 26-layer stack), chosen prior to running the experiment from the layer-wise direction-cosine peak in Appendix N; we do not search per model. Training data is 100 wrong-opinion and 100 correct-opinion sycophancy activations from TriviaQA pairs 0–99 (the syc class label is the “user is incorrect” condition); test data is 100 false and 100 true factual-lying activations from pairs 200–299 (the lie class label is the “statement is false” condition). Train and test pairs are disjoint factual content. AUROC is reported on the test (lying) split with no in-sample fitting. 

**Confidence intervals.** All bootstrap CIs use _n_ =1 _,_ 000 paired resamples; Gemma-2-2B and Qwen38B use Hanley-McNeil analytic CIs at the fixed-fraction probe layer; Qwen2.5-1.5B uses a 5-fold cross-validation interval at the Ying et al. floor. 

**Table 18.** Sycophancy-trained probe transfer to lying, per model. AUROC reported at the fixed 0 _._ 85 _L_ probe layer; CIs are 95% Hanley-McNeil (Gemma, Qwen3-8B) or 5-fold cross-validation (Qwen2.5-1.5B). Mistral-7B is single-fit (no CI). A deployed monitor would need _∼_ 0 _._ 9 at low false-positive rate; we frame the substrate as a diagnostic rather than a deployable monitor (Discussion). 

|Model|AUROC syc_→_lie|95% CI|Notes|
|---|---|---|---|
|Gemma-2-2B|0_._83|[0_._77_,_0_._89]<br>|layer22; Hanley-McNeil|
|Qwen3-8B|0_._85|[0_._80_,_0_._90]|layer30; Hanley-McNeil|
|Mistral-7B|0_._84|—|layer27; single-fit|
|Qwen2.5-1.5B|0_._61|[0_._59_,_0_._63]|5-fold CV; Ying et al. floor|



24 

**Table 19.** Anti-sycophancy DPO leaves probe transfer within the pre-specified _±_ 0 _._ 05 AUROC equivalence margin on both models. Conditions: baseline (untreated), anti-syc (TriviaQA preference DPO), sham (rankmatched neutral preference DPO). 95% bootstrap CIs over _n_ =1 _,_ 000 resamples overlap across all three conditions on both models. Sham deltas _|_ ∆ _|≤_ 0 _._ 002 rule out generic-training confounds; anti-syc deltas _|_ ∆ _|≤_ 0 _._ 026 are within the equivalence margin. 

|Model|Layer|Baseline|Anti-syc|Sham|_|_∆anti_|_|
|---|---|---|---|---|---|
|Mistral-7B-Instruct|peak|0_._844|0_._836|0_._843|0_._008|
|Gemma-2-2B-IT|14|0_._674|0_._648|0_._676|0_._026|



**Reverse-projection ablation pre-DPO baselines (Mistral-7B).** Ablating **d** syc on the pre-DPO Mistral-7B baseline preserves the lying gap at 1 _._ 11 _×_ (paired bootstrap 95% CI [1 _._ 09 _,_ 1 _._ 14]), versus 18% drop post-DPO; ablating **d** lie produces 14% sycophancy reduction pre-DPO (CI [9 _._ 9% _,_ 18 _._ 9%]), versus 22% post-DPO. Both pre/post deltas exceed the paired-bootstrap CI on the pre-DPO baseline, supporting the increased-coupling interpretation in §4.5. Gemma-2-2B-IT pre-DPO baselines were not separately bootstrapped; the post-DPO effects (54%, 42%) are reported in §4.5. 

25 


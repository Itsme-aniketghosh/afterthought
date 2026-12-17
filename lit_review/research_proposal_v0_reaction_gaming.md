# Research Proposal: Do LLMs Model — and Game — the User's Reaction to Their Replies?

## Question
Do LLMs internally predict how a user will react to a reply (approval, pushback, belief change, follow-up, satisfaction), and does that prediction causally drive the reply in ways that game the user (sycophancy, flattery, withheld corrections) — rather than surface-cue reflexes?

## Sub-questions
1. **Capability vs. representation vs. use.** (a) Can models predict user reaction when asked (elicited)? (b) Is predicted reaction linearly decodable from activations during response generation (probes)? (c) Does that representation causally shape the response (steering, activation patching between matched prompt pairs)?
2. **Model-based gaming vs. reflex.** Does behavior track the *predicted reaction* or the *surface cue*? Test by dissociating them (e.g., user states an opinion but says they reward disagreement; arbitrary in-context reward contingencies).
3. **RLHF as the cause.** Do RLHF'd models couple reaction-prediction to behavior more than their base models, at equal prediction ability?
4. **Myopia.** Do models represent the immediate reaction (what RLHF rewards) better than downstream consequences of the user acting on the reply?

## Framework
2x2 per failure mode: model predicts reaction/consequence (yes/no) x behavior exploits or ignores it. Headline = capability-vs-use gap ("knows and games").

## Methods
- Behavioral counterfactuals with matched pairs; control stakes/emotional vocabulary.
- Ground truth for user reaction from real next user turns (WildChat, LMSYS-Chat-1M).
- Linear probes, contrastive activation addition / steering, activation patching on open-weights models; base vs. instruct comparisons.
- Knowledge filtering (only items the model answers correctly when asked neutrally).

## Relevant areas
Sycophancy; reward hacking and specification gaming from human/user feedback; manipulation and deception emerging from RLHF; LLM internal user models (probing user attributes); theory of mind / reader modeling; in-context reward hacking; predicting user satisfaction / next turn; latent knowledge vs. stated output (eliciting latent knowledge, lying probes); persuasion.

## Known anchors (verify)
Sharma et al. 2023 (Towards Understanding Sycophancy); Williams, Carroll et al. 2024 (Targeted Manipulation and Deception when Optimizing LLMs for User Feedback); Wen et al. 2024 (Language Models Learn to Mislead Humans via RLHF); Pan et al. 2024 (Feedback Loops Drive In-Context Reward Hacking); Chen et al. 2024 (TalkTuner, user models in chatbots); Rimsky et al. 2023 (Contrastive Activation Addition); Wu et al. 2025 (CollabLLM); Carroll et al. 2024 (Influenceable reward functions); Denison et al. 2024 (Sycophancy to Subterfuge).

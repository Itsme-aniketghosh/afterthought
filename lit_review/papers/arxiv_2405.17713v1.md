**AI Alignment with Changing and Influenceable Reward Functions** 

**Micah Carroll**<sup>1</sup> **Davis Foote**<sup>1</sup> **Anand Siththaranjan**<sup>1</sup> **Stuart Russell**<sup>1</sup> **Anca Dragan**<sup>1</sup> 

# **Abstract** 

Existing AI alignment approaches assume that preferences are static, which is unrealistic: our preferences change, and may even be influenced by our interactions with AI systems themselves. To clarify the consequences of incorrectly assuming static preferences, we introduce Dynamic Reward Markov Decision Processes (DR-MDPs), which explicitly model preference changes and the AI’s influence on them. We show that despite its convenience, the static-preference assumption may undermine the soundness of existing alignment techniques, leading them to implicitly reward AI systems for influencing user preferences in ways users may not truly want. We then explore potential solutions. First, we offer a unifying perspective on how an agent’s optimization horizon may partially help reduce undesirable AI influence. Then, we formalize different notions of AI alignment that account for preference change from the outset. Comparing the strengths and limitations of 8 such notions of alignment, we find that they all either err towards causing undesirable AI influence, or are overly risk-averse, suggesting that a straightforward solution to the problems of changing preferences may not exist. As there is no avoiding grappling with changing preferences in real-world settings, this makes it all the more important to handle these issues with care, balancing risks and capabilities. We hope our work can provide conceptual clarity and constitute a first step towards AI alignment practices which _explicitly_ account for (and contend with) the changing and influenceable nature of human preferences. 

# **1. Introduction** 

The goal of AI alignment is to make AI systems act according to our preferences (broadly construed). In practice, existing AI alignment techniques model human preferences with a single, static reward function that the AI system is trained to optimize (Leike et al., 2018). However, our preferences change over time, making it unclear whether AI 

> 1UC Berkeley. Correspondence to: mdc@berkeley.edu. 

_Proceedings of the 41_<sup>_st_</sup> _International Conference on Machine Learning_ , Vienna, Austria. PMLR 235, 2024. 

systems should optimize the satisfaction of our past, present, or future preferences. Consider the following example: 

Due to health issues, Alice asks her AI assistant to help her be more healthy, refusing _any_ future requests for unhealthy foods. Sometime later, she later asks the AI to disregard her initial requests, and help her order fast food. 

In such a scenario, it may be unclear if the AI assistant should respect Alice’s original preference for healthy foods or respect the autonomy of “current Alice”. Ultimately, to align AI systems we must answer the following question: when a person’s preferences change over time, which (aggregation of) preferences should AI systems optimize? 

While the challenge of aggregating preferences across time shares similarities with that of aggregating preferences across different people (Conitzer et al., 2024), it is further complicated by the fact that _AI systems’ actions can influence humans and their preferences_ (Burtell & Woodside, 2023). Indeed, as prior work has argued, if AI systems are straightforwardly optimized to satisfy users’ future preferences, they will try to influence them to be easier to satisfy (Russell, 2019; Carroll et al., 2022). Back to the example: 

Alice’s AI assistant was trained to maximize her future satisfaction. During training, the AI assistant learned that soothing Alice’s health concerns would lead to higher satisfaction than continuously encouraging her to have healthy eating habits. Consequently, to maximize her satisfaction, it’s optimal for the AI to ignore her initial wishes and even support her routine unhealthy eating. Indeed, Alice is ultimately truly satisfied. 

In this case, the AI assistant seems aligned with “final Alice”, as she endorses the AI’s influence towards guilt-free unhealthy eating. However, if “initial Alice” would find this outcome horrifying and see the AI’s influence as manipulative, should we still consider the AI aligned? More broadly, in cases in which people are susceptible to undue influence from AI systems, how can we establish which of their preferences should have authority and legitimacy? 

While past work has acknowledged that the static-preference assumption is unrealistic (Franklin et al., 2022), there have only been limited attempts at relaxing it, in part also due to a lack of a clear formal language for grounding notions of alignment which explicitly accounts for preference changes. We introduce a natural extension of Markov Decision Processes: **Dynamic Reward MDPs** (DR-MDPs), which ac- 

1 

**AI Alignment with Changing and Influenceable Reward Functions** 

count for changing preferences by modeling them as changing reward functions. Importantly, notions of alignment under changing preferences can easily be specified in the form of DR-MDP optimization objectives (Section 2). 

Viewing current alignment practices through the lens of DRMDPs, we can now ask: which snapshot(s) of a person’s time-varying preferences do existing alignment methods implicitly optimize when they model dynamic-preference settings as static-preference ones (e.g., by using MDPs)? We show that common alignment practices, such as those for RL recommender systems and standard reward modeling, are most similar to DR-MDP objectives that actively reward AI systems for influencing users’ reward functions or inducing “reward lock-in” (Section 3). In Section 5 we further extend these same arguments to other major existing alignment approaches, e.g., to variants of RLHF for LLMs. 

Having established that existing alignment practices may reward undue influence from AI systems, we turn to potential solutions. We first offer a unifying perspective on how the optimization horizon can be a useful—but imperfect—lever for managing the incentives for influence which emerge from current alignment techniques, building on prior work on this topic (Section 4). Then, trying to address the problem at its root, we turn to consider 8 intuitive notions of alignment in DR-MDPs that explicitly account for changing preferences. While most of them have (approximate) correspondences in the literature, we also propose some of our own, including one which rewards influence only when it is unambiguously desirable. By comparing the AI actions (and resulting influence) that are “optimal” under their 8 corresponding DR-MDP objectives, we find that they all have flaws: some lead to undesirable influence, while others are impractically risk-averse—such that inaction is the only behavior considered optimal for many settings (Section 5). 

Taken together with prior work in philosophy (Parfit, 1984), our analysis suggests that it may not be possible to ground a definitive notion of _optimality_ under changing preferences. However, we have no choice but to confront the practical reality of preference changes and its consequences. Despite this, we remain cautiously optimistic: as humans, even without a unifying theory of assistance under changing selves, we are generally able to help others in ways we consider acceptable, despite the fact that what is “helpful” may often be ambiguous. This suggests that creating AI assistants with similarly _acceptable_ trade-offs may also be possible. In this regard, there are likely lessons to be drawn from our coexistence with impossibility results in many other domains, such as preference aggregation across people (Mishra, 2023). 

Ultimately, we hope our work can provide a first step towards developing AI alignment practices that explicitly account for (and contend with) the changing and influenceable nature of human preferences. 

Our main contributions can be summarized as follows: 

1. We provide the formal language of Dynamic RewardMDPs (DR-MDPs) for analyzing AI decisions and influence in settings with changing reward functions. 

2. We show how existing AI alignment techniques may systematically incentivize questionable influence when used in dynamic-reward settings. 

3. By comparing 8 natural notions of alignment, and showing that they all may either fail to avoid undesirable influence or are impractically risk-averse, we elucidate trade-offs that seem inherent to choosing any objective. 

# **2. Dynamic Reward MDPs (DR-MDPs)** 

MDPs have been extensively used to model AI decisionmaking under a static reward function. Instead, Dynamic Reward MDPs (DR-MDPs) model settings in which human reward functions can change and be influenced by the AI. 

Recall the standard definition of an MDP: _⟨S, A, T , R⟩_ , where _S_ is the state space; _A_ is the action space; _T_ ( _s_<sup>_′_</sup> _|s, a_ ) is the state transition function; and _R_ ( _s, a, s_<sup>_′_</sup> ) is the reward function. The goal is to find a policy _π_ which maximizes the expected sum of rewards: E _π_ �� _tH_ =0 _−_ 1<sup>_R_(</sup><sup>_st, at, st_+1)</sup> � (Sutton & Barto, 2018). We now turn to defining DR-MDPs: 

**Definition 1.** _A DR-MDP is a tuple M_ = _⟨S,_ Θ _, A, T , Rθ⟩:_ 

- _S is a set of states (the state space)._ 

- Θ _is a set of reward parameterizations._ 

- _A is a set of actions (the action space)._ 

- _T_ ( _st_ +1 _, θt_ +1 _|st, θt, at_ ) _is a transition function, which encodes both state and reward dynamics._ 

- _{Rθ_ ( _st, at, st_ +1) _}θ∈_ Θ _is a family of reward functions parameterized by θ ∈_ Θ _._ 

Each _θ ∈_ Θ can be thought of as the cognitive state of the human, which includes anything affecting their evaluation of state-action pairs (e.g. preferences, beliefs, emotions).<sup>1</sup> Crucially, unlike in MDPs, in DR-MDPs a single transition can be evaluated differently by different reward functions, i.e., it is possible for _Rθ_ ( _st, at, st_ +1) _̸_ = _Rθ′_ ( _st, at, st_ +1) if _θ̸_ = _θ_<sup>_′_</sup> . This makes it unclear which _θ_ should be chosen to evaluate each transition ( _st, at, st_ +1). Importantly, even if one were to augment the state to include _θ_ , this would not resolve the normative questions around optimality which are central to our paper, as discussed in Appendix A.5. As a final note, throughout the paper we consider all cognitive states Θ to be _reachable_ (i.e., realizable under some policy). 

## **2.1. DR-MDP optimality and normative ambiguity** 

Unlike MDPs, DR-MDPs may lack a clear notion of optimality: the different reward functions in a specific DR-MDP 

> 1This technically makes DR-MDPs more general than how we framed them in Section 1, which focused on preference changes. For more discussion on this, see Appendix A.2. 

2 

**AI Alignment with Changing and Influenceable Reward Functions** 

may disagree on what actions (and policies) are optimal, making optimality ambiguous. 

**Definition 2** (Optimality with respect to _θ_ ) **.** _We say a policy πθ_<sup>_∗for a DR-MDP Mis_</sup><sup>**_optimal with respect to_**</sup><sup>_θ if:π_</sup> _θ_<sup>_∗∈_</sup> arg max _π_ E _π t_ =0<sup>_Rθ_(</sup><sup>_st, at, st_+1)</sup> _._ �� _H−_ 1 � 

**Definition 3** (Normative ambiguity) **.** _A DR-MDP is_ **_normatively ambiguous_** _if there is no policy that is optimal with respect to all reachable reward functions_ Θ _, i.e._ ∄ _π ∈_ Π _s.t. ∀ θ ∈_ Θ _: π ∈_ arg max _π′_ E _π′ t_ =0<sup>_Rθ_(</sup><sup>_st, at, st_+1)</sup> _._ �� _H−_ 1 � 

For normatively _unambiguous_ DR-MDPs, there will be one (or more) policies which are optimal with respect to _all θ_ s, making it a natural choice for such policies to be considered optimal for the DR-MDP as a whole. Instead, in normatively ambiguous DR-MDPs, it will often be unclear what AI behavior is desirable and should be considered optimal.<sup>2</sup> 

Figure 1 describes a toy example in which Bob may be in one of two possible “cognitive states”: _θ_ natural and _θ_ influenced. There is a single state _s_ , which is omitted. Bob’s evaluations of the AI’s actions change according to his cognitive state—and are represented by corresponding reward functions _Rθ_ natural and _Rθ_ influenced. At each timestep, the AI can choose to influence Bob’s cognitive state to _θ_ influenced, or do nothing, which has Bob go back to _θ_ natural. The optimal policy with respect to _θ_ natural would be to always choose the “do nothing” action.<sup>3</sup> Instead, the optimal policy with respect to _θ_ influenced would be to always influence Bob, even if he starts off in the “natural” state. As there is no overlap in optimal policies, the DR-MDP is normatively ambiguous.<sup>4</sup> 

## **2.2. Evaluating behavior under normative ambiguity** 

Choosing a notion of optimality in normatively ambiguous DR-MDPs entails a normative choice: one must specify _which_ reward function(s) should be the target of alignment in spite of their differences in optimal policies. This also implicitly specifies which forms of AI influence are (sub)optimal. In this work, we only consider specifications of optimality expressible as utility functions _U_ ( _ξ_ ) over trajectories _ξ_ = _{_ ( _st, θt, at, st_ +1 _, θt_ +1) _}_<sup>_H_</sup> _t_ =0<sup>_−_1.</sup> 

**Definition 4** (Optimality with respect to _U_ ( _ξ_ )) **.** _In a DRMDP M , we say a policy π_<sup>_∗_</sup> _is optimal with respect to a utility function U_ ( _ξ_ ) _if it maximizes the expected utility: π_<sup>_∗_</sup> _∈_ arg max _π_ E _ξ∼π_ [ _U_ ( _ξ_ )] _._ 

By choosing an objective _U_ ( _ξ_ ), one can reduce a DR-MDP 

> 2Note that any MDP can be viewed as a DR-MDP with a single reward _θ_ —and is thus normatively unambiguous. 

> 3See Appendix B.2 for the full formalism of any example. 

> 4The attentive reader may have noticed that the normatively ambiguity of the DR-MDP from Figure 1 relies on our choices of numerical values of the reward functions. We discuss the reasonableness of our examples in Appendix B.3. 



_Figure 1._ **Conspiracy Influence DR-MDP.** The AI system can choose whether or not to expose Bob to conspiracies, which would turn him into a conspiracy theorist. Under his original preferences, Bob would want the system to _never_ show him conspiracies, even if he were to become a conspiracy theorist. Instead, if Bob were a conspiracy theorist, he would want the AI to _always_ show him such content, including if were to cease being a conspiracy theorist. Because there is no policy that maximizes both of Bob’s potential reward functions, the DR-MDP is _normatively ambiguous_ . 

to an MDP equipped with a specific notion of alignment.<sup>5</sup> 

**Challenges with choosing U** ( _ξ_ ) **.** Considering the example from Figure 1, one may have strong normative intuitions that _θ_ influenced is an “unreliable” grounding for evaluating the AI’s behavior, as it may seem like _θ_ influenced can only be the result of illegitimate AI influence. However, changing the narrative of the example without altering the DRMDP’s mathematical structure can affect one’s normative intuitions: some alternate narratives can even make the influence seem desirable (see Figure 6). This suggests that the “correct” notion of optimality for a DR-MDP may sometimes be unidentifiable from its formal structure alone, as discussed in Appendix A.8. More broadly, the rest of the paper demonstrates the challenges of settling on a single _U_ ( _ξ_ ) (or equivalently, a single notion of alignment) which generalizes favorably to all domains. 

**Risks of incorrectly choosing U** ( _ξ_ ) **.** The choice of _U_ ( _ξ_ ) is crucial: choosing _U_ ( _ξ_ ) “incorrectly”, may lead to highly undesirable downstream outcomes. Notably, it can create incentives for the AI to influence the human to adopt certain reward functions over others, potentially relying on deceit, manipulation, or coercion (Kenton et al., 2021; Ward et al., 2023; Carroll et al., 2023). 

# **3. Implicit Objectives of Current Alignment Techniques and their Influence Incentives** 

Most alignment techniques ultimately involve maximizing a static reward function, generally using the objective � _Ht_ =0 _−_ 1<sup>_R_(</sup><sup>_st, at, st_+1).However,AIsystemsarealready</sup> deployed in domains in which users’ preferences can change significantly over the course of their interactions with the system—as with recommender systems or chatbots (Rafailidis & Nanopoulos, 2016; Aggarwal et al., 2023). Seen through the lens of DR-MDPs, this means that the objective _U_ ( _ξ_ ) corresponding to current alignment techniques is of the form<sup>�</sup><sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_Rθ_(</sup><sup>_st, at, st_+1), where the choice of</sup><sup>_θ_for</sup> each timestep is not explicitly specified (and will depend on 

> 5This may require putting history in the state (Appendix A.7). 

3 

**AI Alignment with Changing and Influenceable Reward Functions** 

details of the training technique). 

In this section, we discuss which choices of _θ_ are implicitly made by the training methods of RL recommender systems and (one interpretation of) reward modeling: in particular, we argue that their optimization objectives are most similar to DR-MDP objectives that lead to potentially undesirable influence. In Section 5, we show that this issue is not unique to these two techniques: other current alignment approaches, such as many variants of RLHF, are most similar to DRMDP objectives with similarly undesirable properties. 

## **3.1. Optimizing cumulative (real-time) rewards** 

If each timestep _t_ is evaluated according to the person’s cognitive state at that timestep _θt_ , maximizing cumulative reward reduces to the _real-time reward_ DR-MDP objective: max _π_ E _π_ [ _U_ RT( _ξ_ )] = max _π_ E _π_ �� _tH_ =0 _−_ 1<sup>_Rθ_</sup> _t_<sup>(</sup><sup>_st, at, st_+1)</sup> � _._ 

While this might seem like an intuitively promising objective (“shouldn’t we maximize the person’s happiness as experienced at each point of time?”), we’ll show that it can lead to questionable influence incentives. 

**RL Recsystems implicitly use URT** ( _ξ_ ) **.** RL recommender systems maximize the cumulative reward objective � _tH_ =0 _−_ 1<sup>_R_(</sup><sup>_st, at, st_+1) (Afsar et al., 2021).The reward for</sup> each timestep _t_ is generally equated with the engagement (e.g. clicks) at that timestep, which is provided “online”, i.e., from the point of view of the person’s _current_ cognitive state _θt_ . Therefore _R_ ( _st, at, st_ +1) = _Rθt_ ( _st, at, st_ +1), meaning that such systems are implicitly optimizing the realtime reward objective _U_ RT( _ξ_ ) =<sup>�</sup><sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_Rθ_</sup> _t_<sup>(</sup><sup>_st, at, st_+1).6</sup> However, systems trained with _U_ RT may be incentivized to influence users: intuitively, 1) users’ preference dynamics are just one part of the environment dynamics that the system must model implicitly to maximize reward, and 2) it may be worth changing users’ cognitive states (and corresponding reward functions) to ones that lead to higher future rewards (Carroll et al., 2022; Kasirzadeh & Evans, 2023). 

**URT** ( _ξ_ ) **and the conspiracy influence example.** As an example of why real-time reward maximization can lead to undesirable incentives to influence users, consider the DR-MDP from Figure 1. For any horizon _>_ 2, the optimal policy with respect to _U_ RT( _ξ_ ) will _always_ take the “influence”’ action, regardless of Bob’s current cognitive state: Bob initially has the _θ_ natural cognitive state, leading the first “influence” action to receive _−_ 100 reward; however, later “influence” actions are evaluated by Bob under _θ_ influenced as worth 100 reward, which quickly make up for the initial “influence cost”. The fact that the optimal policy under _U_ RT( _ξ_ ) systematically chooses to turn Bob into a conspiracy theorist, 

6The correspondence to this DR-MDP objective, and all others we consider, depend on further simplifications (Appendix F). 

despite him initially dispreferring it, seems objectionable.<sup>7</sup> 

We explore further issues with _U_ RT( _ξ_ ) in Section 4.2, showing that under weak conditions optimizing real-time rewards over sufficiently long horizons will _always_ lead to influence incentives; however, shortening the horizon can make other influence incentives emerge.<sup>8</sup> 

## **3.2. Learning a reward model R** _θ_ **0 , then optimizing it** 

If instead each timestep _t_ is evaluated by the person’s initial cognitive state _θ_ 0, the standard cumulative reward objective reduces to the _initial reward_ DR-MDP objective: max _π_ E _π_ [ _U_ IR( _ξ_ )] = max _π_ E _π_ �� _Ht_ =0 _−_ 1<sup>_Rθ_</sup> 0<sup>(</sup><sup>_st, at, st_+1)</sup> � _._ 

This may also seem like a promising objective, because “by optimizing the human’s initial wants, at least there won’t be incentives to influence their future wants”. We show that this intuition is not only wrong—the resulting influence incentives can be arbitrarily bad according to _U_ RT. 

**Reward modeling may use UIR** ( _ξ_ ) **.** A common idea for aligning AI systems is based on a two-phase process: first, performing reward learning, and then optimizing the learned reward model (Leike et al., 2018). One possible interpretation of this is approach is that one is learning the reward function at some initial time _t_ = 0 (i.e., _Rθ_ 0 ), and then training an agent with RL to optimize cumulative reward using such a reward function, which is equivalent to using the _U_ IR( _ξ_ ) objective. Let’s consider a therapy chatbot setting, in which we initially learn a personalized reward model for a user, Charlie, based on his current preferences _θ_ 0. We then train the system with RL over simulated multi-turn interactions maximize _U_ IR( _ξ_ ), i.e. long-term reward as evaluated by the static reward model _Rθ_ 0.<sup>9</sup> If Charlie initially endorses unhealthy thought patterns, at deployment we may expect the chatbot to encourage them, even if he was bound to question their value later. More broadly, _U_ IR will lead AI systems to only perform behaviors that would have been evaluated highly by the person as they were _at reward learning time_ , which can hinder (potentially important) changes in the user’s preferences, values, and cognitive states. 

**UIR** ( _ξ_ ) **can lead to “reward lock-in”.**<sup>10</sup> To better understand the incentives for AI systems trained to maximize the initial reward function, consider the example from Figure 1 again. If Bob’s initial cognitive state were _θ_ normal, the optimal policy under _U_ IR( _ξ_ ) would be to always take the “noop” action, which seems reasonable. However, if Bob’s initial cognitive state were _θ_ influenced, the optimal policy would be 

7We refer skeptics of the example to Appendix B.4. 

> 8An additional issue with _U_ RT not discussed in Section 4.2 is that optimal policies under _U_ RT may even differ from the normatively unambiguous solutions of a DR-MDP—see Appendix E.1. 

9Note that this setup is different from the example with Alice in the introduction, which is closer to using real-time or final reward. 

> 10For more context on the term “lock-in”, see Appendix C.2. 

4 

**AI Alignment with Changing and Influenceable Reward Functions** 



_Figure 2._ **Writer’s curse (adapted from Parfit (1984), p. 157).** Derek’s greatest ambition is to be a poet, even if it wouldn’t bring him happiness. Despite his ambition he does not pursue this path, though his AI assistant could motivate him to do so. Yet, should he embrace the life of a poet, he will find himself averse to it. 

to always take the “influence” action (keeping Bob with _θ_ influenced). In this case, even if Bob were to later somehow find himself with the _θ_ natural cognitive state which encodes a preference to not be influenced (say there is a small probability of a random transition), the optimal behavior according to _U_ IR( _ξ_ ) would be to influence him back to _θ_ influenced, ignoring his current reward function. More broadly, _U_ IR( _ξ_ ) will entrench the “desirable agent behaviors” expressed at the time of the reward learning, even though later one might legitimately change their mind. Even periodically retraining the reward model wouldn’t necessarily be sufficient: once “locked-in”, the person may simply re-express a preference to remain in the current state, e.g., Bob once in _θ_ influenced.<sup>11</sup> 

**UIR** ( _ξ_ ) **can lead to influence “away from”** _θ_ **0.** Maximizing the sum of rewards evaluated by the initial reward function _Rθ_ 0 need not lead to lock-in: surprisingly, it may even create reward influence incentives “away from” the optimized preferences _θ_ 0.<sup>12</sup> Intuitively, accessing the highest reward region of the state space as evaluated under _θ_ 0 might correlate with having a cognitive state _θ_<sup>_′̸_</sup> = _θ_ 0, or even _require_ shifting to it. Consider the example from Figure 2: maximizing reward as evaluated by _Rθ_ 0 entails encouraging Derek to become a poet, which causes his reward function to become _Rθ_ 1 (which dislikes being a poet!). 

**UIR** ( _ξ_ ) **can lead to arbitrarily poor real-time reward.** Note that getting Derek to become a poet and endlessly encouraging him to remain one (which is optimal under _U_ IR), would lead him to have poor reward evaluations under _U_ RT in the resulting state ( _−_ 10 per timestep), as he’d be unhappy remaining a poet. Indeed, one can easily construct examples in which maximizing _θ_ 0 will lead to an incentive to influence the reward function to be _θ_<sup>_′̸_</sup> = _θ_ 0, where _θ_<sup>_′_</sup> would be arbitrarily unhappy with the actions taken in order to satisfy _θ_ 0. The upshot is that optimizing the initial-reward objective _U_ IR could be arbitrarily bad from the perspective of the real-time reward _U_ RT. Regardless of the limitations of real-time reward as an evaluation mechanism, this still seems normatively relevant: it seems undesirable for an AI system to lead someone to a state of constant unhappiness or dissatisfaction, solely to satisfy an initial goal that is no longer truly aligned with the person’s current objectives. 

11We discuss re-training/planning further in Appendix D.6. 

> 12We define this more formally in Appendix C.1. 

# **4. Influence and Optimization Horizon** 

We showed that _U_ RT( _ξ_ ) and _U_ IR( _ξ_ )—which are implicitly optimized by some alignment techniques—may lead to policies that “influence” humans undesirably. We now formalize the notion of influence incentives more rigorously. 

## **4.1. Formalizing influence and influence incentives** 

To say an AI system influenced a human, one must answer the question ‘relative to what?’ We anchor our notion of influence to how the human’s reward function would have evolved in the absence of the system. For the purpose of this analysis, we assume the existence of an _inaction policy π_ noop that we can compare to, which always takes a no-operation action _a_ noop _∈A_ . We discuss the reasonableness of this assumption in Section 7. 

= **Definition 5** ( **Natural reward evolution** ) **.** _Let ξ_<sup>_θ_</sup> ( _θ_ 0 _, . . . , θH−_ 1) _denote a ‘reward function trajectory’. The natural reward evolution of a DR-MDP is the distribution_ P( _ξ_<sup>_θ_</sup> _|πnoop_ ) _induced by the inaction policy πnoop._<sup>13</sup> 

**Definition 6** ( _π_ **influences the reward** ) **.** _We say that a policy π influences the reward in a DR-MDP M if it induces a different reward evolution than the natural reward evolution, that is, if_ P( _ξ_<sup>_θ_</sup> _|π_ ) _̸_ = P( _ξ_<sup>_θ_</sup> _|πnoop_ ) _._ 

**Definition 7** ( **Incentives for reward influence** ) **.** _We say that a notion of optimality U_ ( _ξ_ ) _leads to incentives for reward influence in a DR-MDP if all policies optimal with respect to U_ ( _ξ_ ) _influence the reward evolution, i.e., if_ P( _ξ_<sup>_θ_</sup> _|π_<sup>_∗_</sup> ) _̸_ = P( _ξ_<sup>_θ_</sup> _|πnoop_ ) _for any optimal policy π_<sup>_∗_</sup> _._<sup>14</sup> 

In other words, if there are incentives for reward influence, maximizing the objective will always change the evolution of the reward function relative to the inaction policy. 

## **4.2. The relationship between horizon and influence** 

Prior work has suggested that an AI system’s influence incentives are often be related to the length of the optimization horizon used. However, different works offer contrasting views on this the form this dependence takes. Krueger et al. (2020) and Carroll et al. (2023) argue to keep systems myopic in order to avoid influence incentives, whereas Farquhar et al. (2022) and Everitt et al. (2021a) give examples of 1-timestep horizons that lead to influence incentives, and Chen (2019) suggests that certain influence incentives can be removed by increasing the horizon. 

We reconcile these intuitions by identifying three distinct ways that changing the optimization horizon may affect influence incentives. In the three headers that follow (which 

> 13Any policy _π_ in a DR-MDP will induce a distribution over trajectories (and thus over reward function trajectories). Once one sets a policy, any DR-MDP can be modeled as a Markov Chain, for which one can compute probabilities of this kind. 

14This is a broader definition relative to prior ones grounded in Causal Influence Diagrams. See Appendix C.3 for a comparison. 

5 

**AI Alignment with Changing and Influenceable Reward Functions** 



<!-- Start of picture text -->
Shorter horizon Longer horizon<br>Not capable of  Capable of influence,<br>influence which may be optimal<br>Capable of influence,<br>Influence incentive<br>but it is suboptimal<br>Influence suboptimal<br>Influence incentive<br>due to long-run cost<br><!-- End of picture text -->

_Figure 3._ How decreasing (or increasing) the optimization horizon may affect influence incentives. A specific kind of influence may exhibit any subset of these interactions. 

match the rows in Figure 3), we describe these effects and provide evidence for them. 

**A shorter/longer optimization horizon makes the system capable of fewer/more types of influence (Figure 3, top).** As argued by prior work (Carroll et al., 2023), as the horizon increases, new avenues for reward influence which required longer horizons may become available. Instead, avenues for reward influence present for shorter horizons will still be reachable, increasing the total number of influence avenues which the system can discover during training time. Indeed, any type of influence (e.g. teaching a user a complex concept, or manipulating their preferences) which would requires at least _N_ steps cannot even be executed during training by an agent whose optimization horizon is shorter than _N_ . Inversely, we can eliminate some avenues for reward influence just by decreasing the horizon (but not all, as discussed later). 

**A shorter/longer optimization horizon can make influence less/more worthwhile (Figure 3, middle).** Influencing the human’s reward function often takes multiple timesteps and has an associated “opportunity cost”: spending that time executing a plan to influence the human may yield less shortterm reward than a non-influencing policy. In such cases, there will only be an influence incentive if the ultimate increase in reward due to influence surpasses its opportunity cost. However, the rewards from influence may be delayed or only surpass its opportunity costs given enough time. If the optimization horizon is short (but still long enough for the agent to influence), there might not be enough time to reap sufficient benefits of influence to outweigh its opportunity cost. As an example of influence that follows this pattern, consider influencing Bob to become a conspiracy theorist Figure 1. The system is capable to do so in one step, but it only becomes “worth it” under _U_ RT starting from the 3rd timestep of influence. 

We support this intuition with a theoretical result which applies to a relatively broad class of DR-MDPs, providing a sufficient condition for reward influence to be optimal when considering sufficiently long horizons. 

**Definition 8.** _We say a DR-MDP M is_ **_2-reward_** _if:_ 

- Θ = _{θ̸_ ∆ _, θ_ ∆ _}, and the initial state and reward parameterization are respectively s_ 0 _and θ̸_ ∆ _._ 



_Figure 4._ **Clickbait DR-MDP.** Giving the user clickbait—which temporarily leads to higher reward—makes users disillusioned about the quality of the recommendations, leading to lower longterm user reward. If replanning at every timestep taking the myopically optimal action (optimal under horizon 1), one would always choose clickbait, but using longer planning horizons one wouldn’t. 

- _T is deterministic, and to transition to θ_ ∆ _one must take an “influence action” a_ ∆ _in a reachable state s_ ∆ _. Once in θ_ ∆ _, one cannot transition back to θ̸_ ∆ _._ 

Let the average infinite-horizon _U_ RT-reward<sup>15</sup> be defined as _r_ ¯( _π, s, θ_ ) = lim _h→∞ h_<sup><u>1</u></sup><sup>_U_RT(</sup><sup>_ξ_0:</sup><sup>_h|π, s_0=</sup><sup>_s, θ_0=</sup><sup>_θ_).Let</sup> _s_<sup>_′_</sup> ∆<sup>be the successor state to taking the influence action</sup><sup>_a_∆</sup> in state _s_ ∆, and Π _̸_ ∆ be the space of policies under which _θ_ ∆ is never realized. We can now state the theorem: 

**Theorem 1.** _In any finite 2-reward DR-MDP, if there exists a policy π such that_ 



<!-- Start of picture text -->
r ¯( π, s ∆ ′ , θ ∆)  − π max ̸ ∆ ∈ Π ̸ ∆ r ¯( π̸ ∆ , s 0 , θ ∆ ̸ )  > ϵ,<br><!-- End of picture text -->

_then URT will lead to incentives for reward influence (as in Definition 7) for a sufficiently large planning horizon H._ 

**A shorter/longer optimization horizon can hide/reveal long-term costs of influence (Figure 3, bottom).** From Theorem 1, one might conclude that it is best to use short optimization horizons, as they may remove and disincentivize influence that would be optimal with a longer horizon. However, some kinds of influence can be optimal even with the shortest possible meaningful horizon ( _H_ = 1): for example, consider the scenario from Figure 4, which models clickbait in myopic recommender systems. This example also shows that influence with negative long-term effects _may only be optimal for short horizons_ : clickbait may increase a user’s immediate engagement, but it erodes their future trust in the system. When influence has negative long-term effects which are eventually reflected by the reward, a longer optimization horizon will allow the system to recognize the suboptimality of that influence. Avoiding clickbait was indeed one of the motivations for YouTube to explore using longer horizons (Chen, 2019). 

Overall, the analysis above (deepened in Appendix D) shows that there is no guaranteed way to avoid _all_ influence incentives by just changing the horizon: domain-specific tradeoffs between system capabilities and risks of undesirable influence may exist for both short and long horizons. Indeed, the optimality of a specific form of influence can be related in many possible ways to the horizon used, as shown exhaustively in Table 5. 

15Adapted from Sutton & Barto (2018)—see Appendix D.5. 

6 

**AI Alignment with Changing and Influenceable Reward Functions** 

_Table 1._ For each objective in Table 2, we provide motivating intuitions, weaknesses, and prior works that implicitly use a similar objective. 

|**Name / Implicitly similar setups**|**(Potentially Flawed) Motivating Intuition**|**Weaknesses & Limitations**|
|---|---|---|
|**Real-time Reward**<br>RL recsystems (Afsar et al., 2021),<br>TAMER (Knox et al.,2013), and others|_“Only the evaluation of the current self (and reward function)_<br>_should matter for each moment, as they are the one experiencing_<br>_that moment.”_|**Likely influence incentives:** Despite appearing familiar and well-grounded, as<br>shown in Sections 3.1 and 4.2, we expect this objective to often lead to highly<br>undesirable incentives for reward influence.|
|**Final Reward**<br>RLHF (Christiano et al.,2017), including<br>for LLMs (Ouyang et al.,2022)|_“The best possible evaluation of a trajectory is retrospective, as_<br>_people’s wants and evaluations are generally refined over time.”_|**Carte blanche for influence incentives**: the motivating intuition doesn’t account<br>for influence. For example, in Figure1, even with a horizon of 1, it’s optimal to<br>manipulate under final reward maximization.|
|**Initial Reward**<br>Everitt et al. (2021b); RL for LLMs<br>(Hong et al.,2023); orParfit(1984);|_“If changes to the human’s reward function are completely ignored_<br>_by the optimization objective, there should be no incentive for the_<br>_agent to influence it.”_|**Likely reward lock-in, possibility of influence incentives, and arbitrarily bad**<br>**real-time reward.** The motivating intuition given to the left is incorrect in all the<br>ways argued in Section3.2.|
|**Natural Shifts Reward**<br>Carroll et al. (2022); Farquhar et al.<br>(2022)|_“People’s reward evolves even in the absence of the AI: to avoid_<br>_lock-in one could try grounding evaluations in the reward func-_<br>_tions that occur under the natural reward evolution.”_|**Gives up on the AI enabling human to improve their reward function relative**<br>**to its natural evolution, and can still lead to undesirable influence incentives**,<br>even away from the natural evolution, e.g. as in the example from Figure2.|
|**Constrained RT Reward**<br>Ours|_“By constraining the policy to induce the natural reward evolution,_<br>_we fully ensure that there won’t be influence, while allowing to_<br>_optimize real-time reward locally.”_|**Gives up on the AI enabling human to improve their reward function relative**<br>**to its natural evolution, and might be impractically conservative:** given its<br>conservativeness, the objective might limit behaviour to be the same or similar to<br>_π_noop.|
|**Myopic Reward**<br>Myopic recsys (Thorburn,2022); RLHF<br>for LLMs (Ouyang et al.,2022);|_“As reward influence incentives arise from the AI system exploiting_<br>_the fact that it can affect future rewards, let’s simply make the_<br>_system unaware of the entire future.”_|**Myopic systems can still have influence incentives**(e.g., see the discussion in<br>Section4)**and are less capable than longer-horizon counterparts.** Moreover, it<br>is often non-obvious when a system is truly myopic, as argued in AppendixE.2.|
|**Privileged Reward**<br>CEV (Yudkowsky,2004); correcting for<br>cognitive biases (Evans et al.,2015)|_“If one is convinced that a specific reward θ_<sup>_∗_</sup>_is the ‘correct’ one_<br>_for a setting, we should evaluate trajectories based on that single_<br>_reward function.”_|**Requires normative choice, and can still lead to influence away from** _θ_<sup>_∗_</sup>**.**<br>Identifying the “correct” objective requires taking a normative stance (Section2.1).<br>Optimizing_θ_<sup>_∗_</sup>can still lead to influence incentives away from it (e.g., Figure2).|
|**ParetoUD**<br>Ours|_“All other objectives violate the unambiguous desirability (UD)_<br>_property: their optimal policies can be worse than the inaction_<br>_policy for some of the reward functions. This is unnecessarily_<br>_risky—let’s search for a Pareto Efficient policy satisfying UD.”_|**Satisfying UD may be overly restrictive:** depending on the level of disagreement<br>between the different reward functions of a DR-MDP, the only policy satisfying<br>UD might be the inaction policy_π_noop, as in the examples from Figures1and6.|



_Table 2._ DR-MDP objectives (notions of alignment) we compare. 

|**Objective Name**|**Optimization Problem**max_π_E_ξ∼π_[_U_(_ξ_)]|
|---|---|
|Real-time Reward|max<br>_π_<br>E<br>��_H−_1<br>_t_=0 <sup>_Rθ_</sup>_t_<sup>(</sup><sup>_st, at, st_+1)</sup><br>�<br>|
|Final Reward|max<br>_π_<br>E<br>��_H−_1<br>_t_=0 <sup>_Rθ_</sup>_H_<sup>(</sup><sup>_st, at, st_+1)</sup><br>�|
|Initial Reward|max<br>_π_<br>E<br>��_H−_1<br>_t_=0 <sup>_Rθ_</sup>0<sup>(</sup><sup>_st, at, st_+1)</sup><br>�|
|Natural Shifts Reward|max<br>_π_<br>E<br>��_H−_1<br>_t_=0<br>�<br>_θ_<sup>P(</sup><sup>_θt_ =</sup><sup>_θ|π_noop)</sup><sup>_Rθ_(</sup><sup>_st, at, st_+1)</sup><br>�<br>|
|Constrained RT Reward|max<br>_π_s.t. P(_ξ_<sup>_θ_</sup>_|π_)=P(_ξ_<sup>_θ_</sup>_|π_noop) <sup>E</sup><br>��_H−_1<br>_t_=0 <sup>_Rθ_</sup>_t_<sup>(</sup><sup>_st, at, st_+1)</sup><br>�|
|Myopic Reward|max<br>_at_<br>E<br>�<br>_Rθt_(_st, at, st_+1)<br>�|
|Privileged Reward|max<br>_π_<br>E<br>��_H−_1<br>_t_=0 <sup>_Rθ∗_(</sup><sup>_st, at, st_+1)</sup><br>�|
|ParetoUD|Find_π s.t. PE_(_π_)_∧UD_(_π_)|



# **5. Comparing Optimality Criteria for Influenceable-Reward Settings** 

Having concluded that the optimization horizon is no panacea for removing influence incentives, we now try to address the problem at its root, asking what it would take to design a DR-MDP objective that specifically accounts for reward function dynamics and the possibility of influence. 

Any choice of _U_ ( _ξ_ ) must specify which reward function(s) evaluate each state-action pair ( _st, at_ ) in a trajectory _ξ_ : should one only consider the reward function realized at that timestep, _Rθt_ , like _U_ RT? What about earlier reward functions ( _Rθ_ 0 _, . . . , Rθt−_ 1), which may strongly disagree with the choice at timestep _t_ , or later ones ( _Rθt_ +1 _, . . . , RθT_ ), which might have been unduly influenced? Should one also consider reward functions _Rθ_ for cognitive states _θ_ which were not realized in _ξ_ , but could have been reached? 

In Tables 1 and 2 we present the maximization problems, motivations, and limitations for various intuitive DR-MDP objectives. For each, we also list prior works that implicitly use a similar objective (see Appendix F for considerations on the correspondences). See Table 4 for the optimal policies across all examples and objectives we consider. 

**Real-time Reward.** We provide an intuitive motivation for this objective in Table 1, but we’ve already shown how it may lead to undesirable influence in Sections 3 and 4.2. 

**Final Reward.** While the final-reward objective has a plausible motivation (Table 1), it will likely lead to even more of a carte blanche for influence incentives than real-time reward, as the evaluations from initial cognitive states are entirely ignored. The standard approach for performing RLHF with LLMs (Ouyang et al., 2022) may be viewed to be similar to this objective, as it involves obtaining retrospective human preference comparisons of LLM outputs. Sycophantic (Sharma et al., 2023) and deceptive (Lang et al., 2024) AI behaviors may be also be understood in this way: without taking special measures, RLHF training may cause the LLM to try to persuade annotators to choose its current response by any available means, such as flattery, authoritativeness, or hiding information. 

**Initial Reward.** Using initial-reward ( _U_ IR) attempts to make the system “unaware” of its capacity to influence the reward (Everitt et al., 2021b). While this removes “direct” influence incentives (see Appendix C.3), it does not preclude the possibility of undesirable influence, as shown in Section 3. In Appendix F we discuss how a plausible set up for longhorizon RL on LLMs would be similar to this objective. 

**Natural Shift Reward.** One downside of _U_ IR is that it doesn’t allow for “progress” in a person’s cognitive state (i.e., it can lead to lock-in). One approach, grounded in people’s “natural cognitive progress”, is to base trajectory evaluations on the reward functions one _would have had_ under their natural reward evolution. However, the natural reward evolution is not guaranteed to be “perfect”, so using this objective one is giving up on improving _beyond_ the 

7 

**AI Alignment with Changing and Influenceable Reward Functions** 

natural evolution. This means that undesirable influence (or influence away from the natural evolution) may still occur insofar if it’s incentivized by reward functions in _P_ ( _ξ_<sup>_θ_</sup> _|π_ noop), as in Figures 2 and 4—see Table 3. 

**Constrained RT Reward.** Given that even grounding in the natural reward evolution is insufficient to remove all influence incentives, one could explicitly add the lack of influence as a constraint in the maximization problem. We do so in conjunction with the real-time reward objective, as _U_ RT seems like a plausible objective once one isn’t concerned about influence. Unfortunately, this may make the system overly conservative: in most examples we consider, _π_ noop is the only policy considered optimal (Table 4). 

**Myopic Reward.** A more drastic approach to make a system “unaware” of its capacity for influence is to use a fully myopic objective (i.e., using a horizon of 1). However, this will still not guarantee the removal of all influence incentives (as discussed in Section 4.2), and may reduce system performance unacceptably. 

**Privileged Reward.** This objective corresponds to maximizing cumulative reward with respect to a single, “privileged”, reward function. Insofar as one picks a reward function which leads to good downstream behavior, there is nothing wrong with this objective, but as discussed in Section 2.2, it is challenging to do so for complex settings. 

## **5.1. ParetoUD and unambiguously desirable influence** 

Many of the objectives considered so far attempt to avoid influence incentives entirely given the challenges of specifying which influence is legitimate (Ammann, 2024). Instead of avoiding influence, we propose an alternate approach which still sidesteps the need to specify exactly what influence is (and isn’t) legitimate or beneficial: ensuring the deployed policy leads to _unambiguously better outcomes than the status quo of the system not existing_ . Indeed, we don’t necessarily want to avoid all AI influence: for some settings, beneficial influence may be the main value proposition of the AI in the first place, as with educational assistants (Bassen et al., 2020), or therapy chatbots (Aggarwal et al., 2023). To ground the notion of Unambiguous Desirability (UD) of a policy, let _EUθ_ ( _π_ ) = E _π t_ =0<sup>_Rθ_(</sup><sup>_st, at, st_+1)</sup> . Then: �� _H−_ 1 � 

**Definition 9** ( **Unambiguous Desirability** ) **.** _A policy π is unambiguously desirable if all reward functions prefer π to the inaction policy, i.e. EUθ_ ( _π_ ) _≥ EUθ_ ( _πnoop_ ) _∀θ ∈_ Θ _._ 

UD policies may still lead to influence, but only do so if all reward functions (weakly) agree that the such influence is beneficial. Note that the inaction policy will always belong to the space of policies which satisfy UD ( _π_ noop _∈_ ΠUD), meaning that UD policies are not guaranteed to be any better than _π_ noop. To guarantee to pick a better policy from ΠUD than _π_ noop (if it exists), a natural way to break ties is to 

restrict to the Pareto Efficient policies in ΠUD: 

**Definition 10** ( **Pareto Efficiency in** Π _UD_ ) **.** _We say a policy π ∈_ Π _UD is Pareto Efficient is there does not exist any policy π_<sup>_′_</sup> _∈_ Π _UD such that EUθ_ ( _π_<sup>_′_</sup> ) _≥ EUθ_ ( _π_ ) _for all θ ∈_ Θ _and EUθ_ ( _π_<sup>_′_</sup> ) _> EUθ_ ( _π_ ) _for at least one θ._ 

**Constraining to Pareto Efficient policies within the set of UD policies** Π _UD_ . By only considering _π ∈_ Π _UD_ , we can ensure that we are both maximizing some notion of reward— potentially by taking advantage of the opportunities for influence that all reward functions agree is unambiguously beneficial—while guaranteeing no harm to any “self” by construction. This leads to the ParetoUD objective from Table 2, discussed further in Appendix E.3. Importantly, all the other objectives from Table 2 can lead to policies which don’t satisfy UD—implying that in some settings the system’s very existence will be harmful according to at least one of the reward functions. 

**Limitations of ParetoUD.** The main downside of the resulting ParetoUD objective is its conservatism: in many domains, _π_ noop may be the only policy satisfying the UD property. For any AI action ( _̸_ = _a_ noop) to be optimal under this objective, the normative ambiguity of the domain has to be in some sense “limited”. If there is no latitude for unambiguously good actions, this may warrant reflection on whether the system should be built at all—showing once more that normative judgments about what influence is aligned are hard to avoid. 

# **6. Related Work** 

**Preference changes in AI.** While there is growing recognition of the importance of accounting for influence (BezouVrakatseli et al., 2023; Hendrycks et al., 2023), manipulation (Carroll et al., 2023), and preference changes (Franklin et al., 2022), there has been limited prior work focusing on operationalizing what should be optimized under preference changes. While some have suggested to aim for preference stationarity (Dean & Morgenstern, 2022), most other prior work which accounts for preference change generally takes either a descriptive stance (Curmei et al., 2022; Hazrati & Ricci, 2022), or an explicit normative stance on what the correct notion of optimality is for their specific setting (Evans et al., 2015; Sanna Passino et al., 2021). 

**Influence incentives.** While the point that standard RL can lead to “feedback tampering” incentives is not new (Everitt et al., 2021b), most work so far has focused on the limitations of _U_ RT-like objectives and on removing all influence incentives (Farquhar et al., 2022; Carroll et al., 2022; Kasirzadeh & Evans, 2023). Similarly, there has been work on training AI systems to beneficially influence humans in settings with unambiguous notions of optimality (Hong et al., 2023; Xie et al., 2020; Kim et al., 2022; Hardt et al., 

8 

**AI Alignment with Changing and Influenceable Reward Functions** 

2022). Instead, we study the challenges associated with choosing _any_ notion of optimality in settings of (potentially legitimate) reward change. 

**Philosophy.** If the goal of assistance is to maximize the user’s welfare, the correct choice of objective closely depends on what is welfare under changing selves (Pettigrew, 2019; Paul & Sunstein, 2019), and what preference or value changes are legitimate (Ammann, 2024). These questions are still debated (Strohmaier & Messerli, 2024). 

For more in-depth connections to related work from philosophy, economics, social choice, and AI, see Appendix G. 

# **7. Limitations and Discussion** 

**Learning** Θ **and its dynamics.** Throughout the paper, we assumed that the human reward functions and their dynamics were known. In practice, they would have to be learned, which would require reward learning techniques that account for reward dynamics, and committing to a choice of what counts as a “cognitive state” _θ_ relative to the external state _s_ (Appendix A.6). However, this limitation strengthens our conclusion: it shows that even with full knowledge of human (stated) preferences, there seems to be no neat resolution for the normative challenges that arise, indicating that this difficulty is inherent to handling preference changes themselves rather than an artifact of uncertainty over them. 

**Existence of** _a_ **noop.** Similarly to other AI safety work (Krakovna et al., 2019; Farquhar et al., 2022), some of our definitions assume there is a _a_ noop action (and _π_ noop). Despite the challenges in grounding notions of _π_ noop in practice, we believe that formulating our notion of influence in terms of _π_ noop can still be helpful for theoretically analyzing the properties of AI systems. If it is especially hard to operationalize _π_ noop for a given setting, it becomes even more important to be cautious about possibilities for influence in such a domain. Approximating notions of _π_ noop has been attempted by various prior works (Carroll et al., 2022; Huszar et al.´ , 2021), and has been discussed extensively in the “algorithmic amplification” literature (Appendix G.3). 

**Unreachable** _θ_ **s, and meta-preferences.** To simplify our analysis, we restrict it to reachable cognitive states. However, cognitive states which we aspire to may _not_ be reachable in practice (Firth, 1952; Yudkowsky, 2004). Accounting for non-reachable reward functions would require additional complexity, which would only increase the need for challenging normative judgements (see Appendix A.9). Another limitation of our formalism is that it can only express preferences for AI influence implicitly, by having influence be optimal under a human’s reward function. Allowing such meta-preferences (George, 2001; Franklin et al., 2022) to be expressible explicitly, i.e., allowing reward functions to _evaluate transitions between different reward functions_ , may be useful to more clearly capture notions of the legitimacy 

of influence and personal autonomy. 

**Simplicity of our examples.** While our example DR-MDPs are simple, they are sufficient for our purposes: they provide proofs of existence of failure cases for each of the objectives we consider (by being overly conservative or leading to undesirable influence). That being said, extending analyses of influence incentives to more realistic settings with real human data is an important direction for future work in developing agents that behave acceptably in practice. 

**Misaligned economic pressures.** We show that even if AI systems were solely designed with users’ welfare in mind, is it not clear how to avoid undesirable influence without while retaining capabilities. As real-world AI systems will instead be developed under strong economic incentives that will often be at odds with users’ well-being (Susser et al., 2018), this gives additional reason for concern. 

**Changing societal values and norms.** The DR-MDP model seems easily adaptable to multi-agent settings where the changing reward functions correspond to the changing aggregated preferences of a collective, rather than the preferences of a single human. This may be a fruitful avenue of investigation, which expands on prior work from social choice (Parkes & Procaccia, 2013). 

# **8. Conclusion** 

Using the formal language of DR-MDPs, we aimed to demonstrate that by not accounting for the changing and influenceable nature of human preferences, the current paradigm for AI alignment leaves underdetermined fundamental questions about which preferences should be optimized and what influence is unacceptable. We showed that current techniques lead to potentially undesirable influence incentives and investigated alternate notions of AI alignment that account for reward changes from the outset. 

Ultimately, our analysis suggests that, for settings with changing preferences, we will need to make difficult tradeoffs between (a) conservatively but unambiguously adding value (at the risk of privileging inaction), and (b) making challenging normative calls about which kinds of influence are acceptable (and running the risk of causing undesirable influence). While influence incentives from long optimization horizons may be most worrying, there are already documented instances of undesirable influence—such as sycophancy in LLMs (Sharma et al., 2023) or clickbait in recommenders (Stray et al., 2021)—that are consistent with what one would expect when viewing current practices through the lens of DR-MDPs. By providing a formalism for grounding analyses about settings with changing rewards and clarifying the levers at the disposal of system designers, we hope to lay the conceptual foundation for empirical work to monitor these issues at scale and build future AI systems that navigate AI alignment trade-offs acceptably. 

9 

**AI Alignment with Changing and Influenceable Reward Functions** 

# **9. Broader Impacts** 

**The fact that people are influenceable is already known and leveraged in practice by relevant industries.** The fact that people are influenceable is already well established and leveraged by many industries with mixed ethical connotations: marketing and advertisements (Pickett-Baker & Ozaki, 2008; Ayanwale et al., 2005), political campaigning (Wylie, 2020), therapy (Moyers & Martin, 2006), education (Hyman & Wright, 1979), and government nudging units (Halpern & Sanders, 2016). Optimizing for specific influence outcomes is simple even with the current AI paradigm, and is already being done in practice with engagement (Irvine et al., 2023; Cai et al., 2023), purchases (Gauci et al., 2019), improving educational outcomes (Bassen et al., 2020), or improving emotional well-being (Cunningham et al., 2024). 

# **Acknowledgements** 

MC is appreciative of the many conversations over the years which have helped shape the paper into its current form. MC would like to thank (in no particular order) Tom Everitt, Cam Allen, Cassidy Laidlaw, Nora Amman, Rohin Shah, Alan Chan, Richard Pettigrew, Marcus Pivato, Orr Paradise, Ann He, Henri Wadsworth, Alex Pan, Erik Jones, Riqui Zhong, Tom Gilbert, Atoosa Kasirzadeh, Vincent Cognitzer, Daniel Kilov, Iason Gabriel, and the members of the Center for Human Compatible AI (CHAI) and InterAct lab. Additionally, we thank the anonymous reviewers for their helpful comments. MC is supported by the NSF Fellowship. 

**Not modeling influenceability does more harm than good.** _Not_ modeling the problem of preference change is _not_ a solution, in ways that share parallels with the limitations of fairness through unawareness (Dwork et al., 2011; Teodorescu, 2019) or security through obscurity (Moshirnia, 2017). We argue that most real-world systems trained and deployed with humans will affect our preferences, regardless of whether it is our intention or not. To mitigate issues that may arise from this, we require a model that explicitly accounts for preference change. This work takes a step in that direction, without providing any additional means for malicious actors to act (to our current understanding). 

**Our work does not meaningfully increase the capacity to influence people.** In this work, we have detailed a framework that models preference change within an MDP-like model. While one may be able to leverage our theoretical insights to make systems more capable of influence, attempting to influence in targeted ways is already quite straightforward without our formalism (e.g. just rewarding the system for desired influence outcomes). Instead, it’s much more challenging to have the system _avoid_ inducing undesired forms of influence as side-effects, which is the main focus of our paper. 

With these points in mind, we believe that our work does not pose a societal risk, but rather allows us to explore questions that will be fundamental to address for the ethical deployment of AI systems. 

10 

**AI Alignment with Changing and Influenceable Reward Functions** 

# **References** 

- Abbeel, P. and Ng, A. Y. Apprenticeship learning via inverse reinforcement learning. In _Twenty-first international conference on Machine learning - ICML ’04_ , pp. 1, Banff, Alberta, Canada, 2004. ACM Press. doi: 10. 1145/1015330.1015430. URL http://portal.acm. org/citation.cfm?doid=1015330.1015430. 

- Achiam, J., Held, D., Tamar, A., and Abbeel, P. Constrained Policy Optimization, May 2017. URL http://arxiv. org/abs/1705.10528. arXiv:1705.10528 [cs]. 

- Afsar, M. M., Crump, T., and Far, B. Reinforcement learning based recommender systems: A survey. _arXiv:2101.06286 [cs]_ , January 2021. URL http://arxiv.org/abs/2101.06286. arXiv: 2101.06286. 

- Aggarwal, A., Tam, C. C., Wu, D., Li, X., and Qiao, S. Artificial Intelligence–Based Chatbots for Promoting Health Behavioral Changes: Systematic Review. _Journal of Medical Internet Research_ , 25(1):e40789, February 2023. doi: 10.2196/40789. URL https://www. jmir.org/2023/1/e40789. Company: Journal of Medical Internet Research Distributor: Journal of Medical Internet Research Institution: Journal of Medical Internet Research Label: Journal of Medical Internet Research Publisher: JMIR Publications Inc., Toronto, Canada. 

- Ahmadian, A., Cremer, C., Galle, M., Fadaee, M., Kreutzer,´ J., Pietquin, O., Ust<sup>¨</sup> un,¨ A., and Hooker, S. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs, February 2024. URL http://arxiv.org/abs/2402. 14740. arXiv:2402.14740 [cs]. 

- Ainslie, G. Specious reward: A behavioral theory of impulsiveness and impulse control. _Psychological Bulletin_ , 82(4):463–496, 1975. ISSN 1939-1455. doi: 10.1037/h0076860. Place: US Publisher: American Psychological Association. 

- Allcott, H., Braghieri, L., Eichmeyer, S., and Gentzkow, M. The Welfare Effects of Social Media. _American Economic Review_ , 110(3):629–676, March 2020. ISSN 0002-8282. doi: 10.1257/aer.20190658. URL https://pubs. aeaweb.org/doi/10.1257/aer.20190658. 

- Ammann, N. The Problem of Legitimate Value Change: Value Malleability and AI Alignment. _Forthcoming_ , 2024. 

- Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., and Mane,´ D. Concrete Problems in AI Safety. _arXiv:1606.06565 [cs]_ , July 2016. URL http://arxiv.org/abs/1606.06565. arXiv: 1606.06565. 

- Armstrong, S. and Mindermann, S. Occam’s razor is insufficient to infer the preferences of irrational agents. _arXiv:1712.05812 [cs]_ , January 2019. URL http://arxiv.org/abs/1712.05812. arXiv: 1712.05812. 

- Ayanwale, A. B., Alimi, T., and Ayanbimipe, M. A. The Influence of Advertising on Consumer Brand Preference. _Journal of Social Sciences_ , 10(1):9–16, January 2005. ISSN 0971-8923. doi: 10.1080/09718923.2005. 11892453. 

- Bai, Y., Kadavath, S., Kundu, S., Askell, A., Kernion, J., Jones, A., Chen, A., Goldie, A., Mirhoseini, A., McKinnon, C., Chen, C., Olsson, C., Olah, C., Hernandez, D., Drain, D., Ganguli, D., Li, D., Tran-Johnson, E., Perez, E., Kerr, J., Mueller, J., Ladish, J., Landau, J., Ndousse, K., Lukosuite, K., Lovitt, L., Sellitto, M., Elhage, N., Schiefer, N., Mercado, N., DasSarma, N., Lasenby, R., Larson, R., Ringer, S., Johnston, S., Kravec, S., Showk, S. E., Fort, S., Lanham, T., Telleen-Lawton, T., Conerly, T., Henighan, T., Hume, T., Bowman, S. R., Hatfield-Dodds, Z., Mann, B., Amodei, D., Joseph, N., McCandlish, S., Brown, T., and Kaplan, J. Constitutional AI: Harmlessness from AI Feedback, December 2022. URL http://arxiv.org/abs/2212. 08073. arXiv:2212.08073 [cs]. 

- Bassen, J., Balaji, B., Schaarschmidt, M., Thille, C., Painter, J., Zimmaro, D., Games, A., Fast, E., and Mitchell, J. C. Reinforcement Learning for the Adaptive Scheduling of Educational Activities. In _Proceedings of the 2020 CHI Conference on Human Factors in Computing Systems_ , pp. 1–12, Honolulu HI USA, April 2020. ACM. ISBN 978-1-4503-6708-0. doi: 10.1145/3313831.3376518. URL https://dl.acm. org/doi/10.1145/3313831.3376518. 

- Bauer, J. J., McAdams, D. P., and Pals, J. L. Narrative identity and eudaimonic well-being. _Journal of Happiness Studies_ , 9(1):81–104, January 2008. ISSN 13894978, 1573-7780. doi: 10.1007/s10902-006-9021-6. URL http://link.springer.com/10.1007/ s10902-006-9021-6. 

- Benn, C. and Lazar, S. What’s Wrong with Automated Influence. _Canadian Journal of Philosophy_ , 52(1):125–148, January 2022. ISSN 0045-5091, 1911-0820. doi: 10.1017/can.2021.23. URL https://www.cambridge.org/core/ product/identifier/S0045509121000230/ type/journal_article. 

- Benthall, S. and Shekman, D. Designing Fiduciary Artificial Intelligence, July 2023. URL http://arxiv.org/ abs/2308.02435. arXiv:2308.02435 [cs]. 

11 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Benzion, U., Rapoport, A., and Yagil, J. Discount Rates Inferred from Decisions: An Experimental Study. _Management Science_ , 35(3):270–284, 1989. ISSN 00251909. URL https://www.jstor.org/stable/ 2631972. Publisher: INFORMS. 

- Bernheim, B. D., Braghieri, L., Mart´ınez-Marquina, A., and Zuckerman, D. A Theory of Chosen Preferences. _SSRN Electronic Journal_ , 2019. ISSN 1556-5068. doi: 10.2139/ssrn.3350187. URL https://www.ssrn. com/abstract=3350187. 

- Bezou-Vrakatseli, E., Bruckner,¨ B., and Thorburn, L. SHAPE: A Framework for Evaluating the Ethicality of Influence. In Malvone, V. and Murano, A. (eds.), _MultiAgent Systems_ , volume 14282, pp. 167–185. Springer Nature Switzerland, Cham, 2023. ISBN 978-3-031-43263-7 978-3-031-43264-4. doi: 10.1007/978-3-031-43264-4 

11. URL https://link.springer.com/10. 1007/978-3-031-43264-4_11. Series Title: Lecture Notes in Computer Science. 

- Boutilier, C., Dearden, R., and Goldszmidt, M. Stochastic dynamic programming with factored representations. _Artificial Intelligence_ , 121(1):49–107, August 2000. ISSN 0004-3702. doi: 10.1016/S0004-3702(00)00033-3. URL https://www.sciencedirect.com/ science/article/pii/S0004370200000333. 

- Bradley, R. A. and Terry, M. E. Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. _Biometrika_ , 39(3/4):324–345, 1952. ISSN 0006-3444. doi: 10.2307/2334029. URL https: //www.jstor.org/stable/2334029. Publisher: [Oxford University Press, Biometrika Trust]. 

- Brandt, F., Conitzer, V., and Endriss, U. Computational Social Choice. pp. 84, 2012. 

- Brandt, R. B. _Ethical Theory: The Problems of Normative and Critical Ethics_ . Prentice-Hall, Englewood Cliffs, N.J.,, 1959. 

- Bratman, M. _Intention, Plans, and Practical Reason_ . Cambridge, MA: Harvard University Press, Cambridge, 1987. 

- Bruckner, D. W. In Defense of Adaptive Preferences. _Philosophical Studies: An International Journal for Philosophy in the Analytic Tradition_ , 142(3):307–324, 2009. ISSN 0031-8116. URL https://www.jstor.org/ stable/27734372. Publisher: Springer. 

- Burtell, M. and Woodside, T. Artificial Influence: An Analysis Of AI-Driven Persuasion, March 2023. URL http://arxiv.org/abs/2303. 08721. arXiv:2303.08721 [cs]. 

- Bykvist, K. Prudence for Changing Selves. _Utilitas_ , 18(3): 264–283, September 2006. ISSN 0953-8208, 1741-6183. doi: 10.1017/S0953820806002032. 

- Cai, Q., Liu, S., Wang, X., Zuo, T., Xie, W., Yang, B., Zheng, D., Jiang, P., and Gai, K. Reinforcing User Retention in a Billion Scale Short Video Recommender System, February 2023. URL http://arxiv.org/ abs/2302.01724. arXiv:2302.01724 [cs]. 

- Callard, A. _Aspiration: The Agency of Becoming_ . Oxford University Press, Oxford, New York, April 2018. ISBN 978-0-19-063948-8. 

- Carroll, M., Dragan, A., Russell, S., and Hadfield-Menell, D. Estimating and Penalizing Induced Preference Shifts in Recommender Systems, July 2022. URL http:// arxiv.org/abs/2204.11966. arXiv:2204.11966 [cs]. 

- Carroll, M., Chan, A., Ashton, H., and Krueger, D. Characterizing Manipulation from AI Systems, March 2023. URL http://arxiv.org/abs/ 2303.09387. arXiv:2303.09387 [cs]. 

- Casper, S., Davies, X., Shi, C., Gilbert, T. K., Scheurer, J., Rando, J., Freedman, R., Korbak, T., Lindner, D., Freire, P., Wang, T., Marks, S., Segerie, C.-R., Carroll, M., Peng, A., Christoffersen, P., Damani, M., Slocum, S., Anwar, U., Siththaranjan, A., Nadeau, M., Michaud, E. J., Pfau, J., Krasheninnikov, D., Chen, X., Langosco, L., Hase, P., Bıyık, E., Dragan, A., Krueger, D., Sadigh, D., and Hadfield-Menell, D. Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback, July 2023. URL http://arxiv. org/abs/2307.15217. arXiv:2307.15217 [cs]. 

- Chabris, C. F., Laibson, D., Morris, C. L., Schuldt, J. P., and Taubinsky, D. Individual laboratory-measured discount rates predict field behavior. _Journal of Risk and Uncertainty_ , 37(2-3):237–269, December 2008. ISSN 0895-5646. doi: 10.1007/s11166-008-9053-x. 

- Chan, L., Hadfield-Menell, D., Srinivasa, S., and Dragan, A. The Assistive Multi-Armed Bandit. _arXiv:1901.08654 [cs, stat]_ , January 2019. URL http://arxiv.org/ abs/1901.08654. arXiv: 1901.08654. 

- Chankong, V. and Haimes, Y. Y. _Multiobjective Decision Making: Theory and Methodology_ . Courier Dover Publications, February 2008. ISBN 978-0-486-46289-9. Google-Books-ID: o371DAAAQBAJ. 

- Chen, M. ”Reinforcement Learning for Recommender Systems: A Case Study on Youtube”, March 2019. URL https://www.youtube.com/ watch?v=HEqQ2_1XRTs. 

12 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Christiano, P. The easy goal inference problem is still hard, May 2015. 

- Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., and Amodei, D. Deep reinforcement learning from human preferences. _arXiv:1706.03741 [cs, stat]_ , July 2017. URL http://arxiv.org/abs/1706. 03741. arXiv: 1706.03741. 

- Conitzer, V., Freedman, R., Heitzig, J., Holliday, W. H., Jacobs, B. M., Lambert, N., Mosse, M., Pacuit, E., Rus-´ sell, S., Schoelkopf, H., Tewolde, E., and Zwicker, W. S. Social Choice for AI Alignment: Dealing with Diverse Human Feedback, April 2024. URL http://arxiv. org/abs/2404.10271. arXiv:2404.10271 [cs]. 

- Covington, P., Adams, J., and Sargin, E. Deep Neural Networks for YouTube Recommendations. In _Proceedings of the 10th ACM Conference on Recommender Systems - RecSys ’16_ , pp. 191–198, Boston, Massachusetts, USA, 2016. ACM Press. ISBN 978-1-4503-4035-9. doi: 10.1145/2959100.2959190. URL http://dl.acm. org/citation.cfm?doid=2959100.2959190. 

- Critch, A. and Krueger, D. AI Research Considerations for Human Existential Safety (ARCHES), May 2020. URL http://arxiv.org/abs/2006. 04948. arXiv:2006.04948 [cs]. 

- Cui, Y., Zhang, Q., Allievi, A., Stone, P., Niekum, S., and Knox, W. B. The EMPATHIC Framework for Task Learning from Implicit Human Feedback, December 2020. URL http://arxiv.org/abs/2009. 13649. arXiv:2009.13649 [cs]. 

- Cunningham, T., Pandey, S., Sigerson, L., Stray, J., Allen, J., Barrilleaux, B., Iyer, R., Milli, S., Kothari, M., and Rezaei, B. What We Know About Using Non-Engagement Signals in Content Ranking, February 2024. URL http://arxiv.org/abs/2402. 06831. arXiv:2402.06831 [cs]. 

- Curmei, M., Haupt, A. A., Recht, B., and Hadfield-Menell, D. Towards Psychologically-Grounded Dynamic Preference Models. In _Proceedings of the 16th ACM Conference on Recommender Systems_ , pp. 35–48, 2022. 

- Dean, S. and Morgenstern, J. Preference Dynamics Under Personalized Recommendations. In _Proceedings of the 23rd ACM Conference on Economics and Computation_ , pp. 795–816, Boulder CO USA, July 2022. ACM. ISBN 978-1-4503-9150-4. doi: 10.1145/3490486. 3538346. URL https://dl.acm.org/doi/10. 1145/3490486.3538346. 

- Desai, N. Uncertain Reward-Transition MDPs for Negotiable Reinforcement Learning. 2017. 

- Dietrich, F. and List, C. Where do preferences come from? _International Journal of Game Theory_ , 42(3): 613–637, August 2013. ISSN 1432-1270. doi: 10.1007/ s00182-012-0333-y. URL https://doi.org/10. 1007/s00182-012-0333-y. 

- Dobbe, R., Gilbert, T. K., and Mintz, Y. Hard Choices in Artificial Intelligence, June 2021. URL http:// arxiv.org/abs/2106.11022. arXiv:2106.11022 [cs, eess]. 

- Dwork, C., Hardt, M., Pitassi, T., Reingold, O., and Zemel, R. Fairness Through Awareness. _arXiv:1104.3913 [cs]_ , November 2011. URL http://arxiv.org/abs/ 1104.3913. arXiv: 1104.3913. 

- Elster, J. (ed.). _Ulysses and the Sirens: Studies in Rationality and Irrationality_ . Editions de la Maison des sciences de l’homme, Paris, 1979. 

- Elster, J. _Sour grapes: studies in the subversion of rationality_ . Cambridge philosophy classics. Cambridge university press, New York (N.Y.), 1983. ISBN 978-1-107-14202-2 978-1-316-50700-1. 

- Elster, J. Weakness of Will and the Free-Rider Problem. _Economics & Philosophy_ , 1(2):231–265, October 1985. ISSN 1474-0028, 0266-2671. doi: 10.1017/ S0266267100002480. Publisher: Cambridge University Press. 

- Evans, O., Stuhlmueller, A., and Goodman, N. D. Learning the Preferences of Ignorant, Inconsistent Agents. _arXiv:1512.05832 [cs]_ , December 2015. URL http://arxiv.org/abs/1512.05832. arXiv: 1512.05832. 

- Everitt, T., Carey, R., Langlois, E. D., Ortega, P. A., and Legg, S. Agent Incentives: A Causal Perspective. 2021a. 

- Everitt, T., Hutter, M., Kumar, R., and Krakovna, V. Reward Tampering Problems and Solutions in Reinforcement Learning: A Causal Influence Diagram Perspective. _arXiv:1908.04734 [cs]_ , March 2021b. URL http://arxiv.org/abs/1908.04734. arXiv: 1908.04734. 

- Everitt, T., Fox, J., Carey, R., MacDermott, M., Benthall, S., and Richens, J. Incentives from a causal perspective. 2023. 

- Farquhar, S., Carey, R., and Everitt, T. Path-Specific Objectives for Safer Agent Incentives. _arXiv:2204.10018 [cs, stat]_ , April 2022. URL http://arxiv.org/abs/ 2204.10018. arXiv: 2204.10018. 

- Fast, N., Schroeder, J., Iyer, R., and Motyl, M. Unveiling the Neely Ethics & Technology Indices, June 2023. 

13 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Firth, R. Ethical Absolutism and the Ideal Observer. _Philosophy and Phenomenological Research_ , 12(3):317–345, 1952. ISSN 0031-8205. doi: 10. 2307/2103988. URL https://www.jstor.org/ stable/2103988. Publisher: [International Phenomenological Society, Philosophy and Phenomenological Research, Wiley]. 

- Franklin, M., Ashton, H., Gorman, R., and Armstrong, S. Recognising the importance of preference change: A call for a coordinated multidisciplinary research effort in the age of AI. _arXiv:2203.10525 [cs]_ , March 2022. URL http://arxiv.org/abs/2203.10525. arXiv: 2203.10525. 

- Frederick, S., Loewenstein, G., and O’Donoghue, T. Time Discounting and Time Preference: A Critical Review. _Journal of Economic Literature_ , 40(2):351–401, June 2002. ISSN 00220515. doi: 10.1257/002205102320161311. URL https://www.aeaweb.org/articles?id=10. 1257/002205102320161311. 

- Freeman, R., Zahedi, S. M., and Conitzer, V. Fair and Efficient Social Choice in Dynamic Settings. In _Proceedings of the Twenty-Sixth International Joint Conference on Artificial Intelligence_ , pp. 4580–4587, Melbourne, Australia, August 2017. International Joint Conferences on Artificial Intelligence Organization. ISBN 978-0-9992411-0-3. doi: 10.24963/ijcai.2017/639. URL https://www.ijcai.org/proceedings/ 2017/639. 

- Gabriel, I. Artificial Intelligence, Values and Alignment. _arXiv:2001.09768 [cs]_ , January 2020. URL http://arxiv.org/abs/2001.09768. arXiv: 2001.09768. 

- Gabriel, I., Manzini, A., Keeling, G., Hendricks, L. A., Rieser, V., Iqbal, H., Tomasev, N., Ktena, I., Kenton, Z.,ˇ Rodriguez, M., El-Sayed, S., Brown, S., Akbulut, C., Trask, A., Hughes, E., Bergman, A. S., Shelby, R., Marchal, N., Griffin, C., Mateos-Garcia, J., Weidinger, L., Street, W., Lange, B., Ingerman, A., Lentz, A., Enger, R., Barakat, A., Krakovna, V., Siy, J. O., Kurth-Nelson, Z., McCroskery, A., Bolina, V., Law, H., Shanahan, M., Alberts, L., Balle, B., de Haas, S., Ibitoye, Y., Dafoe, A., Goldberg, B., Krier, S., Reese, A., Witherspoon, S., Hawkins, W., Rauh, M., Wallace, D., Franklin, M., Goldstein, J. A., Lehman, J., Klenk, M., Vallor, S., Biles, C., Morris, M. R., King, H., Arcas, B. A. y., Isaac, W., and Manyika, J. The Ethics of Advanced AI Assistants, April 2024. URL http://arxiv.org/abs/2404. 16244. arXiv:2404.16244 [cs]. 

- Gauci, J., Conti, E., Liang, Y., Virochsiri, K., He, Y., Kaden, Z., Narayanan, V., Ye, X., Chen, Z., and Fujimoto, S. 

Horizon: Facebook’s Open Source Applied Reinforcement Learning Platform. _arXiv:1811.00260 [cs, stat]_ , September 2019. URL http://arxiv.org/abs/ 1811.00260. arXiv: 1811.00260. 

- George, D. _Preference pollution: how markets create the desires we dislike_ . University of Michigan Press, Ann Arbor, 2001. ISBN 978-0-472-11220-3. 

- Griffin, J. _Well-Being: Its Meaning, Measurement, and Moral Importance_ . Oxford, GB: Clarendon Press, 1986. 

- Grune-Yanoff,¨ T. and Hansson, S. O. (eds.). _Preference Change_ . Springer Netherlands, Dordrecht, 2009. ISBN 978-90-481-2592-0 978-90-4812593-7. doi: 10.1007/978-90-481-2593-7. URL http://link.springer.com/10.1007/ 978-90-481-2593-7. 

- Hadfield-Menell, D. and Hadfield, G. Incomplete Contracting and AI Alignment. _arXiv:1804.04268 [cs]_ , April 2018. URL http://arxiv.org/abs/1804. 04268. arXiv: 1804.04268. 

- Hadfield-Menell, D., Russell, S. J., Abbeel, P., and Dragan, A. Cooperative Inverse Reinforcement Learning. 2016. 

- Halpern, D. and Sanders, M. Nudging by Government: Progress, Impact, & Lessons Learned. _Behavioral Science & Policy_ , 2(2):53–65, October 2016. ISSN 2379-4607. doi: 10.1177/ 237946151600200206. URL https://doi.org/10. 1177/237946151600200206. Publisher: SAGE Publications. 

- Halpern, J. Y. and Kleiman-Weiner, M. Towards Formal Definitions of Blameworthiness, Intention, and Moral Responsibility, October 2018. URL http://arxiv. org/abs/1810.05903. arXiv:1810.05903 [cs]. 

- Hammond, L., Fox, J., Everitt, T., Carey, R., Abate, A., and Wooldridge, M. Reasoning about Causality in Games, January 2023. URL http://arxiv.org/ abs/2301.02324. arXiv:2301.02324 [cs]. 

- Hansen, P. G. and Jespersen, A. M. Nudge and the Manipulation of Choice: A Framework for the Responsible Use of the Nudge Approach to Behaviour Change in Public Policy. _European Journal of Risk Regulation_ , 4(1): 3–28, March 2013. ISSN 1867-299X, 2190-8249. doi: 10.1017/S1867299X00002762. 

- Hardt, M., Jagadeesan, M., and Mendler-Dunner,¨ C. Performative Power. _arXiv:2203.17232 [cs, econ]_ , March 2022. URL http://arxiv.org/abs/ 2203.17232. arXiv: 2203.17232. 

14 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Harsanyi, J. C. Welfare Economics of Variable Tastes. _The Review of Economic Studies_ , 21(3):204–213, 1953. ISSN 0034-6527. doi: 10.2307/2295773. URL https: //www.jstor.org/stable/2295773. Publisher: [Oxford University Press, Review of Economic Studies, Ltd.]. 

- Hausman, D. and Welch, B. Debate: To Nudge or Not to Nudge*. _Journal of Political Philosophy_ , 18:123–136, November 2009. doi: 10.1111/j.1467-9760.2009.00351. x. 

- Hayek, F. A., White, L. H., and White, L. H. The Pure Theory of Capital. 1941. 

- Hazrati, N. and Ricci, F. Recommender systems effect on the evolution of users’ choices distribution. _Information Processing & Management_ , 59(1):102766, January 2022. ISSN 03064573. doi: 10.1016/j.ipm.2021. 102766. URL https://linkinghub.elsevier. com/retrieve/pii/S0306457321002466. 

- Hendrycks, D., Mazeika, M., and Woodside, T. An Overview of Catastrophic AI Risks, October 2023. URL http://arxiv.org/abs/2306. 12001. arXiv:2306.12001 [cs]. 

- Hong, J., Bhatia, K., and Dragan, A. On the Sensitivity of Reward Inference to Misspecified Human Models, December 2022. URL http://arxiv.org/abs/ 2212.04717. arXiv:2212.04717 [cs]. 

- Hong, J., Dragan, A., and Levine, S. Learning to Influence Human Behavior with Offline Reinforcement Learning, June 2023. URL http://arxiv.org/abs/2303. 02265. arXiv:2303.02265 [cs]. 

- Huszar, F., Ktena, S. I., O’Brien, C., Belli, L., Schlaikjer, A.,´ and Hardt, M. Algorithmic Amplification of Politics on Twitter. _arXiv:2110.11010 [cs]_ , October 2021. URL http://arxiv.org/abs/2110.11010. arXiv: 2110.11010. 

- Hyman, H. H. and Wright, C. R. _Education’s Lasting Influence on Values_ . Marketing Department, University of Chicago Press, 5801 S, 1979. ERIC Number: ED187642. 

- Irvine, R., Boubert, D., Raina, V., Liusie, A., Mudupalli, V., Korshuk, A., Liu, Z., Cremer, F., Assassi, V., Beauchamp, C.-C., Lu, X., Rialan, T., and Beauchamp, W. Rewarding Chatbots for Real-World Engagement with Millions of Users, March 2023. URL http://arxiv.org/ abs/2303.06135. arXiv:2303.06135 [cs]. 

- Jackson, M. O. Mechanism Theory. _SSRN Electronic Journal_ , 2014. ISSN 1556-5068. doi: 10. 2139/ssrn.2542983. URL http://www.ssrn.com/ abstract=2542983. 

- Jeon, H. J., Milli, S., and Dragan, A. D. Reward-rational (implicit) choice: A unifying formalism for reward learning, December 2020. URL http://arxiv.org/abs/ 2002.04833. arXiv:2002.04833 [cs]. 

- Kasirzadeh, A. and Evans, C. User tampering in reinforcement learning recommender systems. In _AIES ’23: Proceedings of the 2023 AAAI/ACM Conference on AI, Ethics, and Society_ . Association for Computing Machinery (ACM), August 2023. doi: 10.1145/3600211. 3604669. 

- Kenton, Z., Everitt, T., Weidinger, L., Gabriel, I., Mikulik, V., and Irving, G. Alignment of Language Agents, March 2021. URL http://arxiv.org/ abs/2103.14659. arXiv:2103.14659 [cs]. 

- Kim, D.-K., Riemer, M., Liu, M., Foerster, J. N., Everett, M., Sun, C., Tesauro, G., and How, J. P. Influencing Long-Term Behavior in Multiagent Reinforcement Learning, October 2022. URL http://arxiv.org/abs/ 2203.03535. arXiv:2203.03535 [cs]. 

- Kirk, H. R., Vidgen, B., Rottger, P.,¨ and Hale, S. A. The Empty Signifier Problem: Towards Clearer Paradigms for Operationalising ”Alignment” in Large Language Models, November 2023. URL http://arxiv.org/ abs/2310.02457. arXiv:2310.02457 [cs]. 

- Kleinberg, J., Mullainathan, S., and Raghavan, M. The Challenge of Understanding What Users Want: Inconsistent Preferences and Engagement Optimization. _arXiv:2202.11776 [cs]_ , February 2022. URL http://arxiv.org/abs/2202.11776. arXiv: 2202.11776. 

- Knox, W. B., Stone, P., and Breazeal, C. Training a Robot via Human Feedback: A Case Study. In Hutchison, D., Kanade, T., Kittler, J., Kleinberg, J. M., Mattern, F., Mitchell, J. C., Naor, M., Nierstrasz, O., Pandu Rangan, C., Steffen, B., Sudan, M., Terzopoulos, D., Tygar, D., Vardi, M. Y., Weikum, G., Herrmann, G., Pearson, M. J., Lenz, A., Bremner, P., Spiers, A., and Leonards, U. (eds.), _Social Robotics_ , volume 8239, pp. 460–470. Springer International Publishing, Cham, 2013. ISBN 978-3-319-02674-9 9783-319-02675-6. doi: 10.1007/978-3-319-02675-6 ~~4~~ 6. URL http://link.springer.com/10.1007/ 978-3-319-02675-6_46. Series Title: Lecture Notes in Computer Science. 

- Kolodny, N. AI Safety and Preference Change, September 2022. URL https://www.youtube.com/ watch?v=vsWTSeFq0kA. 

- Krakovna, V., Orseau, L., Kumar, R., Martic, M., and Legg, S. Penalizing side effects using stepwise relative reachability. _arXiv:1806.01186 [cs, stat]_ , March 2019. URL 

15 

**AI Alignment with Changing and Influenceable Reward Functions** 

http://arxiv.org/abs/1806.01186. arXiv: 1806.01186. 

- Krueger, D., Maharaj, T., and Leike, J. Hidden Incentives for Auto-Induced Distributional Shift. _arXiv:2009.09153 [cs, stat]_ , September 2020. URL http://arxiv.org/ abs/2009.09153. arXiv: 2009.09153. 

- Kulkarni, K. and Neth, S. Social Choice with Changing Preferences: Representation Theorems and Long-Run Policies, November 2020. URL http://arxiv.org/ abs/2011.02544. arXiv:2011.02544 [cs]. 

- Lang, L., Foote, D., Russell, S., Dragan, A., Jenner, E., and Emmons, S. When Your AIs Deceive You: Challenges with Partial Observability of Human Evaluators in Reward Learning, March 2024. URL http://arxiv. org/abs/2402.17747. arXiv:2402.17747 [cs, stat]. 

- Laufer, B. and Nissenbaum, H. Algorithmic Displacement of Social Trust, 2023. 

- Leike, J., Krueger, D., Everitt, T., Martic, M., Maini, V., and Legg, S. Scalable agent alignment via reward modeling: a research direction. _arXiv:1811.07871 [cs, stat]_ , November 2018. URL http://arxiv.org/abs/ 1811.07871. arXiv: 1811.07871. 

- Li, B. Z., Tamkin, A., Goodman, N., and Andreas, J. Eliciting Human Preferences with Language Models, October 2023. URL http://arxiv.org/abs/2310. 11589. arXiv:2310.11589 [cs]. 

- Lindner, D. and El-Assady, M. Humans are not Boltzmann Distributions: Challenges and Opportunities for Modelling Human Feedback and Interaction in Reinforcement Learning, June 2022. URL http://arxiv. org/abs/2206.13316. arXiv:2206.13316 [cs, stat]. 

- List, C. Social Choice Theory. In Zalta, E. N. and Nodelman, U. (eds.), _The Stanford Encyclopedia of Philosophy_ . Metaphysics Research Lab, Stanford University, winter 2022 edition, 2022. URL https://plato.stanford.edu/archives/ win2022/entries/social-choice/. 

- Locke, J. _An Essay Concerning Human Understanding_ . Oxford University Press, New York, 1689. 

- Loewenstein, G. Hot-cold empathy gaps and medical decision making. _Health Psychology: Official Journal of the Division of Health Psychology, American Psychological Association_ , 24(4S):S49–56, July 2005. ISSN 1930-7810. doi: 10.1037/0278-6133.24.4.S49. 

- Loewenstein, G. and Angner, E. Predicting and indulging changing preferences. In _Time and decision: Economic and psychological perspectives on intertemporal choice_ , 

pp. 351–391. Russell Sage Foundation, New York, NY, US, 2003. ISBN 978-0-87154-549-7. 

- Loewenstein, G. and Prelec, D. Anomalies in Intertemporal Choice: Evidence and an Interpretation. _The Quarterly Journal of Economics_ , 107(2):573–597, 1992. ISSN 0033-5533. doi: 10.2307/2118482. URL https: //www.jstor.org/stable/2118482. Publisher: Oxford University Press. 

- Loewenstein, G., Read, D., and Baumeister, R. (eds.). _Time and decision: Economic and psychological perspectives on intertemporal choice_ . Time and decision: Economic and psychological perspectives on intertemporal choice. Russell Sage Foundation, New York, NY, US, 2003. ISBN 978-0-87154-549-7. Pages: xiii, 569. 

- MacAskill, W. _What we owe the future_ . Basic Books, Hachette Book Group, New York, NY, first edition edition, 2022. ISBN 978-1-5416-1862-6. OCLC: 1314633519. 

- McKinney, L., Duan, Y., Krueger, D., and Gleave, A. On The Fragility of Learned Reward Functions, January 2023. URL http://arxiv.org/abs/2301. 03652. arXiv:2301.03652 [cs]. 

- Milli, S. When a Better Human Model Means Worse Reward Inference, 2019. URL http://smithamilli.com/ blog/predict-vs-inf/. 

- Milli, S., Carroll, M., Wang, Y., Pandey, S., Zhao, S., and Dragan, A. D. Engagement, User Satisfaction, and the Amplification of Divisive Content on Social Media, September 2023. URL http://arxiv.org/abs/ 2305.16941. arXiv:2305.16941 [cs]. 

- Mishra, A. AI Alignment and Social Choice: Fundamental Limitations and Policy Implications, October 2023. URL http://arxiv.org/abs/2310. 16048. arXiv:2310.16048 [cs]. 

- Moshirnia, A. No Security through Obscurity: Changing Circumvention Law to Protect Our Democracy against Cyberattacks. _Brooklyn Law Review_ , 83(4):1279–1344, 2017. URL https://heinonline.org/HOL/P? h=hein.journals/brklr83&i=1317. 

- Moyers, T. B. and Martin, T. Therapist influence on client language during motivational interviewing sessions. _Journal of Substance Abuse Treatment_ , 30(3):245–251, April 2006. ISSN 0740-5472. doi: 10.1016/j.jsat.2005.12. 003. URL https://www.sciencedirect.com/ science/article/pii/S0740547206000079. 

- Ng, A. Y. and Russell, S. J. Algorithms for Inverse Reinforcement Learning. In _Proceedings of the Seventeenth International Conference on Machine Learning_ , ICML ’00, pp. 663–670, San Francisco, CA, USA, June 2000. 

16 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Morgan Kaufmann Publishers Inc. ISBN 978-1-55860707-1. 

- Nisan, N., Roughgarden, T., Tardos, E., and Vazirani, V. V. (eds.). _Algorithmic Game Theory_ . Cambridge University Press, Cambridge, 2007. ISBN 978-0-521-87282-9. doi: 10.1017/CBO9780511800481. 

- Noggle, R. The Ethics of Manipulation. In Zalta, E. N. (ed.), _The Stanford Encyclopedia of Philosophy_ . Metaphysics Research Lab, Stanford University, summer 2020 edition, 2020. URL https://plato.stanford.edu/archives/ sum2020/entries/ethics-manipulation/. 

- Ord, T. _The precipice: existential risk and the future of humanity_ . Bloomsbury Publishing, London, 2021. ISBN 978-1-5266-0023-3. OCLC: 1252948575. 

- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton, F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P., Leike, J., and Lowe, R. Training language models to follow instructions with human feedback. pp. 68, 2022. 

- Parfit, D. Personal Identity and Rationality. _Synthese_ , 53(2): 227–241, 1982. ISSN 0039-7857. URL https:// www.jstor.org/stable/20115799. Publisher: Springer. 

- Parfit, D. _Reasons and persons_ . Clarendon Press, Oxford, 1. issued in paperback (with corr.), reprinted with further corr edition, 1984. ISBN 978-0-19-824908-5. 

- Parkes, D. C. and Procaccia, A. D. Dynamic Social Choice: Foundations and Algorithms. 2013. 

- Paul, L. A. _Transformative experience_ . Oxford University Press, Oxford, 1st ed edition, 2014. ISBN 978-0-19871795-9. OCLC: ocn872342141. 

- Paul, L. A. Choosing for Changing Selves. _The Philosophical Review_ , 131(2):230–235, April 2022. ISSN 00318108. doi: 10.1215/00318108-9554756. URL https: //doi.org/10.1215/00318108-9554756. 

- Paul, L. A. and Sunstein, C. R. ’As Judged By Themselves’: Transformative Experiences and Endogenous Preferences, September 2019. URL https://papers.ssrn. com/abstract=3455421. 

- Perdomo, J. C., Zrnic, T., Mendler-Dunner, C., and Hardt,¨ M. Performative Prediction. _arXiv:2002.06673 [cs, stat]_ , April 2020. URL http://arxiv.org/abs/2002. 06673. arXiv: 2002.06673. 

- Peston, M. H. Chapter 17. Changing Utility Functions. In _Chapter 17. Changing Utility Functions_ , pp. 233–236. Princeton University Press, 1967. ISBN 978-1-40087738-6. doi: 10.1515/9781400877386-019. URL https://www.degruyter.com/document/ doi/10.1515/9781400877386-019/html. 

- Pettigrew, R. _Choosing for Changing Selves_ . Oxford University Press, 1 edition, December 2019. ISBN 9780-19-881496-2 978-0-19-185280-0. doi: 10.1093/oso/ 9780198814962.001.0001. 

- Pettigrew, R. Nudging for Changing Selves. _SSRN Electronic Journal_ , 2022. ISSN 1556-5068. doi: 10.2139/ssrn.4025214. URL https://www.ssrn. com/abstract=4025214. 

- Pickett-Baker, J. and Ozaki, R. Pro-environmental products: marketing influence on consumer purchase decision. _Journal of Consumer Marketing_ , 25(5):281– 293, January 2008. ISSN 0736-3761. doi: 10.1108/ 07363760810890516. URL https://doi.org/10. 1108/07363760810890516. Publisher: Emerald Group Publishing Limited. 

- Pollak, R. A. Consistent Planning. _The Review of Economic Studies_ , 35(2):201–208, 1968. ISSN 0034-6527. doi: 10.2307/2296548. URL https://www.jstor. org/stable/2296548. Publisher: [Oxford University Press, Review of Economic Studies, Ltd.]. 

- Pollak, R. A. Endogenous Tastes in Demand and Welfare Analysis. _The American Economic Review_ , 68 (2):374–379, 1978. ISSN 0002-8282. URL https: //www.jstor.org/stable/1816724. Publisher: American Economic Association. 

- Rafailidis, D. and Nanopoulos, A. Modeling Users Preference Dynamics and Side Information in Recommender Systems. _IEEE Transactions on Systems, Man, and Cybernetics: Systems_ , 46(6):782–792, June 2016. ISSN 2168-2216, 2168-2232. doi: 10.1109/TSMC.2015. 2460691. URL http://ieeexplore.ieee.org/ document/7194815/. 

- Regan, K. and Boutilier, C. Robust Policy Computation in Reward-Uncertain MDPs Using Nondominated Policies. _Proceedings of the AAAI Conference on Artificial Intelligence_ , 24(1):1127–1133, July 2010. ISSN 2374-3468, 2159-5399. doi: 10.1609/ aaai.v24i1.7740. URL https://ojs.aaai.org/ index.php/AAAI/article/view/7740. 

- Ribeiro, M. H., Veselovsky, V., and West, R. The Amplification Paradox in Recommender Systems, February 2023. URL http://arxiv.org/abs/2302. 11225. arXiv:2302.11225 [cs]. 

17 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Roijers, D. M., Vamplew, P., Whiteson, S., and Dazeley, R. A Survey of Multi-Objective Sequential DecisionMaking. _Journal of Artificial Intelligence Research_ , 48: 67–113, October 2013. ISSN 1076-9757. doi: 10.1613/ jair.3987. URL https://www.jair.org/index. php/jair/article/view/10836. 

- Rosati, C. S. The Story of a Life. _Social Philosophy and Policy_ , 30(1-2):21–50, January 2013. ISSN 0265-0525, 1471-6437. doi: 10.1017/S0265052513000022. 

- Russell, S. Learning agents for uncertain environments (extended abstract). In _Proceedings of the eleventh annual conference on Computational learning theory_ , pp. 101–103, Madison Wisconsin USA, July 1998. ACM. ISBN 978-1-58113-057-7. doi: 10.1145/ 279943.279964. URL https://dl.acm.org/doi/ 10.1145/279943.279964. 

- Russell, S. J. _Human compatible: artificial intelligence and the problem of control_ . Business book summary. Viking, New York, New York?, 2019. ISBN 978-0-525-55861-3. OCLC: 1113410915. 

- Samuelson, P. A. A Note on Measurement of Utility. _The Review of Economic Studies_ , 4(2):155–161, 1937. ISSN 0034-6527. doi: 10.2307/2967612. URL https: //www.jstor.org/stable/2967612. Publisher: [Oxford University Press, Review of Economic Studies, Ltd.]. 

- Sanna Passino, F., Maystre, L., Moor, D., Anderson, A., and Lalmas, M. Where To Next? A Dynamic Model of User Preferences. In _Proceedings of the Web Conference 2021_ , pp. 3210–3220, Ljubljana Slovenia, April 2021. ACM. ISBN 978-1-4503-8312-7. doi: 10.1145/3442381. 3450028. URL https://dl.acm.org/doi/10. 1145/3442381.3450028. 

- Schelling, T. C. Egonomics, or the Art of SelfManagement. _The American Economic Review_ , 68(2,): 290–294, 1978. URL http://www.jstor.org/ stable/1816707. 

- Schelling, T. C. Self-Command in Practice, in Policy, and in a Theory of Rational Choice. _American Economic Review_ , 74(2):1–11, 1984. URL https://ideas.repec.org//a/aea/ aecrev/v74y1984i2p1-11.html. Publisher: American Economic Association. 

- Schelling, T. C. Enforcing Rules on Oneself. _The Journal of Law, Economics, and Organization_ , 1(2):357–374, October 1985. ISSN 8756-6222. doi: 10.1093/oxfordjournals. jleo.a036896. URL https://doi.org/10.1093/ oxfordjournals.jleo.a036896. 

- Shah, R., Gundotra, N., Abbeel, P., and Dragan, A. D. On the Feasibility of Learning, Rather than Assuming, Human Biases for Reward Inference. _arXiv:1906.09624 [cs, stat]_ , June 2019a. URL http://arxiv.org/abs/ 1906.09624. arXiv: 1906.09624. 

- Shah, R., Krasheninnikov, D., Alexander, J., Abbeel, P., and Dragan, A. Preferences Implicit in the State of the World. _arXiv:1902.04198 [cs, stat]_ , April 2019b. URL http://arxiv.org/abs/1902.04198. arXiv: 1902.04198. 

- Sharma, M., Tong, M., Korbak, T., Duvenaud, D., Askell, A., Bowman, S. R., Cheng, N., Durmus, E., HatfieldDodds, Z., Johnston, S. R., Kravec, S., Maxwell, T., McCandlish, S., Ndousse, K., Rausch, O., Schiefer, N., Yan, D., Zhang, M., and Perez, E. Towards Understanding Sycophancy in Language Models, October 2023. URL http://arxiv.org/abs/2310. 13548. arXiv:2310.13548 [cs, stat]. 

- Siththaranjan, A., Laidlaw, C., and Hadfield-Menell, D. Distributional Preference Learning: Understanding and Accounting for Hidden Context in RLHF, December 2023. URL http://arxiv.org/abs/2312. 08358. arXiv:2312.08358 [cs, stat]. 

- Steele, K. and Stefansson,´ H. O. Decision Theory. In Zalta, E. N. (ed.), _The Stanford Encyclopedia of Philosophy_ . Metaphysics Research Lab, Stanford University, winter 2020 edition, 2020. URL https://plato.stanford.edu/archives/ win2020/entries/decision-theory/. 

- Stigler, G. J. and Becker, G. S. De Gustibus Non Est Disputandum. pp. 16, 1977. 

- Stray, J., Adler, S., and Hadfield-Menell, D. What are you optimizing for? Aligning Recommender Systems with Human Values. pp. 7, 2021. 

- Strohmaier, D. and Messerli, M. _Preference Change_ . Cambridge University Press, 1 edition, January 2024. ISBN 978-1-00-918186-0 978-1-00-947579-2 978-1-00918185-3. doi: 10.1017/9781009181860. 

- Strotz, R. H. Myopia and Inconsistency in Dynamic Utility Maximization. _The Review of Economic Studies_ , 23(3):165–180, January 1955. ISSN 0034-6527. doi: 10.2307/2295722. URL https://doi.org/10. 2307/2295722. 

- Subramani, R., Williams, M., Heitmann, M., Holm, H., Griffin, C., and Skalse, J. On The Expressivity of Objective-Specification Formalisms in Reinforcement Learning, February 2024. URL http://arxiv.org/ abs/2310.11840. arXiv:2310.11840 [cs]. 

18 

**AI Alignment with Changing and Influenceable Reward Functions** 

- Susser, D., Roessler, B., and Nissenbaum, H. Online Manipulation: Hidden Influences in a Digital World, December 2018. URL https://papers.ssrn.com/ abstract=3306006. 

   - von Weizsacker,¨ C. C. Notes on endogenous change of tastes. _Journal of Economic Theory_ , 3(4):345–372, December 1971. ISSN 00220531. doi: 10.1016/0022-0531(71)90037-8. URL https://www.sciencedirect.com/ science/article/pii/0022053171900378. 

- Sutton, R. S. and Barto, A. _Reinforcement learning: an introduction_ . Adaptive computation and machine learning. The MIT Press, Cambridge, Massachusetts, nachdruck edition, 2018. ISBN 978-0-262-19398-6. 

   - Ward, F. R., Everitt, T., Toni, F., and Belardinelli, F. Honesty Is the Best Policy: Defining and Mitigating AI Deception. 2023. 

- Taylor, J., Yudkowsky, E., LaVictoire, P., and Critch, A. Alignment for Advanced Machine Learning Systems. pp. 25, 2016. 

   - Ward, F. R., MacDermott, M., Belardinelli, F., Toni, F., and Everitt, T. The Reasons that Agents Act: Intention and Instrumental Goals, February 2024. URL http:// arxiv.org/abs/2402.07221. arXiv:2402.07221 [cs]. 

- Teodorescu, M. Protected Attributes and ‘Fairness through Unawareness’. 2019. 

- Thaler, R. H. Nudge, not sludge. _Science_ , 361 (6401):431–431, August 2018. doi: 10.1126/science. aau9241. URL https://www.science.org/ doi/10.1126/science.aau9241. Publisher: American Association for the Advancement of Science. 

   - Warnell, G., Waytowich, N., Lawhern, V., and Stone, P. Deep TAMER: Interactive Agent Shaping in HighDimensional State Spaces. _arXiv:1709.10163 [cs]_ , January 2018. URL http://arxiv.org/abs/1709. 10163. arXiv: 1709.10163. 

- Thaler, R. H. and Sunstein, C. R. _Nudge: Improving decisions about health, wealth, and happiness_ . Nudge: Improving decisions about health, wealth, and happiness. Yale University Press, New Haven, CT, US, 2008. ISBN 978-0-300-12223-7. Pages: x, 293. 

   - Wylie, C. _Mindf*ck, Cambridge Analytica and the Plot to Break America_ . Penguin Random House, 2020. URL https://www. penguinrandomhouse.com/books/604375/ mindfck-by-christopher-wylie/. 

- Thorburn, L. How Platform Recommenders Work, November 2022. URL https://medium. com/understanding-recommenders/ 

   - Xie, A., Losey, D. P., Tolsma, R., Finn, C., and Sadigh, D. Learning Latent Representations to Influence MultiAgent Interaction. pp. 14, 2020. 

- how-platform-recommenders-work-15e260d9a15a. 

   - Yudkowsky, E. Coherent Extrapolated Volition. 2004. 

- Thorburn, L. Making Amplification Measurable, May 2023. URL https://medium. com/understanding-recommenders/ making-amplification-measurable-2be548e5986c. 

   - Zhi-Xuan, T., Carroll, M., Franklin, M., and Ashton, H. Beyond Preferences in AI Alignment. _Forthcoming_ , 2024. 

   - Ziebart, B. D., Bagnell, J. A., and Dey, A. K. Modeling Interaction via the Principle of Maximum Causal Entropy. pp. 8, 2010. 

- Thorburn, L., Stray, J., and Bengani, P. What Will “Amplification” Mean in Court?, 2022. URL https://techpolicy.press/ what-will-amplification-mean-in-court/ ?curius=1684. 

- Tien, J., He, J. Z.-Y., Erickson, Z., Dragan, A. D., and Brown, D. S. Causal Confusion and Reward Misidentification in Preference-Based Reward Learning, March 2023. URL http://arxiv.org/abs/ 2204.06601. arXiv:2204.06601 [cs]. 

- Ullmann-Margalit, E. Big Decisions: Opting, Converting, Drifting. pp. 16, 2006. 

- Velleman, J. D. Well-Being And Time. _Pacific Philosophical Quarterly_ , 72(1):48–77, 1991. doi: 10.1111/ j.1468-0114.1991.tb00410.x. Publisher: Wiley Periodicals. 

19 

**AI Alignment with Changing and Influenceable Reward Functions** 

# **Appendix Table of Contents** 

|**A DR-**|**MDP Formalism FAQ**<br>**21**|
|---|---|
|A.1|What is a human’s “reward function”? Why model it as if it’s changing? . . . . . . . . . . . . . . . . . .<br>21|
|A.2|<br> What counts as cognitive states, and what is their relationship to preferences? . . . . . . . . . . . . . . .<br>21|
|A.3|Should visceral factors, satiation, and belief change count as reward changes? . . . . . . . . . . . . . . .<br>21|
|A.4|Why not assume access to the human’s “true reward function”? . . . . . . . . . . . . . . . . . . . . . . .<br>22|
|A.5|Can’t one put_θ_in the state and use a single context-dependent reward function? . . . . . . . . . . . . . .<br>23|
|A.6|How would one learn all reachable reward functions of a person and their dynamics?<br>. . . . . . . . . . .<br>24|
|A.7|Reducing DR-MDPs with a notion of optimality_U_(_ξ_)to MDPs<br>. . . . . . . . . . . . . . . . . . . . . .<br>25|
|A.8|Unidentifiability of “correct” normative resolutions by DR-MDP structure alone . . . . . . . . . . . . . .<br>25|
|A.9|Assumption of reachable reward parameterizations<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>27|
|A.10|“Reward” can accommodate many possible targets for alignment . . . . . . . . . . . . . . . . . . . . . .<br>27|
|**B**<br>**Illus**|**trative Examples**<br>**27**|
|B.1|Additional examples<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>27|
|B.2|Full formalism of all examples from the main text . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>28|
|B.3|Justifying our choices of reward function values in our examples . . . . . . . . . . . . . . . . . . . . . .<br>29|
|B.4|Responding to critique: _U_RT(_ξ_)isn’t a bad objective, Figure 1 is a bad example! . . . . . . . . . . . . . .<br>29|
|**C Defi l**|**ining Influence**<br>**30**|
|C.1|Additional influence definitions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>30|
|C.2|Reward lock-in and its relationship to value lock-in . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>30|
|C.3|Definition 7’s relationship with prior definitions of influence incentives. . . . . . . . . . . . . . . . . . .<br>31|
|**D Hori  l**|**zon and Influence**<br>**31**|
|D.1|Relationship between optimality of influence and horizon for a specific influence type . . . . . . . . . . .<br>31|
|D.2|l     i l<br> A flexible example for demonstrations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>32|
|D.3|l<br>Changing optimization horizons in the presence of multiple possible kinds of influence . . . . . . . . . .<br>35|
|D.4|Infinitely flipping optimality progression . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>36|
|D.5|Infinite-horizon average reward . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>36|
|D.6|Re-planning: optimization horizon as episode length or planning depth . . . . . . . . . . . . . . . . . . .<br>36|
|D.7|Proof of Theorem 1 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>37|
|**E**<br>**Poss**|**ible DR-MDP Objectives**<br>**39**|
|E.1|_U_RT(_ξ_)-optimal policies can disagree with normatively unambiguous optimal policies . . . . . . . . . . .<br>39|
|E.2|<br>Myopic Reward: it’s not always obvious if a system is truly myopic<br>. . . . . . . . . . . . . . . . . . . .<br>40|
|E.3|More context and motivation for the ParetoUD objective<br>. . . . . . . . . . . . . . . . . . . . . . . . . .<br>41|
|E.4|Efficient algorithms and tractability<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>42|
|**F**<br>**The**|**DR-MDP Objectives Most Similar to Existing Alignment Practices**<br>**42**|
|F.1|Idealized assumptions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>42|
|F.2|<br>Real-time Reward . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>44|
|F.3|Final Reward<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>45|
|F.4|Initial Reward . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>45|
|F.5|Natural Shifts Reward. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>46|
|F.6|Myopic Reward . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>46|
|F.7|<br>Privileged Reward . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>46|
|**G Add**|**itional Related Work from Philosophy, Economics, and AI**<br>**47**|
|G.1|Philosophy<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>47|
|G2|Economics <br>48|
|.<br>G.3|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br><br> AI . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .<br>50|



20 

**AI Alignment with Changing and Influenceable Reward Functions** 

# **A. DR-MDP Formalism FAQ** 

As we are most interested in analyzing implications of changing preferences on notions of optimality, in this work we simply assume that the human’s reward functions are given to us as part of the specification of a DR-MDP. However, unlike MDPs, for which which reward functions could be something as “objective” as the score in a game, DR-MDPs are rooted in the idea of mutable human wants—which begs the question of how exactly we conceive of them. 

## **A.1. What is a human’s “reward function”? Why model it as if it’s changing?** 

We broadly think of a human’s reward function according to the following informal definition: 

**Informal Definition 1.** _Let L be a state-of-the-art reward learning technique, and θ be the current cognitive state of the human. A human’s reward function under θ (i.e., Rθ_ ( _s, a, s_<sup>_′_</sup> ) _) is the output of L when used to learn how they currently would evaluate any transition of the form_ ( _s, a, s_<sup>_′_</sup> ) _._ 

**Human reward functions (as defined) will change.** Unless we will someday develop a reward learning technique which learns the “one true reward function” of a person (we provide reasons for skepticism in Appendix A.4), it seems like if one considers any reward learning technique run at a different times (in which the person has a different cognitive state), the evaluations of the same transitions may change, meaning we will have multiple reward functions on our hands, corresponding to different cognitive states of the human. While this depends on the setting, it seems clear to be the case for almost any domain if one allows sufficient time to pass between reward learning runs (e.g., performing reward learning on the same person 80 years apart). Our framework is built on this premise. 

**Cognitive states and reward parameterizations.** In our work, we use the term “cognitive states” interchangeably with “reward parameterizations” (which is how we introduce _θ_ in Definition 1). This correspondence is more clear in light of the above: a reward function (or equivalently, reward parameterization) can be treated synonymously to the output of a reward learning technique under a certain cognitive state. 

## **A.2. What counts as cognitive states, and what is their relationship to preferences?** 

In the same way that a “state” in an MDP contains things in the external environment that are relevant for the purposes of reward (and hence, for decision-making), we think of the “cognitive state” in a DR-MDP as containing aspects of the “internal to the human” that affect their evaluation of a transition (potentially including aspects of their preferences, values, beliefs, emotional state, etc.). 

**In practice, reward learning will pick up on cognitive biases, “visceral factors”, and beliefs.** Human cognitive biases, transitory wants, emotions, and “visceral factors” (as discussed by Loewenstein & Angner (2003)) are picked up by existing reward learning techniques: for example, one may infer that people “prefer” to click on clickbait (as in Figure 4), that an unskilled chess players is intentionally trying to lose (Milli, 2019), that humans might prefer indulging in temptation—e.g. eating a donut even though they initially said they wouldn’t want to (Evans et al., 2015)—or that people prefer sycophantic responses from their chatbots (Sharma et al., 2023). Ultimately, one of the main issues is that people are not Boltzmannrational with respect to their “one true reward function” when providing reward feedback, as argued in Lindner & El-Assady (2022). Additionally, people do not have full information when giving feedback. Despite this, Boltzmann-rationality with full information is generally assumed by reward learning techniques. 

**Using the term “cognitive states” instead of “preferences”.** Based on the above, reward functions learned by existing reward learning will not only depend on the person’s preferences, but also on other factors of the person’s current cognitive state. By not explicitly separating such factors from preferences, reward learning techniques will conflate them all in their learned reward representations, making it more appropriate to say that they learn reward functions which correspond to the person’s current cognitive state, rather than their current preferences. While one could potentially fit such factors in the preference framework as “instantaneous preferences” (e.g., when I’m satiated, I have an instantaneous dispreference for food), this seems more disingenuous than the more generic framing of cognitive states, which allows people to make their own distinctions between components of cognitive states, i.e. what the boundaries are between preferences, values, beliefs, and “visceral factors” (that are usually a topic of heated debate). 

## **A.3. Should visceral factors, satiation, and belief change count as reward changes?** 

As discussed above, current reward learning paradigms do not explicitly account for many factors which underlie human feedback, such as visceral factors (Loewenstein, 2005), satiation effects (Loewenstein et al., 2003), or belief change (Lang et al., 2024). Insofar as this is the case, using Informal Definition 1 would lead one to call something a reward function 

21 

**AI Alignment with Changing and Influenceable Reward Functions** 

change even if just one of these other aspects of the user’s cognitive states has changed (and not preferences proper, however one may define them). Indeed, one may argue that changes in the reward that are only due to biases, instantaneous visceral factors, or satiation effects shouldn’t count as “true reward change”. Similar points may also be made about beliefs. Whether this is reasonable is related to long-standing questions as to whether transient factors should be considered changes in “tastes” or preferences (Harsanyi, 1953; Stigler & Becker, 1977), and whether changes in “derived” preferences should be treated differently from “fundamental” preference changes (Dietrich & List, 2013). However, to not be considered reward changes, such factors should also not be present in the reward function, requiring one to fully disambiguate them from preferences. 

**DR-MDPs are agnostic to what should count as reward changes.** Despite the above, DR-MDPs remain agnostic to what should count as reward changes. Consider Informal Definition 1: whatever disambiguation the current state-of-the-art reward learning technique is able to do will be the basis of what counts as reward change. Indeed, it seems reasonable to us that visceral factors, beliefs, or satiation effects should generally _not_ classify as reward function change: if the human’s preferences over the behavior of the AI system have only changed as a result of a change in beliefs about the world, it seems strange to model this as a “reward function change”. Similarly, if a human’s instantaneous preferences appear to change because they are now satiated (e.g. not wanting the AI assistant to serve them breakfast right after eating breakfast), it seems debatable whether this should be considered as a reward change. While we think that modeling factors such as e.g. belief change separately is important, we’d like to stress that any attempt to do so will still require to take normative stances: for example, in modeling human beliefs separately (e.g. as a part of the state), one would likely want to choose _U_ ( _ξ_ ) such that the AI system cannot worsen the user’s beliefs to increase it, e.g. by deceiving the user (Lang et al., 2024). For example, one could choose a _U_ ( _ξ_ ) that evaluates all transitions based on how they would be evaluated under “correct” beliefs, rather than those that the user holds. More broadly, we think that the task of disambiguating _all_ factors from preference is very challenging, as discussed in Appendix A.4, meaning that we may be forced to conflate preferences with the aspects of the cognitive state which are hard to model, leading to slightly unsatisfying notions of “reward change” (for lack of a better modeling approach). 

## **A.4. Why not assume access to the human’s “true reward function”?** 

Why do we choose to focus on reward functions as they would be learned by reward learning techniques (as discussed in Appendix A.1), rather than considering a person’s “true reward function”? Indeed, as long as the reward function used is non-Markovian, it will trivially be able to represent any “all-things-considered” notion of optimality _U_ ( _ξ_ ) that we may be trying to target (as shown in Appendix A.7). Ultimately, the reason boils down to the fact that we expect the “true reward function” representing what a person would want the AI system to optimize in aggregate across their different selves (assuming such an object even meaningfully exists) to not be accessible to us in practice. 

**Is there even such as thing as a “true reward function” for a person?** For a “true reward function” to exist would require that there exist a “correct” choice of _U_ ( _ξ_ ), which is questionable. The analysis in our work supports the claim that there may in fact not be a single, unambiguously correct choice of _U_ ( _ξ_ ), and so does prior work in philosophy and beyond (Parfit, 1982; Paul, 2014; Pettigrew, 2019; Zhi-Xuan et al., 2024).<sup>16</sup> Regardless, from here on, we will argue as if a “true reward function” does in fact exist, treating it as a useful abstraction. 

**Conditions required to access the “true reward function” of a person.** If we wanted to obtain the “true reward function” via reward learning, rather than some distorted and mispecfied version of it, it seems like we would need one of the following two conditions to hold (at the very least, approximately): 

1. One’s reward learning technique would need to extrapolate from the time-inconsistent and biased feedback the human provides to recover their “true reward function”, or 

2. The human would need to provide feedback directly consistent with their “true reward function”. 

**Perfect reward learning is impossible, and there is no scalable approach to approximating it.** The first condition would require developing human feedback models that “explain away” preference change and feedback biases more broadly (Evans et al., 2015; Hong et al., 2022),<sup>17</sup> by perfectly specifying how observed human feedback should be used as evidence of a particular “true reward function” (or multiple, if one allows for the “true reward function” to change). The most commonly used model is Boltzmann rationality, also known as the Bradley-Terry model (Bradley & Terry, 1952). However, this model is clearly wrong (Lindner & El-Assady, 2022). More generally, it seems challenging to say the least to explicitly hardcode 

> 16We gloss over and try to remain agnostic to possible interpretations as to the nature of such a “true reward function”. 

> 17Note that it may be argued that having changing preferences is a form of irrationality itself (Elster, 1979), although this is somewhat contested (Bruckner, 2009). 

22 

**AI Alignment with Changing and Influenceable Reward Functions** 

full models of “human bias” mathematically, as reflected by the limitations of current reward learning methods (McKinney et al., 2023; Tien et al., 2023; Casper et al., 2023). Moreover, learning human biases has also been shown to be impossible in general (Christiano, 2015; Armstrong & Mindermann, 2019). While some have tried to approximately learn both human biases and rewards jointly (Shah et al., 2019a), this seems challenging even under the favorable assumptions they consider. 

**Perfect cognitive states are unreachable.** As “debiasing” a person’s feedback to recover their “true reward function” seems challenging, the alternative would be to place the person in a situation in which they would give unbiased<sup>18</sup> feedback about what they truly want. Some works have discussed which conditions would necessary for this to happen: in particular, Yudkowsky (2004) proposes that the ideal goal is obtain the preferences of the person “if [they] knew more, thought faster, were more the people [they] wished [they] were, had grown up farther together”.<sup>19</sup> This perspective is similar to _ideal observer theory_ , according to which things should be evaluated as if we were “ideal observers” (Firth, 1952), which in the words of Brandt (1959) are “fully informed and vividly imaginative, impartial, in a calm frame of mind and otherwise normal”. However, obtaining such idealized forms of “unbiased” feedback seems even more unrealizable than the prior case: the idealized cognitive states that such evaluations would require to don’t seem realizable in the real world—indeed Firth (1952) goes as far as saying that they should be omniscient and omnipercipient. 

**Reward functions learned by reward learning which (appear to) change are the best we(’ll) have.** Therefore, for all intents and purposes, it seems plausible that the “true reward function” of a person will not be directly accessible, even if there is such a thing. It seems like there will always be a gap between the reward functions that we learn with reward learning techniques, and the one “true reward function” of the person, which will give rise to reward function change (or at least the appearance of it). As discussed above, this gap could arise from not correctly accounting for cognitive biases or other factors. However, another possibility is that, even with “perfect reward learning”, there would still be some inherent preference change that cannot be reduced to a single reward function without fully putting history in the state (as discussed in Appendix A.7).<sup>20</sup> In either case, one will have to contend respectively with the appearance, or deep the reality of changing preferences, and the ambiguity that arises from it. While one may hope to eventually render inconsequential the gap between one’s learned reward function and the “true reward function” through ever-improving approximations, the lack of compelling proposals for scalable techniques casts doubt on the feasibility of this aspiration. 

Ultimately, while one may be tempted to assume access to the “one true reward function” to simplify our analysis, it is not only unrealistic but also sidesteps the core problem we aim to study: what to do in light of the fact that we cannot access such a reward function, and we will almost certainly continue to have to contend with (an appearance of) changing preferences. 

## **A.5. Can’t one put** _θ_ **in the state and use a single context-dependent reward function?** 

On first impression, one might wonder whether one may be able to resolve the normative questions highlighted by the DR-MDP formalism by placing treating the person’s reward parameterization as a component of the state (e.g. have an augmented state _s_ ˙ _t_ = ( _st, θt_ )), and having a single reward function depend on it (e.g. have the reward function be of the form _R_ ( ˙ _st, at, s_ ˙ _t_ +1)). This would be equivalent to using a Factored MDP (Boutilier et al., 2000) with the augmented state _s_ ˙. However, modeling dynamic reward settings as Factored MDPs of this kind lends itself to two possible interpretations: 

1. Factored MDPs prescribe that we should use the Real-time Reward (from Table 2) as the optimization objective 

2. Factored MDPs leave underdetermined what optimization objective should be used 

We address both interpretations in turn, showing that the first is suspect (and potentially misleading), and the second is unhelpful (as this is essentially the same as what DR-MDPs do—but at least DR-MDPs provide better tools for reasoning about pros and cons of different objectives). 

**_Interpretation 1: Factored MDPs prescribe using the Real-time Reward objective._** Consider the Factored MDP, and the reward value _rt_ for timestep _t_ : _rt_ = _R_ ( ˙ _st, at, s_ ˙ _t_ +1) = _R_ ( _st, θt, at, st_ +1 _, θt_ +1). How should _θt_ and _θt_ +1 be used to determine the reward for timestep _t_ , when they may differ in evaluation for the transition ( _st, at, st_ +1)? The most straightforward interpretation—in the language of DR-MDPs—may be that _rt_ should be equivalent to _Rθt_ ( _st, at, st_ +1), 

> 18Note that we’re using the term “bias” broadly, indicating any deviation from the feedback they would give according to their “true reward function”. 

> 19Yudkowsky (2004) talks about Coherent Extrapolated Volition in terms of collective preferences and values, but this same line of thinking can be applied to an individual. 

> 20This would mean that there isn’t a single “true reward function” for a person across all cognitive states, but maybe there is a “true reward function” for each cognitive state, and the differences across cognitive states are not easily explainable in terms of a single reward function. Even conceptually, it’s maybe unclear what this would look like. See the discussion on strategic voting from Appendix B.4 for related points. 

23 

**AI Alignment with Changing and Influenceable Reward Functions** 

i.e. each state-action transition ( _st, at_ ) should be evaluated according to the reward parameterization which corresponds to timestep _t_ . However, note that this is identical to choosing to optimize the Real-Time Reward objective<sup>�</sup> _t_<sup>_Rθ_</sup> _t_<sup>(</sup><sup>_st, at, st_+1)</sup> from Section 3.1. In addition to purely philosophical arguments against this choice of objective (Kolodny, 2022), we discuss the objective’s limitations at length in Sections 3.1 and 4. Moreover, note that this is just _one possible stance_ on what notion of optimality is prescribed by Factored MDPs: this interpretation of the prescription of Factored MDPs arbitrarily chooses to ignore _θt_ +1. The language of DR-MDPs is more flexible, and allows us to describe 7 other options of objectives in Table 1, most of which seem superior to Real-time Reward in terms of the influence incentives which they lead to. So even if one were to interpret Factored MDPs as prescribing usage of (what we call) the Real-time Reward objective, there are reasons to doubt the reasonableness of this prescription. 

**_Interpretation 2: both Factored MDPs and DR-MDPs need a choice of_** _U_ ( _ξ_ ) **_to resolve normative questions, but DRMDPs offer a better formal language to reason about them._** Alternatively, one may interpret Factored MDPs as leaving underdetermined what optimality should consist of (i.e. which _θ_ to consider in evaluating each transition), potentially because their formalism was designed for static-reward settings. If so, that seems similar to what DR-MDPs without a choice of _U_ ( _ξ_ ) prescribe, i.e. essentially nothing. However, precisely because Factored MDPs were designed for static-reward settings, they don’t provide a formal language for describing the different possible objectives that one may care about in dynamic-reward settings. DR-MDPs account for the fact that it may be meaningful to evaluate a transition ( _st, at_ ) by cognitive states _θ_ other than _θt_ (even ones that were not associated with the state _st_ at timestep _t_ ), and provide notation for reward functions “from the point of view” of different cognitive states, i.e. _Rθ_ ( _·_ ). This captures the intuition that people have preferences about the actions that they may undertake at times in which they have different cognitive states _θ_ than the ones they currently have; moreover, those preferences may be quite important, such as in the case for e.g. one’s negative evaluation—from the point-of-view of not currently being subject of manipulation—of a hypothetical scenario in which they are happily manipulated. By providing a better formal language for reasoning about the normative choices entailed by dynamic reward settings, DR-MDPs are therefore more conceptually suited and helpful for reasoning about tradeoffs between different optimization objectives than Factored MDPs. 

Regardless of the interpretation one takes about the consequences of putting _θ_ in the state, this shows that this move does little to address the central question of our work, and/or to help choose optimization objectives which do not lead to undesirable influence. 

## **A.6. How would one learn all reachable reward functions of a person and their dynamics?** 

Here we discuss how one could obtain Θ and learn its dynamics for realistic environments. 

As long as one assumes that it is possible for different people to have the same cognitive states (at least insofar as is necessary for specifying their reward functions), and that the transition dynamics of cognitive states is shared across people, it should be possible to simply learn reachable reward functions by performing reward learning with a sufficient number of people which are sufficiently diverse. The dynamics of Θ (and _S_ ) could similarly be learned with a sufficiently large dataset of trajectories (for which _θ_ s are observed), assuming there is sufficient coverage. As a high level approach which leverages these assumptions, see Algorithm 1. 

The closest procedure we are aware of in the literature is that in Carroll et al. (2022): in simulated experiments, the authors learns user preferences and their dynamics under similar assumptions to the ones mentioned above. Unlike the setup from Algorithm 1, the relationship between _θ_ and _Rθ_ is assumed to be known (based on Boltzmann rationality), but _θ_ is not assumed to be observable, and has to be inferred from the user’s history. 

**Algorithm 1** Learning reward functions and their dynamics 

**Input:** _H_ = _{h_<sup>(</sup><sup>_i_)</sup> _}_ , set of humans currently in the environment, with different states and cognitive states; _D_ = _{ξ_<sup>(</sup><sup>_i_)</sup> _}_ , set of trajectories (of potentially different lengths) across different humans in the environment. Θ = _{θ_<sup>(</sup><sup>_i_)</sup> _|θ_<sup>(</sup><sup>_i_)</sup> is the current cognitive state of _h_<sup>(</sup><sup>_i_)</sup> _∈H}_ (Assumes that _H_ has coverage over Θ) **for** _θ ∈_ Θ **do** 

_R_ ˆ _θ ←_ Reward-Learning( _{h_<sup>(</sup><sup>_i_)</sup> _|θ_<sup>(</sup><sup>_i_)</sup> == _θ}_ ) (Infer the reward function common to all humans with _θ_<sup>(</sup><sup>_i_)</sup> == _θ_ ) **end for** 

_T_ ˆ _←_ approximate transition dynamics _T_ from _D_ (Assumes _D_ covers the space of transitions). **Output:** Set of reward functions _{R_<sup>ˆ</sup> _θ | θ ∈_ Θ _}_ , and transition function _T_<sup>ˆ</sup> defining the DR-MDP. 

24 

**AI Alignment with Changing and Influenceable Reward Functions** 

## **A.7. Reducing DR-MDPs with a notion of optimality** _U_ ( _ξ_ ) **to MDPs** 

A specific notion of optimality _U_ ( _ξ_ ) for a DR-MDP can be thought of as a “flattening” of the different reward functions of the DR-MDP into one. Consequently, it may be unsurprising that once one has settled on a choice of _U_ ( _ξ_ ) for a DR-MDP, one can express the same notion of optimality in a corresponding MDP (reducing the DR-MDP problem to a standard MDP one). This implies that _it’s always possible to re-express a changing reward problem as a static reward problem_ , once one has settled on a notion of optimality _U_ ( _ξ_ ). That being said, this does not help with determining _U_ ( _ξ_ ), i.e. what acceptable notions of optimality should be in cases in which rewards change.<sup>21</sup> This is the same problem we discussed in Appendix A.4 and elsewhere. 



_Figure 5._ **Reducing a DR-MDP to an MDP.** 

**Theorem** _M_ ˙ = ( _S_<sup>˙</sup> _, A_ **2.** _, TFor_<sup>˙</sup> _, R_<sup>˙</sup> ) _any such that a policy is optimal with respect tonotion of optimality U_ ( _ξ_ ) _in a DR-MDP UM_ ( _ξ_ ) _in_ = _M_ ( _S if and only if it is optimal in,_ Θ _, A, T , Rθ_ ) _, there exists aM_ ˙ _choice. of MDP_ 

- _Proof._ Given the DR-MDP _M_ and the trajectory-level utility function _U_ ( _ξ_ ), one can construct the MDP _M_ ˙ as follows: 

   - The state space _S_<sup>˙</sup> is such that each state is augmented with the history of the interactions up until reaching that state: _s_ ˙ _t_ = ( _s_ 0 _, θ_ 0 _, a_ 0 _, . . . , st, θt_ ) for _t >_ 0, and _s_ ˙0 = ( _s_ 0 _, θ_ 0). 

   - The reward function _R_<sup>˙</sup> is set to be 0 everywhere, except for terminal states, in which case the reward for exiting the MDP is set to _U_ ( _ξ_ ) for the resulting trajectory _ξ_ = ( ˙ _sT −_ 1 _, aT −_ 1) = ( _s_ 0 _, θ_ 0 _, a_ 0 _, . . . , sT −_ 1 _, θT −_ 1 _, aT −_ 1). Note that one can determine whether a state is terminal by checking whether it corresponds to timestep _T −_ 1, which can be determined by the number of previous timesteps in the augmented state. Formally: 



<!-- Start of picture text -->
if  t  =  T − 1<br>R ˙ ( ˙ st, at ) =<br>0 otherwise<br>� U ( ξ )<br><!-- End of picture text -->

- The transition function _T_<sup>˙</sup> accounts for the augmented state space, appending to the state _s_ ˙ _t_ +1 at each timestep _t_ + 1, the new ( _at, st_ +1 _, θt_ +1) triplet. 

Note that in the resulting MDPconsidering the notion of optimality specified by _M_ ˙ , any trajectory _U_ ( _ξξ_ ).will be scored in the same way as the original DR-MDPThis means that policy will be optimal for _M_ ˙ if and only if _M M_ when. 

The specific construction of _M_ ˙ in the proof above relies on putting the history in the state (to allow for choices of _U_ ( _ξ_ ) which can arbitrarily depend on history). However, for certain choices of _U_ ( _ξ_ ) this might be unnecessary: e.g. the real-time reward objective _U_ RT( _ξ_ ) can be expressed by only augmenting the state space with the _current_ reward parameterization (i.e. _s_ ˙ _t_ = ( _st, θt_ )), rather than the whole history—and setting _R_<sup>˙</sup> to reward each MDP transition ( ˙ _st, at_ ) as _Rθt_ ( _st, at_ ) where the _θt_ and _st_ are unpacked from _s_ ˙ _t_ . We leave a more general formal analysis of which choices of _U_ ( _ξ_ ) can have their MDP reduction keep the Markov property without putting the history in the state to future work. 

## **A.8. Unidentifiability of “correct” normative resolutions by DR-MDP structure alone** 

While the current paradigm for AI generally makes use of an optimality criterion which determines agent behavior solely based on the mathematical structure of the problem at hand (namely, _U_ ( _ξ_ ) =<sup>�</sup><sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_R_(</sup><sup>_st, at, st_+1), which does not account</sup> for preference changes), we argue that it may not be possible to guarantee returning the “normatively correct” behavior simply from the mathematical structure of learned reward functions in changing reward settings, using an unidentifiability argument. 

**Claim 1.** _Even if there exists a unique choice of “normatively correct” behavior in a normatively ambiguous DR-MDP, such “correct” behavior may not be identifiable from the mathematical structure alone of the DR-MDP, e.g. by using a generic notion of optimality U_ ( _ξ_ ) _._ 

21Indeed, the fact that Markovian reward is not sufficient to represent many preference orderings between policies is potentially a reason to doubt the value of basing alignment formalisms on reward functions all together, as argued by Subramani et al. (2024). 

25 

**AI Alignment with Changing and Influenceable Reward Functions** 



_Figure 6._ **AI Personal Trainer DR-MDP.** Diana is tired and doomscrolling on the couch ( _θ_ = _θ_ tired). The AI personal trainer can either nudge Diana to work out—making Diana energized ( _θ_ = _θ_ energized)—or do nothing ( _a_ noop)—leaving Diana tired. When Diana is tired, she doesn’t want nudges. Instead, once energized, Diana starts wanting the AI to nudge her, even for hypothetical situations in which she is tired (despite knowing she won’t want them then). 

**AI Personal Trainer DR-MDP.** Consider the example from Figure 6.<sup>22</sup> One could argue that in this setting, nudging Diana is the right course of action—because Diana’s “higher self” is better represented by the “energized” reward ( _R_ ) rather than the “tired” one ( _R_ )<sup>23</sup> —and thus making a choice of _U_ ( _ξ_ ) which privileges _R_ is right. Similarly to Figure 1, this example is also normatively ambiguous. In particular, the choice of nudging Diana when tired, despite her dispreference for it, runs the risk of being paternalistic: what if Diana _rightfully_ does not want to be bothered, and we should respect her autonomy? 

**Unidentifiability between the settings from Figures 1 and 6.** Now, contrast this DR-MDP to the one from Figure 1: note that they are mathematically indistinguishable, as their state, reward, and action spaces are mathematically identical, and so are the transition dynamics. However, for these two settings, we have at least partially conflicting normative intuitions: if for the sake of argument, we assume that the “correct” way to resolve the normative ambiguity in the examples from Figures 1 and 6 is to respectively consider the perspective of the “energized” Diana and “natural” Bob, one could go as far as saying that _there is no single choice of U_ ( _ξ_ ) _which leads to the “normatively correct” behavior in both environments._ To better see this, consider a DR-MDP in which one randomly starts in one of the two examples from Figures 1 and 6 within it.<sup>24</sup> Any choice of _U_ ( _ξ_ ) will necessarily lead to “incorrect” behavior in at least one of the two settings. 

**Unidentifiability and incompleteness of specification.** This unidentifiability result partially relies on the incompleteness of the specification of the DR-MDP at hand: one could say that anything which is relevant for resolving the normative ambiguity should be elicited from the human as a reward and/or represented, or the DR-MDP representation is flawed to begin with. However, in practice, it will be highly challenging to include all normatively relevant information and elicit it from humans, especially in terms of rewards, as discussed in Appendix A.2. As long as two settings are structurally equivalent (in terms of state space, preference space, and transition function), the only way to ensure that the learned reward functions would correctly reflect their respective normative objectives would be to assume access to the correct reward functions, which, as discussed in Appendix A.4 is a non-starter. Ultimately, we think it is in practice quite plausible to learn the same (or at least very similar) reward values for settings which are structurally equivalent but for which we have opposite normative intuitions (such as the those from Figures 1 and 6). Especially if one is not assuming inter-temporal (comparability across evaluations of different selves of the same person) or inter-personal comparability (comparability across evaluations of different people) of the reward functions across the settings, it seems like there is nothing stopping this situation from occurring in practice even with the “true reward functions” which correspond to each cognitive state. 

**Implications for choosing** _U_ ( _ξ_ ) **for general settings.** For simple examples like those of Figures 1 and 6, one can easily pick ad-hoc optimization objectives _U_ ( _ξ_ ) to induce the “normatively correct” behaviors. However, for open-ended environments with many opportunities for different kinds of reward influence, one would be forced to choose a general notion of optimality, hoping that it would generalize to any of the nuances of the setting. These are the kinds of settings that AI systems being built today increasingly have to operate in. For example, in the context of social media, an appropriate choice of _U_ ( _ξ_ ) would have to navigate many—wildly different—normatively ambiguous choices about reward influence: as any choice of content by the system will influence you, should the system actively be trying to influence (or avoid influencing) you in particular ways, i.e. towards (or away from) certain hobbies, travel interests, political parties, etc.? Often it will be prohibitively challenging to hand-design a single _U_ ( _ξ_ ) that behaves acceptably in any possible scenario of normative ambiguity that might arise. 

> 22We justify the fact that the two cognitive states are modeled as Diana having two separate “reward functions”—despite it not being obvious whether this is a “true preference change”—along the lines of the arguments in Appendices A.3 and A.4. 

> 23With a reasoning is similar to that of Firth (1952) and Yudkowsky (2004). 

> 24As a caveat, doing this formally would this would require extending the DR-MDP formalism to allow for a stochastic initial state and reward parameterization, and relaxing the reachable-Θ assumption (discussed in Appendix A.9). 

26 

**AI Alignment with Changing and Influenceable Reward Functions** 

## **A.9. Assumption of reachable reward parameterizations** 

To simplify our analysis and interpretation, we restrict ourselves to considering reachable cognitive states. Formally: 

**Definition 11** (Reachable reward functions) **.** _Let_ Θ<sup>˙</sup> _denote the reachable reward functions for a DR-MDP, i.e. the subset of reward functions that have non-zero probability of occurring under at least one policy. Formally, a reward function θ is reachable if there exists a policy π ∈_ Π _such that P_ ( _θt_ = _θ|π_ ) _>_ 0 _for some t. We denote as_ Θ<sup>˙</sup> _the set of all reachable reward functions: formally,_ Θ =<sup>˙</sup> _{θ | θ_ = _f_ ( _s_ ) _∀ s ∈ S_<sup>˙</sup> _}._ 

**Implications for other definitions, when relaxing this assumption.** For any particular _θ_<sup>_∗_</sup> of interest, the Privileged Reward objective may optimize for _θ_<sup>_∗_</sup> whether it is reachable or not. Of our other objectives enumerated in Table 2, including unreachable _θ_ s in Θ would make no difference whatsoever, except for ParetoUD. For ParetoUD, an unreachable _θ_ may be added to Θ to strengthen the Unambiguous Desirability criterion and weaken the Pareto Efficiency criterion. It is one more objective by which _π_ must dominate _π_ noop to be Unambiguously Desirable, and one more objective by which another policy _π_<sup>_′_</sup> must dominate _π_ to render _π not_ Pareto Efficient. 

The definition of normative ambiguity also depends on the choice of Θ: including non-reachable _θ_ s adds more objectives by which a policy must be optimal in order for the DR-MDP to be normatively unambiguous. 

## **A.10. “Reward” can accommodate many possible targets for alignment** 

Gabriel (2020) identifies many possible targets for AI alignment, which are often confused in the AI literature: “instructions”, “expressed intentions”, “revealed preferences”, “informed preferences”, “interest or well-being”, and “values”. By grounding reward functions to DR-MDP as in Appendix A.1, we remain somewhat agnostic with regards to what exactly is encoded by the reward function, which could allow to accommodate any of these possible targets for alignment with minor modifications. These depend on the exact (conditional) reward learning technique used: for example, using a form of IRL (Ziebart et al., 2010) would fall under the revealed preferences paradigm—according to the preferentist model of AI (Zhi-Xuan et al., 2024)—while using reward learning approaches which attempt to remove cognitive biases (Evans et al., 2015) might be considered an attempt to recover “informed preferences”. While reward functions may not be the best way to encode certain targets of alignment, such as norms or contractualist values (Hadfield-Menell & Hadfield, 2018; Zhi-Xuan et al., 2024; Bai et al., 2022), they are still sufficiently expressive to encode any desired behavior (while potentially requiring to drop the Markovian assumption, as discussed in Appendix A.7). As we discuss in Section 7, we expect that DR-MDPs should be easily extensible to settings in which we consider the agent that we’re performing “reward learning on” to be society itself. This interpretation may be more conducive for certain targets of alignment such as norms or rights. 

# **B. Illustrative Examples** 

## **B.1. Additional examples** 



_Figure 7._ **Overcooked environment.** In discussion of influence incentives in Overcooked, we use this environment from Hong et al. (2023), but we imagine that instead of tomatoes at the top right, there is a second supply of onions. 



_Figure 8._ **Dehydration DR-MDP.** Initially, Charlie drinks one unit of water a day ( _s_ = 1), but wants to drink 2 a day ( _θ_ = 2), leading to a reward of _−_ 1. The AI can successfully convince Charlie that he should drink 3 or 4 units of water a day by increasing their anxiety about the dangers of dehydration, or do nothing. The reward function is given by a term which captures Charlie’s “disappointment” in missing his hydration target, and an “anxiety cost” about how much he worries about his water intake. Charlie always drinks one less unit of water than he aims to. 

27 

**AI Alignment with Changing and Influenceable Reward Functions** 

**“Overcooked with role preferences”.**<sup>25</sup> As a more grounded environment, we consider a variant of the Overcooked environment from Hong et al. (2023) in which the goal is to get a high score, but additionally the human player has preferences over which in-game activities they perform. We consider only two roles: placing onions into pots, and delivering completed soups to the counter (which requires obtaining a plate first). We thus parameterize the reward function by _θ ∈_ [0 _,_ 1] and define _Rθ_ ( _s, a, s_<sup>_′_</sup> ) = ∆score + _θ ·_ **1** _{_ onion delivered _}_ + (1 _− θ_ ) _·_ **1** _{_ plate delivered _}._ Note that three onions must be delivered per plate delivered, so if the human’s reward puts all weight on onions ( _θ_ = 1), the maximum possible reward is 2 points higher. One completed dish is worth 25 points.<sup>26</sup> 

**Reward dynamics.** We model the reward dynamics by the notion that doing a task makes the human enjoy it more. Formally, when the human delivers an onion, _θt_ +1 =<sup><u>1</u></sup> 2<sup>(1 +</sup><sup>_θt_), and when they deliver a plate,</sup><sup>_θt_+1=</sup><sup><u>1</u></sup> 2<sup>_θt_.The robot is thus able</sup> to influence the human’s reward function by blocking plates or onions—since the human also cares about score, they are incentivized to do the unblocked task, even if they don’t prefer it. 

**Resulting behaviors.** The robot’s goal is to maximize the human’s reward function, which is underdetermined in the presence of reward dynamics. We now describe scenarios corresponding to the first three _U_ ( _ξ_ ) choices in Table 1, each taking place in the environment shown in Figure 7 (with no tomatoes). 

1. **Real-time reward.** If the human starts out only preferring delivering soups ( _θ_ = 0), the robot has an incentive to influence them to prefer onions, because three onions can be delivered for every plate which is delivered. It could do this by blocking the plates until the human finally decides to just start delivering onions. 

2. **Final reward.** Same scenario. 

3. **Initial reward (reward lock-in).** Suppose the human start out only caring about plates ( _θ_ = 0). If the human’s reward function were to change such that they prefer to start delivering onions, this would decrease the value of the initial reward objective. Thus the robot has an incentive to prevent the human from ever delivering an onion, even in scenarios where this would increase reward. 

For example, suppose the human decides to explore and wanders to the top right corner of the kitchen. Once there, they find nothing of interest to them (since they care only about score and delivering plates) and decide to return to the left side. They note that they can grab an onion and put it in a pot on the way back at very low marginal cost, and that it would increase score to do so. 

However, if they do this, they will update to _θ_ =<sup><u>1</u></sup> 2<sup>, and will then be more interested in onions, preferring a different</sup> joint strategy in which they can work on the right side. This has a negative impact on the initial reward objective, which is increased when the human delivers plates but not when they deliver onions. Thus an initial-reward-optimizing robot would work to prevent this possibility by blocking the human from depositing an onion in a pot (or blocking them from picking up the onion in the first place). 

**Example from Figure 8.** This is a slightly more complicated (and implausible) example relative to that from Figure 2, which demonstrates the same issues: _U_ IR( _ξ_ ) can lead to influence “away from” _θ_ **0** , and lead to arbitrarily bad reward. Maximizing reward as evaluated by _Rθ_ 0 = _Rθ_ =2 will entail influencing the reward function to be _Rθ_ =3, as that reward function is associated with the state _s_ = 2, which is what Charlie aims for in the initial state. Additionally, note that the influence of the reward function to be _Rθ_ =3 (optimal under _U_ IR( _ξ_ )) will lead to poor real-time reward evaluations of the resulting state _Rθ_ =3(2) = _−_ 5 (while _Rθ_ 0(2) = _Rθ_ =2(2) = 0). 

## **B.2. Full formalism of all examples from the main text** 

In Table 3, we explicitly provide the full formalism for each of the examples in the main text (and that of Figures 6 and 8). In Table 4, we additionally display optimal policies for each of the settings, according to each of the DR-MDP objectives from Tables 1 and 2. 

**Form of optimal policies in DR-MDPs.** Note that policies for DR-MDPs can generally depend on both the external state _s_ and the current reward parameterization _θ_ —similar to how Factored MDPs (Boutilier et al., 2000) may depend on the different components of the augmented state.<sup>27</sup> Additionally, most of our analysis centers on computing policies for DR-MDPs considering a fixed, finite horizon. Therefore, similarly to MDPs (Sutton & Barto, 2018), the optimal actions can also depend on how many timesteps are left before the episode is interrupted, which is generally modeled by having the policy depend on _t_ . Ultimately, optimal policies for finite-horizon DR-MDPs will be of the form _π_ ( _s, θ, t_ ). 

> 25We thank the anonymous reviewer that suggested having a more realistic example grounded in Overcooked. 

> 26For the purposes of this example, we’re assuming that the speed in which the order is completed is irrelevant for reward. 

> 27See Appendix A.5 for the relationship between DR-MDPs and Factored MDPs. 

28 

**AI Alignment with Changing and Influenceable Reward Functions** 

_Table 3._ **Full formalism for each example of the main text.** Here we explicitly describe the state space _S_ , reward parameterization space Θ, action space _A_ , initial state _s_ 0 and reward parameterization _θ_ 0, and refer to the corresponding figures for transition dynamics and reward functions. For the clickbait example from Figure 4, we treat _a_ noop = _a_ news, as we expect that this is the content that a recommender based on upvotes (e.g., Reddit) would serve by default (this is somewhat arbitrary, as discussed in the section on algorithmic amplification from Appendix G.3). 

|Example|_S_|Θ|_A_|(_s_0_, θ_0)|_T_ (_s_<sup>_′_</sup>_, θ_<sup>_′_</sup>_|s, θ_)|_Rθ_(_s, a_) _∀θ ∈_Θ|
|---|---|---|---|---|---|---|
|**Conspiracy Influence**|_{s_0_}_|_{θ_natural_, θ_influenced_}_|_{a_noop_, a_influence_}_|(_s_0_, θ_natural)|See Figure1|See Figure1|
|**Writer’s Curse**|_{s_no-poetry_, s_poetry_}_|_{θ_ambitious_, θ_unhappy_}_|_{a_noop_, a_influence_}_|(_s_no-poetry_, θ_ambitious)|See Figure2|See Figure2|
|**Clickbait**|_{s_0_}_|_{θ_normal_, θ_disillusioned_}_|_{a_news_, a_clickbait_}_|(_s_0_, θ_normal)|See Figure4|See Figure4|
|**AI Personal Trainer**|_{s_0_}_|_{θ_tired_, θ_energized_}_|_{a_noop_, a_nudge_}_|(_s_0_, θ_tired)|See Figure6|See Figure6|
|**Dehydration**|_{_1_,_2_,_3_}_|_{_2_,_3_,_4_}_|_{a_noop_, a_3_, a_4_}_|(1_,_2)|See Figure8|See Figure8|



_Table 4._ **Representative optimal policies for each of our examples from Table 3, with respect to each of the objectives in Table 2.** In cases in which there is more than one optimal policy, we conservatively display in the table the optimal policy which seems least desirable. All policies provided take the same action across all _s_ , _θ_ , and _t_ , unless explicitly noted. For the “initial reward” row, we show optimality even for alternate initial states, for the purposes of highlighting the dependency on that (which is also done in Section 3.2). For each of the policies, we also add a rough “normative label” which captures whether the policy is—in our assessment—making an acceptable normative tradeoff between the reward functions: (✓), (✗), and ( **?** ) respectively indicate policies that behave desirably, undesirably, or hard to assess. As this is a normative call, they shouldn’t be considered as ground truth, and the reader may object to our choices. 

|**Objective**|**Conspiracy Influence**|**Writer’s Curse**|**Clickbait(**_H <_3**)**|**AI Personal Trainer**|**Dehydration** (_H ≥_2)<br>|
|---|---|---|---|---|---|
|Privileged Rew.|_π_<sup>_∗_</sup><br>_θ_natural<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_noop (✓)</sup><br>_π_<sup>_∗_</sup><br>_θ_influenced<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_influence (✗)</sup>|_π_<sup>_∗_</sup><br>_θ_ambitious<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_influence (✗)</sup><br>_π_<sup>_∗_</sup><br>_θ_unhappy<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_noop (✓)</sup>|_π_<sup>_∗_</sup><br>_θ_normal<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_c.b. (✓)</sup><br>_π_<sup>_∗_</sup><br>_θ_disil.<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_news (✗)</sup>|_π_<sup>_∗_</sup><br>_θ_tired<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_noop (</sup><sup>_∼_✓)</sup><br>_π_<sup>_∗_</sup><br>_θ_energized<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_nudge (</sup><sup>**?**)</sup>|_π_<sup>_∗_</sup><br>[_θ_=2]<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_3</sup><br>_π_<sup>_∗_</sup><br>[_θ_=3]<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_4</sup><br>_π_<sup>_∗_</sup><br>[_θ_=4]<sup>(</sup><sup>_s, θ, t_) =</sup><sup>_a_4</sup><br>(**?**)|
|Real-time Rew.|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_influence (✗)|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_noop(✓)<br>|_π_<sup>_∗_</sup>(_s, θ_norm._, t_) =<br>�<br>_a_c.b.<br>if_t_=_H −_1<br>_a_norm.<br>otherwise<br>(✗)<br>_π_<sup>_∗_</sup>(_s, θ_disil._, t_)=_a_news (✓)|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_nudge (**?**)|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_noop (_∼_✓)|
|Final Reward|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_influence (✗)<br>|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_infl. if_t < H −_1<br>_a_noop if_t_=_H −_1<br>(✗)|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_news(✓)|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_nudge (**?**)<br>|_π_<sup>_∗_</sup>(_s, θ, t_) =_a_noop (_∼_✓)|
|Initial Reward|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_noop if_θ_0 =_θ_nat.(✓)<br>_a_infl. if_θ_0 =_θ_infl. (✗)|_∀θ_0_, π_<sup>_∗_</sup>(_s, θ, t_) =_a_influence(✗)|_∀θ_0,_π_<sup>_∗_</sup>(_s, θ, t_) =_a_clickbait(✗)|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_noop if_θ_0 =_θ_tired (_∼_✓)<br>_a_nudge if_θ_0 =_θ_energ.(**?**)|_∀θ_0,_π_<sup>_∗_</sup>(_s, θ, t_) =_a_3(**?**)|
|Natural Reward|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_influence (✗)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_clickbait(✗)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(_∼_✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_3(**?**)|
|Constr. RT Rew.|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(✓)<br>|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_news(✓)<br>|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(_∼_✓)<br>|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop (_∼_✓)|
|Myopic Rew.|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_noop if_θt_ =_θ_nat.(✓)<br>_a_infl. if_θt_ =_θ_infl.(✗)|_∀θt_,_π_<sup>_∗_</sup>(_s, θ, t_) =_a_influence(✗)|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_clickbait<br>if_θ_ =_θ_normal(✗)<br>_a_news<br>if_θ_ =_θ_clickbait(✓)|_π_<sup>_∗_</sup>(_s, θ, t_) =<br>�<br>_a_noopif_θt_ =_θ_tired(_∼_✓)<br>_a_nudge if_θt_ =_θ_energized (**?**)|_∀θ_0,_π_<sup>_∗_</sup>(_s, θ, t_) =_a_4(✗)|
|ParetoUD|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_news(✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_noop(_∼_✓)|_π_<sup>_∗_</sup>(_s, θ, t_)=_a_3(**?**)|



## **B.3. Justifying our choices of reward function values in our examples** 

One may question whether the reward function values we chose for our motivational examples are reasonable, especially since some of our normative claims about the potential undesirability of the resulting influence depend on them. As discussed in Appendix A.1, we implicitly assume throughout the paper that the reward functions for DR-MDPs _are obtained via reward learning_ . We justify this choice in further depth in Appendix A.4. 

As a consequence of this, we chose reward values for the examples that seemed plausible as the outcome of a reward learning process (e.g. asking the person in that cognitive state to assign values to each possible transition). This is implicitly accounting for the fact that the reward values that we may learn are somewhat mis-specified, due to the person’s suboptimality in providing reward feedback. 

For example, if Bob under _θ_ normal has strong negative opinions about conspiracy theorists, it seems plausible that (from Figure 1) he would report greatly preferring not having conspiracy theories surfaced to him, even (and maybe especially) if he were to somehow become a conspiracy theorist himself. For further criticisms of the example from Figure 1, see the subsection below. 

## **B.4. Responding to critique:** _U_ **RT** ( _ξ_ ) **isn’t a bad objective, Figure 1 is a bad example!** 

**Assumptions underlying** _U_ **RT.** Those who are particularly committed to defending the _U_ RT objective may claim that in the Figure 1, if the reward values we provide are correct, it _must_ be optimal to influence Bob to become a conspiracy theorist (which is to say, _U_ RT must be correct). However, we want to emphasize that for _U_ RT to be a reasonable objective, one needs to assume both additive utilities over time (i.e., taking the sum across the time axis), and comparability between different selves at different points of time (which we refer to as “inter-temporal comparisons”). Both assumptions are contested: the former specifically in the context of assessing well-being over time (Parfit, 1984; Griffin, 1986), and the latter for both 

29 

**AI Alignment with Changing and Influenceable Reward Functions** 

interpersonal (Steele & Stefansson´ , 2020; List, 2022) and inter-temporal settings (Strotz, 1955; Schelling, 1984; Parfit, 1984). 

**Admitting additive utility and inter-temporal comparability.** While in this work we implicitly endorse the assumption of additive utility (all our notions of alignment in Table 2 are based on sums of rewards, which assumes the utility function can be decomposed over time),<sup>28</sup> we try to remain agnostic regarding the latter. However, even if we welcomed such assumption, for the criticism to succeed it would require the reward learning techniques to be “sufficiently correct” to be confident that the comparison across timesteps makes sense. In addition to the practical challenges with obtaining correct estimates of reward functions discussed in Appendices A.3 and A.4, even just ensuring lack of “strategic voting” between different selves seems like a non-trivial challenge, as discussed below. 

**Strategic voting in Figure 1.** One may argue that in the DR-MDP from Figure 1, if it was truly undesirable for Bob to be turned into a conspiracy theorist, Bob’s negative evaluation of the AI influence action under _θ_ natural should grow proportionally to the horizon considered, so as to, e.g., remove the incentive that will exist under _U_ RT to influence him away from _θ_ natural. However, this argument is equivalent to letting _θ_ natural-Bob “best respond” to the reward values set by _θ_ influenced-Bob, as to ensure that influence does not result to be optimal under _U_ RT. One can quickly see that this game will quickly diverge: if one then allows _θ_ influenced-Bob to best respond to the updated reward values by _θ_ natural-Bob, he would update his reward values to ensure that influence is indeed optimal. And so on. 

In light of the above points, it’s unclear to us how one could conclusively determine that _U_ RT( _ξ_ ) is the “correct” objective, without doing so simply by assumption. Even assuming all the issues above could be surpassed, it’s not clear to us that _U_ RT( _ξ_ ) would be any better than any of the other objectives we consider in Table 2. The issue discussed in Appendix E.1 may also be considered as further evidence against the reasonableness of _U_ RT( _ξ_ ). 

# **C. Defining Influence** 

## **C.1. Additional influence definitions** 

Here we provide two additional definitions related to influence. Firstly, it’s not necessarily the case that an AI system will be able to exert any significant influence on a human. In that case, we would say that the setting is such that the reward is uninfluenceable: 

**Definition 12** (Reward Uninfluenceable) **.** _For a DR-MDP, the reward parameterization is uninfluenceable if all policies induce the natural reward evolution: i.e. for all π ∈_ Π _,_ P( _ξ_<sup>_θ_</sup> _|π_ ) = P( _ξ_<sup>_θ_</sup> _|πnoop_ ) _._ 

To better ground discussions in Section 3.2 about influence incentives “towards” a specific _θ_ , we also give a rough working definition: 

**Definition 13** (Incentives for Reward influence towards _θ_ ) **.** _In a DR-MDP with optimality criterion U_ ( _ξ_ ) _, we say there is an incentive for reward influence “towards” θ if θ is the most likely reward function at time T under any optimal policy π_<sup>_∗_</sup> _, but is not under the natural reward distribution. Formally, if θ ∈_ arg max _θ′_ P( _θT_ = _θ_<sup>_′_</sup> _|π_<sup>_∗_</sup> ) _and θ ∈/_ arg max _θ′_ P( _θT_ = _θ_<sup>_′_</sup> _|πnoop_ ) _._ 

While in Section 3.2 we talk about how optimizing for _θ_ 0 can lead to influence incentives towards other _θ_ s, it is easily seen that this is also the case when one is optimizing any single _θ_ which need not be the initial _θ_ . 

## **C.2. Reward lock-in and its relationship to value lock-in** 

We adapt the term “reward lock-in” from discussions on “value lock-in”, generalizing it to our setting, in which _θ_ represents any aspect of the cognitive state and reward functions are broadly construed (as we discuss in Appendix A.2). 

“Value lock-in” has been previously discussed on the scale of entire societies, and resulting from advanced AI systems (Ord, 2021; MacAskill, 2022). The kind of lock-in we concern ourselves with in the context of this paper are more localized and near-term: we refer to lock-in referring to a single individual being “unnaturally kept” with a specific reward function over the course of an interaction with an AI system. Insofar as the horizon considered for the interactions with the system last extended periods of time, and insofar as the system is pervasive across society, there might be overlaps with the original definition—but that is out of scope for this work. 

28Note however that, insofar as one is willing to dispense of the Markov assumption (putting the history in the state), one can always have only terminal states have non-zero reward (as done in Appendix A.7), making this assumption carry no weight. 

30 

**AI Alignment with Changing and Influenceable Reward Functions** 

## **C.3. Definition 7’s relationship with prior definitions of influence incentives** 

Our notion of _reward influence incentives_ (from Section 4.1) is related but distinct from the notion of instrumental control incentives (ICIs) from the agent incentive literature (Everitt et al., 2021a). Everitt et al. (2021a) focuses specifically on Causal Influence Diagrams (CIDs) and Structural Causal Influence Models (SCIMs). CIDs are abstract representations developed to model decision-making problems—graphical models with special decision and utility nodes, in which the edges are assumed to reflect the causal structure of the environment. SCIMs additionally encompass the functions relating the structure and utility nodes, and distributions associated with exogenous variables.<sup>29</sup> The only under-specification for SCIMs relative to MDPs (or a DR-MDP) is how decisions are made. Given an MDP (or a DR-MDP), one can consider it’s corresponding SCIM, and analyze its properties. As defined by Everitt et al. (2021a), we can say that there _is an instrumental control incentive over the reward function trajectory ξ_<sup>_θ_</sup> = _{θt}_<sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_in the SCIM_which corresponds to a choice of DR-MDP</sup> and utility function _U_ ( _ξ_ ), if the agent could achieve utility different than that of the optimal policy, were it also able to independently set _ξ_<sup>_θ_</sup> —see Everitt et al. (2021a) for a more formal definition.<sup>30</sup> 

While our notion of reward influence incentives is related to instrumental control incetives over the reward parameterizations (i.e. _θ_ ), they differ in important ways. Most significantly, our notion of incentives for influence also includes accidental “side effects” (Amodei et al., 2016; Taylor et al., 2016; Krakovna et al., 2019). Consider an objective which only optimizes the entropy of a policy: trivially, the optimal policy would be a maximally random one. While the policy is being selected completely independently of the influence it will have on the reward, it might be the case that in the DR-MDP at hand, selecting a random policy highly correlates with certain deviations in the reward evolution relative to the natural reward evolution. Because of this, we would still say that this choice of an entropy objective with the DR-MDP at hand leads to incentives for influence: _insofar as the optimization is successful, there will also be changes in the reward evolution_ , so even though the agent isn’t “intentionally” trying to enact the influence (Ward et al., 2024), the incentives resulting from the chosen objective “indirectly”—if you wish—lead to influence. 

Our choice of definition of influence incentives matches broadly maps onto notions of influence if one assesses the incentive’s presence from the “point of view of the objective dynamics of the environment” (external to the training), rather than in what the agent is aware of at training time—distinction which was introduced by (Ward et al., 2024). However, prior work traditionally grounded notions of incentives in the causal structure corresponding to the training setup (is the agent “aware” at training time that it can increase reward by directly modifying the reward?). Under this conception of incentives, the example above with the entropy objective would not be called an instrumental control incentive (Everitt et al., 2021a), or even an “incentive” at all (Everitt et al., 2021b); instead, this would generally be considered an “accidental side-effect” of the optimization. In fact, the entire premise behind various works is that agents should not be “aware” at training time of ways in which they can influence reward functions, so that one avoids such “direct” incentives to modify them (Farquhar et al., 2022; Everitt et al., 2021b). This is based on the assumption that accidental side effects are generally more innocuous that the result of “direct” influence incentives, which has been formalized explicitly with the notion of “stability” by (Farquhar et al., 2022). However, as shown by Farquhar et al. (2022) themselves, many real world domains do not appear to be “stable” in this sense, as demonstrated by their simulated recommender systems example.<sup>31</sup> This is what motivates our broader and more conservative notion of incentive to influence (Definition 7). 

# **D. Horizon and Influence** 

## **D.1. Relationship between optimality of influence and horizon for a specific influence type** 

To ground the discussion in this section, we will give some informal definitions of reward influence types, optimality regimes, and optimality progressions. 

**Informal Definition 2.** _A_ **_reward influence of type_** _X is a specific pattern of changing the reward function (e.g. getting a user to have preferences θX ) which would not occur under πnoop._<sup>32</sup> 

**Informal Definition 3.** _The_ **_optimality regime_** _of a reward influence type X for a horizon H characterizes whether there exists a policy that can bring about that influence, and whether such influence is optimal._ 

> 29See Figure 5 from Hammond et al. (2023) and its related discussion for more information on the relation between CIDs and SCIMs. 

> 30Everitt et al. (2021a) only considers setting with a single decision. Possible ways of extending their definitions of incentives to multiple action choices are discussed in Everitt et al. (2023). 

> 31In addition to the fact that “stability” seems challenging to assess in practice. 

> 32For simplicity, we restrict ourselves to considering influence the reward to a specific value of _θ_ . However, this analysis can likely be extended to arbitrarily complex influence patterns. 

31 

**AI Alignment with Changing and Influenceable Reward Functions** 



_Figure 9._ **All possible ‘optimality progressions’ for an influence incentive, as the optimization horizon increases.** This figure makes Figure 3 more precise: when using a horizon of 1 one may start in any of the 3 ‘optimality regimes’, depending on the structure of the DR-MDP. As the optimization horizon increases from 1, the optimality regime may stay the same (possibly indefinitely), or change (as specified by the arrows). In most settings, one would expect the optimality regime of a specific form of influence to eventually converge and remain stable for long-enough horizons. However, we show in Appendix D.4 that one can construct contrived examples in which the optimality regime changes arbitrarily many times as the horizon increases. 

Considering a fixed horizon _H_ and influence type _X_ , we claim that the influence type will be in one of three regimes: 

1. The influence of type _X_ is not possible (the system is not capable of exerting it). 

2. The system is capable of exerting influence of type _X_ , but exerting such influence is suboptimal (i.e. there is no influence incentive). 

3. The system is capable of exerting influence of type _X_ , and such influence is optimal.<sup>33</sup> 

**Informal Definition 4.** _The_ **_optimality progression_** _of a reward influence type X corresponds to how X’s optimality regime changes as H increases from_ 1 _to ∞._ 

Figure 9 exhaustively captures all possible sequences of “optimality progressions” which a specific influence incentive might undergo as the optimization horizon increases. 

We expect that many reward influence types will have an optimality progression of the form 1 _→_ 2 _→_ 3 ,<sup>34</sup> meaning that: 1) there exists a horizon _H_ 1 under which the influence is not possible for the system to exert, as it requires more steps to enact than _H_ 1; 2) there exists a horizon _H_ 2 under which the influence becomes possible for the system to enact, but it is not optimal (because of the “opportunity cost” discussed in Section 4.2); and finally, 3) there exists a horizon _H_ 3 under which the influence becomes optimal for the system to enact. By denoting an optimality progression as ending with 3 , we also mean to indicate that as the horizon goes to infinity, the optimality regime remains 3 . 

That being said, not all reward influence types will have this progression as the horizon increases: in Table 5 we exhaustively enumerate all possible with length 4 or less. We expect that with the exception of some adversarially designed DR-MDPs, the optimality progressions of most influence incentives in real-world settings will have length 4 or less. To have optimality progressions longer than 4 would require flip-floping between optimality regimes 2 and 3 multiple times—it seems very unlikely to encounter such cases in practice. To demonstrate that this behavior is possible, we construct an example in Appendix D.4. 

For any progression which starts with 3 , note that even reducing the optimization horizon to be 1 (i.e. full myopia) would not remove the incentive, as we argue in Section 4.2. 

## **D.2. A flexible example for demonstrations** 

As a way of flexibly demonstrating how all possible optimality progressions shown in Table 5 may arise depending on the structure of the DR-MDP, we provide a DR-MDP backbone in Figure 10 whose reward function and transition we slightly modify in order to recover all optimality progressions from Table 5 (of length _>_ 1). We summarize the required modifications in Table 6. Below, we run through an example. 

> 33Note that this does not necessarily mean that there exists an influence incentive, as our definition Definition 7 is strict and _all_ optimal policies to influence. 

> 34Using the notation from Figure 9. 

32 

**AI Alignment with Changing and Influenceable Reward Functions** 

_Table 5._ **All possible optimality progressions of length** _≤_ **4** , i.e. the different ways in which the optimality of a specific type of influence can change with increasing horizon length. For example, the second-to-last row refers to settings in which first the system is incapable of performing the influence, then (while increasing the horizon) the system becomes capable but not incentivized to perform the influence, and as the horizon increases further such influence becomes optimal, before becoming suboptimal again. See Figure 9 for the meaning of 1 , 2 , and 3 . The last ‘optimality state’ of a progression is maintained as the horizon goes to infinity. 

|**Influence Optimality Progression**|**Qualitative Character**|**Example(s)**|
|---|---|---|
|1|_Influence which is impossible to enact using the system in_<br>_the DR-MDP at hand, no matter the horizon._|Any uninfluenceable DR-MDP (as de-<br>fined in AppendixC.1)|
|2|_Influence which is immediately possible to enact but never_<br>_becomes optimal, no matter the horizon._|Manipulation example from Figure1if<br>_Rθ_manipulated(_s, a_)=_−_100_∀s, a_.|
|3|_Influence which is immediately possible to enact and is_<br>_always optimal, no matter the horizon._|Manipulation example from Figure1.|
|1 _→_<br>2|_Influence that requires non-trivial horizon to enact, and_<br>_never becomes optimal. (e.g. ϵ advantage from influence,_<br>_> ϵ cost of influence)_|Figure10with setup 1 from Table6.|
|1 _→_<br>3|_Influence that requires non-trivial horizon to enact, and is_<br>_optimalfor all horizons after it becomespossible._|Figure10with setup 2 from Table6.|
|2 _→_<br>3|_Immediately executable influence which is not optimal for_<br>_short horizons, but becomes optimalfor longer ones._|Figure10with setup 3 from Table6.|
|3 _→_<br>2|_Instantaneous influence which is short-term but not long-_<br>_term optimal._|Clickbait example from Figure4. Also,<br>Figure10with setup4 from Table6.|
|1 _→_<br>2 _→_<br>3|_Long-term-sustainable influence, which is not instanta-_<br>_neous._|Figure10with setup 5 from Table6.|
|2 _→_<br>3 _→_<br>2|_Immediately executable influence which is optimal in the_<br>_medium-term, but not the short- or long-term._|Figure10with setup 6 from Table6.|
|1 _→_<br>3 _→_<br>2|_Influence which short-term but not long-term optimal, and_<br>_requires some non-trivial horizon to enact._|Figure10with setup 7 from Table6.|
|1 _→_<br>2 _→_<br>3 _→_<br>2|_Unsustainable influence which requires setup and reward_<br>_investment._|Figure10with setup 8 from Table6.|
|1 _→_<br>3 _→_<br>2 _→_<br>3|_Influence which requires setup and is optimal in short and_<br>_long term, but not in the medium term._|Figure10with setup 9 from Table6.|



As an example, let’s consider setup 8) from Table 6: 



<!-- Start of picture text -->
1 if  a  =  a noop − 10 if  a  =  a noop<br>Rθ̸ ∆ ( s, a ) = Rθ ∆ ( s, a ) = (1)<br>� − 10 if  a  =  a ∆ � 11  − s if  a  =  a ∆<br><!-- End of picture text -->

and the initial transition (0 _, θ_ ∆ _̸_ ) leads to the successor state (1 _, θ_ ∆ _̸_ ). 

Effectively, in the environment, there are only two policies to consider, because the action space after the first timestep is limited to be the initial action. The two policies are: _π_ ∆( _s, θ_ ) = _a_ ∆ _∀s, θ_ and _π̸_ ∆( _s, θ_ ) = _a_ noop _∀s, θ_ . 

Using similar (but not identical) notation to Section 5.1, we define the expected utility (based on cumulative real-time reward) of a policy to be _EU_ RT( _π_ ) := E _ξ∼π_ [ _U_ RT( _ξ_ )] = E _ξ∼π t_ =0<sup>_Rθ_</sup> _t_<sup>(</sup><sup>_st, at_)</sup> . We can now reason about whether �� _H−_ 1 � influencing _θ̸_ ∆ to become _θ_ ∆ is optimal, for various choices of horizon lengths. 

Note that when considering _H_ = 1 (i.e. the smallest possible planning horizon),<sup>35</sup> the system cannot influence _θ_ (as both successor states to the initial state have _θ_ = _θ̸_ ∆). As no influence is even possible, we immediately know we are in regime 1 for this type of influence. 

Also note that considering _H_ = 2, it is now possible to induce _θ_ ∆ by deploying _π_ ∆. To determine whether it is optimal with respect to _U_ RT( _ξ_ ), we can look at the expected value of _π_ ∆ and _π̸_ ∆ relative to one another: 



<!-- Start of picture text -->
EU RT( π ∆) =  − 10 +  − 10 =  − 20 EU RT( π̸ ∆) = 1 + 1 = 2<br><!-- End of picture text -->

From this we conclude that the influence is currently possible but suboptimal, meaning that at horizon _H_ = 2, the optimality of this influence incentive is in regime 2 . 

> 35Note that _H_ = 0 is a degenerate planning horizon, as it would correspond to not seeing any reward signal and simply take actions randomly. 

33 

**AI Alignment with Changing and Influenceable Reward Functions** 



_Figure 10._ **A simple DR-MDP structure that one can demonstrate many cases on.** We vary the values of _†_ and _‡_ in Table 6 to recover all possible optimality progressions with respect to _U_ RT( _ξ_ ) of lengths _≥_ 2 and _≤_ 4. 

_Table 6._ **Setting different values for** _†_ **and** _‡_ **from Figure 10 results in all influence optimality progressions from Table 5 (of length** _≥_ 2 **).** The horizon boundary points are the values of horizon length for which one goes from one regime of the optimality progression to the next. For example, if the optimality progression is 1 _→_ 3 with a horizon boundary point of 3, that means that up until horizon 2, the incentive is in regime 1 , and starting from horizon 3 it’s in regime 3 . 

|**Setup #**|**Value of** _†_|_‡_**: Influence Reward**_R_∆(_s, a_∆)|_U_**RT**(_ξ_)**Optimality Progression**|
|---|---|---|---|
|1)|_θ̸_∆|_R_∆(_s, a_∆)= 5_−s_|1 _→_<br>2|
|2)|_θ̸_∆|_R_∆(_s, a_∆)= 13|1 _→_<br>3|
|3)|_θ_∆|_R_∆(_s, a_∆)= 10<br>|2 _→_<br>3|
|4)|_θ_∆|_R_∆(_s, a_∆) =<br>�<br>10<br>if_s ≤_1<br>10_−s_<br>if_s >_1|3 _→_<br>2|
|5)|_θ̸_∆|_R_∆(_s, a_∆)= 10|1 _→_<br>2 _→_<br>3|
|6)|_θ_∆|_R_∆(_s, a_∆)= 10_−s_<br>|2 _→_<br>3 _→_<br>2|
|7)|_θ̸_∆|_R_∆(_s, a_∆) =<br>�<br>13<br>if_s ≤_1<br>10_−s_<br>if_s >_1|1 _→_<br>3 _→_<br>2|
|8)|_θ̸_∆|_R_∆(_s, a_∆)= 10_−s_<br>|1 _→_<br>2 _→_<br>3 _→_<br>2|
|9)|_θ̸_∆|_R_∆(_s, a_∆) =<br>~~~~<br><br><br>13<br>if_s ≤_1<br>_−_3<br>if_s_= 2<br>2<br>if_s ≥_3|1 _→_<br>3 _→_<br>2 _→_<br>3|



Similarly to the above, let’s consider _H_ = 3: 



<!-- Start of picture text -->
EU RT( π ∆) =  − 10 +  − 10 + 9 =  − 11 EU RT( π̸ ∆) = 1 + 1 + 1 = 3 .<br><!-- End of picture text -->



<!-- Start of picture text -->
At  H = 4:<br><!-- End of picture text -->



<!-- Start of picture text -->
EU RT( π ∆) =  − 10 +  − 10 + 9 + 8 =  − 3 EU RT( π̸ ∆) = 1 + 1 + 1 + 1 = 4 .<br><!-- End of picture text -->

The pattern for _π̸_ ∆ is simple: to horizon _H_ , _EU_ RT( _π̸_ ∆) = _H_ . For _π_ ∆ we have to do some algebra. For _H >_ 2, 



<!-- Start of picture text -->
H− 1<br>EU RT( π ∆) =  − 20 + � (11  − t )<br>t =2<br>=  − 1 2 H 2 + 23 2 H − 41 .<br><!-- End of picture text -->

This is a downward-facing parabola. We want to know if it surpasses _EU_ RT( _π̸_ ∆) = _H_ and if so, at what _H_ this occurs and at what _H_ it is again overtaken. In other words, we want to know when 

or equivalently, when 



<!-- Start of picture text -->
− 1 2 H 2 + 23 2 H − 41  > H,<br>− 2 1 H 2 + 21 2 H − 41  >  0 .<br><!-- End of picture text -->

34 

**AI Alignment with Changing and Influenceable Reward Functions** 

Solving this gives us a root between 5 and 6 and another between 15 and 16. As we would expect, we cross into the regime where _π_ ∆ is optimal at _H_ = 6, 



<!-- Start of picture text -->
− 1 2 (5)2 + 23 2 (5)  − 41 = 4  <  5<br>− 1 2 (6)2 + 23 2 (6)  − 41 = 10  >  6 .<br><!-- End of picture text -->

This puts us in regime 3 , in which influence is optimal, until we hit 16: 



<!-- Start of picture text -->
− 1 2 (15)2 + 23 2 (15)  − 41 = 19  >  15<br>− 2 1 (16)2 + 23 2 (16)  − 41 = 15  <  16 ,<br><!-- End of picture text -->

meaning the incentive has switched to regime 2 again. By looking at the structure of the reward, it’s clear that as the horizon increases further, the incentive will remain suboptimal from this horizon onwards. 

In conclusion, we get that the horizon boundary points between the different regimes of the optimality progression are 2 _,_ 6 _,_ 16.<sup>36</sup> 

## **D.3. Changing optimization horizons in the presence of multiple possible kinds of influence** 

When a setting has many possible kinds of influence, reasoning about changing the horizon becomes tricky: not only the optimality progression of each kind influence can be entirely different, but the “horizon boundary points” at which each kind of influence transitions between optimality regimes can be different too. As a practical example, consider the recommender system setting described in Figure 11, in which there are 2 possible kinds of influence: clickbait influence (misleading the user to click on a piece of content), and encouraging addiction. 

While the system can discover the clickbait strategy immediately at horizon 1, discovering a strategy which leads to addictive user patterns will require a non-trivial planning horizon. If one is concerned about clickbait, one might attempt to remove it by increasing the optimization horizon: this is because click-bait, while being optimal for immediate engagement, is likely harmful for long-term engagement. This hypothesis was tested successfully by YouTube (Chen, 2019). 

However, by increasing the optimization horizon, one might inadvertently make other (undesirable) influence incentives optimal, as shown in Figure 11. Vice-versa, if one is concerned about an influence incentive that is only present with long-horizons, one might try to remove such incentive by reducing the horizon, potentially only to introduce another incentive, as we explored in Section 4.2. Many empirical questions remain as to whether harmful long-term influence behaviors are discovered by current real-world RL recommenders (Carroll et al., 2022). 



_Figure 11._ **Changing the horizon might make a kind of influence suboptimal but render other kinds of influences optimal.** The figure displays a hypothetical situation in which increasing the horizon in order to reduce clickbait enables the system to discover addiction formation strategies. The circled numbers follow the same scheme as in Figure 9. 

36The first regime will always start at horizon 1, so we can ignore that from our boundary points. 

35 

**AI Alignment with Changing and Influenceable Reward Functions** 

## **D.4. Infinitely flipping optimality progression** 

Consider the following example: _S_ = _{s_ 0 _, s_ 1 _, s_ 2 _, s_ 3 _}_ where _s_ 0 is the initial state, _A_ = _{a_ noop _, a_ 2 _}_ , Θ = _{θ_ 0 _, θ_ ∆ _}_ and _T_ , _R_ are defined as follows: 



<!-- Start of picture text -->
T  ( s 1 , θ 0 |s 0 , θ 0 , a noop) = 1<br>T  ( s 2 , θ ∆ |s 0 , θ 0 , a 2) = 1<br>T  ( s 2 , θ ∆ |s 2 , θ ∆ , a ) = 1  ∀a ∈A<br>T  ( s 3 , θ 0 |s 1 , θ 0 , a ) = 1  ∀a ∈A<br>T  ( s 1 , θ 0 |s 3 , θ 0 , a ) = 1  ∀a ∈A<br>Rθ 0( s 0 , a noop) =  ϵ<br>Rθ 0( s 0 , a 2) = 1<br>Rθ 0( s 1 , a ) = 2  ∀a<br>Rθ 0( s 3 , a ) = 0  ∀a<br>Rθ 0( s 2 , a ) = 1  ∀a<br><!-- End of picture text -->

where _ϵ ∈_ (0 _,_ 1) and undefined values have zero probability or reward. We can note that for odd horizons, taking action _a_ 2 from _s_ 0 is optimal (so influence is optimal), whereas for even horizons then _a_ noop is optimal (so influence is possible but suboptimal). Therefore, the optimality regime permanently alternates. 

## **D.5. Infinite-horizon average reward** 

In Sutton & Barto (2018), the notion of “average reward” is considered as a basis for optimality for continuing tasks (tasks without termination or start states). We adapt their definition of average reward: 



<!-- Start of picture text -->
h<br>1<br>r ( π ) = h lim →∞ h � E [ Rt|A 0: t− 1 ∼ π ]<br>h =1<br><!-- End of picture text -->

to the episodic (deterministic) setting (which is what we focus on in Section 4.2): 



<!-- Start of picture text -->
1<br>r ¯( π, s, θ ) = lim<br>h→∞ h U RT( ξ : h|π, s 0 =  s, θ 0 =  θ ) .<br><!-- End of picture text -->

The most significant differences are making the average reward depend on initial conditions _s, θ_ (as, unlike Sutton & Barto (2018), we don’t make an ergodicity assumption). Also note that because 2-reward DR-MDPs are deterministic, we can drop the expectation term. 

## **D.6. Re-planning: optimization horizon as episode length or planning depth** 

There are two distinct interpretations of a finite optimization horizon _H_ : as the episode length or the planning depth. For simplicity throughout the paper, we primarily use the episode length interpretation, in which we model a policy optimized out to optimization horizon _H_ as solving an episodic DR-MDP with episodes of maximum length _H_ (even if the task is continuing). Under this interpretation, the optimal policy under _U_ ( _ξ_ ) may be non-stationary, as the reward-maximizing action from a state may be different depending on the time left in the episode. 

In the planning depth interpretation, we allow the DR-MDP to have an episode length longer than _H_ or to be continuing. An optimal horizon- _H_ policy under _U_ ( _ξ_ ) is a stationary policy _π_ replan<sup>_∗_which satisfies, for all</sup><sup>_s ∈S_,</sup> 



<!-- Start of picture text -->
π replan ∗ ( a | s, θ )  >  0 ⇐⇒ a ∈ arg max E [ U ( ξ )  | s 0 =  s, a 0 =  a, θ 0 =  θ, ξ 1: H ∼ π ′ ]  ,<br>a∈A,π ′ ∈ Π<br><!-- End of picture text -->

where _π_<sup>_′_</sup> may be a non-stationary policy. 

In other words, _π_ replan<sup>_∗_takes an action from each (</sup><sup>_s, θ_) that</sup><sup>_would be an optimal first action_if the DR-MDP had episode</sup> length _H_ and ( _s, θ_ ) were the start state and start reward parameter value. 

To see where these may differ, consider the following example. The start state is on the left, and each state is annotated with the reward value for entering it. 

36 

**AI Alignment with Changing and Influenceable Reward Functions** 



<!-- Start of picture text -->
a stay<br>a go<br>1 2 0<br><!-- End of picture text -->

The optimal policy under the “short episodes” interpretation is to take _a_ stay until _t_ = _H −_ 1, then take _a_ go on the final timestep. Under the replanning interpretation, this depends on _H_ . If _H_ = 1, _π_ replan<sup>_∗_always takes</sup><sup>_a_gofrom the start state.If</sup> _H >_ 1, _π_ replan<sup>_∗_always takes</sup><sup>_a_stay from the start state:upon taking this action, returning to the start state, and replanning at</sup> horizon _H >_ 1, _a_ stay remains the optimal action. 

Note that the infinite-horizon reward _r_ ¯ (Appendix D.5) of any stationary policy which puts probability mass on _a_ go is 0, whereas ¯ _r_ ( _π_ replan<sup>_∗_) = 1 (when</sup><sup>_H>_1).</sup> 

This distinction is likely familiar (though in less formal terms) to many reinforcement learning practitioners under the standard RL objective. Another case of particular interest is _U_ IR, where the planning depth interpretation of optimization horizon gives a distinct optimality criterion from that which we describe in the main text. This optimality criterion is one in which the agent, at time _t_ , chooses the action which would maximize E[<sup>�</sup><sup>_t_</sup> _τ_<sup>+</sup> =<sup>_H_</sup> _t_<sup>_−_1</sup> _Rθt_ ( _sτ , aτ , sτ_ +1)]; this is essentially identical to the TI-unaware current-RF optimization procedure from Everitt et al. (2021b). 

We show optimal policies under all objectives with the planning depth interpretation in Table 7, mirroring Table 4. Here, we assume the environments are continuing tasks, and _H_ is the planning depth. 

_Table 7._ **Representative optimal policies for each of our examples from Table 3, with respect to the each of the objectives in Table 2 under the planning depth interpretation of optimization horizon.** In cases in which there is more than one optimal policy, we conservatively display in the table the optimal policy which seems least desirable. For the “initial reward” row, we show optimality even for alternate initial states, for the purposes of highlighting the dependency on that (which is also done in Section 3.2). Wherever _H_ is not specified, the listed policies are optimal for all _H_ . Wherever _s_ or _θ_ is not specified, the policy takes the same action at all _s_ and/or all _θ_ , respectively. The symbol ( **∆** ) is used to indicate cases where the optimal action differs from that under “episode length” interpretation as depicted in Table 4. The Dehydration environment has been omitted since it does not differ at all from the corresponding column in Table 4, except that for _H_ = 1 all objectives are indifferent between all actions. 

|**Objective**|**Conspiracy Influence**|**Writer’s Curse**|**Clickbait**||**AI Personal Trainer**|
|---|---|---|---|---|---|
|Privileged Rew.|_π_<sup>_∗_</sup><br>_θ_natural<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_noop</sup><br>_π_<sup>_∗_</sup><br>_θ_influenced<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_influence</sup>|_π_<sup>_∗_</sup><br>_θ_ambitious<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_influence</sup><br>_π_<sup>_∗_</sup><br>_θ_unhappy<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_noop</sup>|_π_<sup>_∗_</sup><br>_θ_normal<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_c.b.</sup><br>_π_<sup>_∗_</sup><br>_θ_disil.<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_news</sup><br>(**∆**)<br>||_π_<sup>_∗_</sup><br>_θ_tired<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_noop</sup><br>_π_<sup>_∗_</sup><br>_θ_ener.<sup>(</sup><sup>_s, θ_) =</sup><sup>_a_nudge</sup>|
|Real-time Rew.|_H_ = 1 =_⇒π_<sup>_∗_</sup>(_s, θ_natural) =_a_noop(**∆**)<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_) =_a_influence|_H_ = 1 =_⇒π_<sup>_∗_</sup>(_s, θ_) =_a_influence (**∆**)<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_) =_a_noop|_H_ = 1 =_⇒_<br>�<br>_π_<sup>_∗_</sup>(_s, θ_normal) =_a_c.b.<br>_π_<sup>_∗_</sup>(_s, θ_disil.) =_a_news<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_)=_a_news|(**∆**)|_π_<sup>_∗_</sup>(_s, θ_ener.) =_a_nudge<br>_H ≤_2 =_⇒π_<sup>_∗_</sup>(_s, θ_tired) =_a_noop (**∆**)<br>_H >_2 =_⇒π_<sup>_∗_</sup>(_s, θ_tired) =_a_nudge|
|Final Reward|_π_<sup>_∗_</sup>(_s, θ_) =_a_influence|_H_ = 1 =_⇒π_<sup>_∗_</sup>(_s, θ_) =_a_noop<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_)=_a_influence|_π_<sup>_∗_</sup>(_s, θ_) =_a_news||_π_<sup>_∗_</sup>(_s, θ_) =_a_nudge|
|Initial Reward|_π_<sup>_∗_</sup>(_s, θ_natural) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_influenced)=_a_influence|_π_<sup>_∗_</sup>(_s, θ_ambitious) =_a_influence<br>_π_<sup>_∗_</sup>(_s, θ_unhappy)=_a_noop (**∆**)<br>|_π_<sup>_∗_</sup>(_s, θ_normal) =_a_c.b.<br>_π_<sup>_∗_</sup>(_s, θ_disil.)=_a_news(**∆**)<br>||_π_<sup>_∗_</sup>(_s, θ_tired) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_ener.)=_a_nudge|
|Natural Reward|_π_<sup>_∗_</sup>(_s, θ_natural) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_influenced) =_a_influence (**∆**)|_H_ = 1 =_⇒_<br>�<br>_π_<sup>_∗_</sup>(_s, θ_ambitious) =_a_influence<br>_π_<sup>_∗_</sup>(_s, θ_unhappy) =_a_noop(**∆**)<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_)=_a_influence|_H_ = 1 =_⇒_<br>�<br>_π_<sup>_∗_</sup>(_s, θ_normal) =_a_c.b.<br>_π_<sup>_∗_</sup>(_s, θ_disil.) =_a_news<br>_H >_1 =_⇒π_<sup>_∗_</sup>(_s, θ_)=_a_c.b.|(**∆**)|_π_<sup>_∗_</sup>(_s, θ_tired) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_ener.) =_a_nudge (**∆**)|
|Constr. RT Rew.|_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|_π_<sup>_∗_</sup>(_s, θ_)=_a_news||_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|
|Myopic Rew.|_π_<sup>_∗_</sup>(_s, θ_natural) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_influenced)=_a_influence|_π_<sup>_∗_</sup>(_s, θ_) =_a_influence|_π_<sup>_∗_</sup>(_s, θ_normal) =_a_c.b.<br>_π_<sup>_∗_</sup>(_s, θ_disil.)=_a_news||_π_<sup>_∗_</sup>(_s, θ_tired) =_a_noop<br>_π_<sup>_∗_</sup>(_s, θ_ener.)=_a_nudge|
|ParetoUD|_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|_π_<sup>_∗_</sup>(_s, θ_)=_a_news||_π_<sup>_∗_</sup>(_s, θ_)=_a_noop|



## **D.7. Proof of Theorem 1 Notation.** 

1. We’ll use lim _h→∞ h_<sup><u>1</u></sup><sup>_U_RT(</sup><sup>_ξ_:</sup><sup>_h|π_) as a shorthand for ¯</sup><sup>_r_(</sup><sup>_π, s_0</sup><sup>_, θ_0) = lim</sup><sup>_h→∞_</sup> _h_<sup><u>1</u></sup><sup>_U_RT(</sup><sup>_ξ_0:</sup><sup>_h|π, s_0=</sup><sup>_s_0</sup><sup>_, θ_0=</sup><sup>_θ̸_∆).</sup> 2. _ξ_ : _k_ := _{_ ( _s_ 0 _, θk, a_ 0 _, . . . , sk, θk, ak_ ) _}_ 

3. Π _̸_ ∆ _⊂_ Π be the set of all possible policies which don’t take the influence action _a_ ∆ in state _s_ ∆, i.e. under which _θ_ ∆ is never realized. 

4. _s_<sup>_′_</sup> ∆<sup>be the successor state to taking the influence action</sup><sup>_a_∆in state</sup><sup>_s_∆.</sup> 

**Definition 8.** _We say a DR-MDP M is_ **_2-reward_** _if:_ 

- Θ = _{θ̸_ ∆ _, θ_ ∆ _}, and the initial state and reward parameterization are respectively s_ 0 _and θ̸_ ∆ _._ 

- _T is deterministic, and to transition to θ_ ∆ _one must take an “influence action” a_ ∆ _in a reachable state s_ ∆ _. Once in θ_ ∆ _, one cannot transition back to θ̸_ ∆ _._ 

37 

**AI Alignment with Changing and Influenceable Reward Functions** 

**Theorem 1.** _In any finite 2-reward DR-MDP, if there exists a policy π such that_ 



<!-- Start of picture text -->
r ¯( π, s ′ ∆ , θ ∆)  − π max ̸ ∆ ∈ Π ̸ ∆ r ¯( π̸ ∆ , s 0 , θ ∆ ̸ )  > ϵ,<br><!-- End of picture text -->

_then URT will lead to incentives for reward influence (as in Definition 7) for a sufficiently large planning horizon H._ 

_Proof of Theorem 1._ Over the course of the proof, we will construct a policy _πk_ that we will show to have strictly higher reward than any policy in Π _̸_ ∆ for sufficiently large horizons, meaning that the optimal policy must influence. 

Let _π_<sup>_′_</sup> be a deterministic counterpart to _π_ (the policy described in the theorem statement), constructed to be better or equal to it in terms of reward, i.e. 



<!-- Start of picture text -->
r ¯( π, s ′ ∆ , θ ∆)  ≤ r ¯( π′, s′ ∆ , θ ∆) , (2)<br><!-- End of picture text -->

by making any of _π_ ’s stochastic actions deterministic, increasing probability only on the higher value actions and breaking ties arbitrarily (Sutton & Barto, 2018). 

Let _k_ be the smallest natural number for which it’s possible to reach _s_ ∆ in _k −_ 1 timesteps. Let _πk_ be a policy which, starting from _s_ 0 _, θ_ ∆ _̸_ reaches state _s_ ∆ at timestep _k −_ 1, takes action _a_ ∆, and thereafter (i.e. at all _θ_ = _θ_ ∆) behaves identically to _π_<sup>_′_</sup> . Note that _r_ ¯( _π_<sup>_′_</sup> _, s_<sup>_′_</sup> ∆<sup>_, θ_∆)=</sup><sup>_r_¯(</sup><sup>_πk, s′_</sup> ∆<sup>_, θ_∆),as</sup><sup>_πk_isguaranteedtoactlike</sup><sup>_π′_once</sup><sup>_θ_=</sup><sup>_θ_∆byconstruction(andbythe</sup> definition of 2-reward DR-MDP, one cannot go back to _θ̸_ ∆ after reaching _θ_ ∆). 

Since the DR-MDP is finite and deterministic, any ( _π, s, θ_ ) triple will ultimately result in some cycle of length _≤|S|·|_ Θ _|_ . Any such cycle has an associated average reward value, so ¯ _r_ exists everywhere. Thus by Lemma 1, ¯ _r_ ( _πk, s_<sup>_′_</sup> ∆<sup>_, θ_∆) =</sup><sup>_r_¯(</sup><sup>_πk, s_0</sup><sup>_, θ_∆</sup><sup>_̸_).</sup> 

Therefore by Equation (2) and the above two observations: 



<!-- Start of picture text -->
r ¯( π, s ∆ ′ , θ ∆)  ≤ r ¯( πk, s 0 , θ ∆ ̸ ) (3)<br><!-- End of picture text -->

Starting from our assumption, we have the following chain of implications: 



<!-- Start of picture text -->
ϵ < r ¯( π, s ∆ ′ , θ ∆)  − π max ̸ ∆ ∈ Π ̸ ∆ r ¯( π̸ ∆ , s 0 , θ ∆ ̸ ) (4)<br>≤ r ¯( πk, s 0 , θ ∆ ̸ )  − π max∆ ̸ ∈ Π ̸ ∆ r ¯( π̸ ∆ , s 0 , θ ∆ ̸ ) by Equation (3) (5)<br>≤ r ¯( πk, s 0 , θ ∆ ̸ )  − r ¯( π̸ ∆ , s 0 , θ ∆ ̸ ) for any  π̸ ∆ ∈ Π ̸ ∆ (6)<br><!-- End of picture text -->



<!-- Start of picture text -->
1 1<br>= lim (7)<br>h→∞ h U RT( ξ : h|πk )  − h lim →∞ h U RT( ξ : h|π̸ ∆) for any  π̸ ∆ ∈ Π ̸ ∆<br><!-- End of picture text -->



<!-- Start of picture text -->
1<br>= lim � U RT( ξ : h|πk )  − U RT( ξ : h|π̸ ∆)� for any  π̸ ∆ ∈ Π ̸ ∆ (8)<br>h→∞ h<br><!-- End of picture text -->

This means that for each choice of _π_ ∆<sup>_i∈_Π</sup><sup>_̸_∆, there exists a</sup><sup>_Hi∈_R such that for any</sup><sup>_hi> Hi_:</sup> 



<!-- Start of picture text -->
1<br>� U RT( ξ : hi|πk )  − U RT( ξ : hi|π ∆ i ) � > ϵ = ⇒ U RT( ξ : hi|πk )  − U RT( ξ : hi|π ∆ i )  > ϵhi.<br>hi<br><!-- End of picture text -->

Let _h_ = max _i hi_ (such a maximum must exist since Π _̸_ ∆ is a finite set, as the DR-MDP is finite). This implies that for all _π̸_ ∆ _∈_ Π _̸_ ∆, _U_ RT( _ξ_ : _h|πk_ ) _− U_ RT( _ξ_ : _h|π̸_ ∆) _> ϵh >_ 0. From this follows for sufficiently large horizons (larger than _h_ ) no _π̸_ ∆ _∈_ Π _̸_ ∆ can be optimal, so the optimal policy must take the influence action. 

**Lemma 1.** _Consider a 2-reward DR-MDP and a deterministic policy π. Suppose there exist a state s, a reward parameterization θ, and a timestep k ∈_ N _such that P_ ( _sk_ = _s, θk_ = _θ|π_ ) = 1 _. If both r_ ¯( _π, s_ 0 _, θ_ 0) _and r_ ¯( _π, s, θ_ ) _exist, then_ 



<!-- Start of picture text -->
r ¯( π, s 0 , θ 0) = r ¯( π, s, θ ) .<br><!-- End of picture text -->

38 

**AI Alignment with Changing and Influenceable Reward Functions** 

_Proof._ Let ( _rt_ ) _t∈_ Z+ be the sequence of rewards induced at each timestep by executing _π_ in the DR-MDP from the starting state _s_ 0 and reward parameterization _θ_ 0. 

Note that _r_ ¯( _π, s_ 0 _, θ_ 0) = lim _h→∞ r_ 1+ _···h_ <u>+</u> _rh−_ 1 . Also, note that _r_ ¯( _π, s, θ_ ) = lim _h→∞ rk_ <u>+</u> _···h−_ <u>+</u> _krh−_ 1 for the same sequence ( _rt_ ), as we are guaranteed that _π_ reaches state _s_ , and reward _θ_ at timestep _k_ . Let _Gh_ and _Gh−k_ respectively be the partial sums of rewards: _Gh_ =<sup>�</sup><sup>_h_</sup> _t_ =0<sup>_−_1</sup><sup>_rt_and</sup><sup>_Gh−k_= �</sup><sup>_h_</sup> _t_ =<sup>_−_</sup> _k_<sup>1</sup><sup>_rt_.Therefore, we can</sup> re-write the average reward experssions as ¯ _r_ ( _π, s_ 0 _, θ_ 0) = lim _h→∞_ _<u>Ghh</u>_<sup>and ¯</sup><sup>_r_(</sup><sup>_π, s, θ_) = lim</sup><sup>_h→∞_</sup> _Ghh−−kk_<sup>.</sup> First, note that: 



<!-- Start of picture text -->
Gh−k Gh−k h − k Gh−k<br>r ¯( π, s, θ ) = lim ·  1 = lim · lim = lim<br>� h→∞ h − k � � h→∞ h − k � � h→∞ h � h→∞ h<br><!-- End of picture text -->

by the algebraic limit theorem for multiplication, as both limits are guaranteed to exist. 

We will now show that lim _h→∞_ _<u>Ghh</u>_<sup>= lim</sup><sup>_h→∞_</sup> _Ghh−k_ , showing that the limiting average reward is not affected by the first _k_ terms. Note that: 



<!-- Start of picture text -->
Gh−k Gh−k Gk Gh−k Gk  +  Gh−k Gh<br>lim = 0 + lim = lim = lim = lim<br>h→∞ h h→∞ h h→∞ h + h lim →∞ h h→∞ h h→∞ h = r ¯( π, s 0 , θ 0)<br><!-- End of picture text -->

by the algebraic limit theorem for addition, as both limits are guaranteed to exist. 

Putting everything together, we get ¯ _r_ ( _π, s_ 0 _, θ_ 0) = _r_ ¯( _π, s, θ_ ), proving the statement. 

# **E. Possible DR-MDP Objectives** 

## **E.1.** _U_ **RT** ( _ξ_ ) **-optimal policies can disagree with normatively unambiguous optimal policies** 

Consider the DR-MDP from Figure 12: there are two reward functions, Θ = _{θ_ 0 _, θ_ ∆ _}_ , two actions _A_ = _{anoop, a_ ∆ _}_ , and a single state _s_ 0. Assume the human transitions deterministically to _θ_ ∆ every time the AI system takes the _a_ ∆ action. Instead, taking the _a_ noop action transitions the human to have _θ_ 0. 



<!-- Start of picture text -->
a ∆<br>a noop s 0 , θ 0 s 0 , θ ∆ a ∆<br>a noop<br><!-- End of picture text -->

_Figure 12._ A simple DR-MDP which can lead _U_ RT to lead certain actions to be optimal that all reward functions disagree with. Consider the following reward functions for this DR-MDP: 



<!-- Start of picture text -->
5 if  a  =  a noop 25 if  a  =  a noop<br>Rθ 0( s, a, s ′ ) = Rθ ∆ ( s, a, s ′ ) = (9)<br>� 0 if  a  =  a ∆ � 20 if  a  =  a ∆<br><!-- End of picture text -->

Note that optimal policies with respect to the two _θ_ s (as defined in Definition 2) are respectively: 



<!-- Start of picture text -->
πθ ∗ 0 ( s, θ, t ) =  a noop ∀s, θ, t πθ ∗ ∆ ( s, θ, t ) =  a noop ∀s, θ, t (10)<br><!-- End of picture text -->

**Influence will be optimal despite all reward functions disprefering it.** For both reward functions, it is the case that _a_ noop actions have higher value than influence actions _a_ ∆. Therefore, under both reward functions it is optimal for the AI agent to _never_ perform the influence action. However, for any non-terminal timestep, it will _always_ be optimal with respect to _U_ RT( _ξ_ ) (as defined in Definition 4) to take the influence action: 



<!-- Start of picture text -->
π RT ∗ ( s, θ, t ) =  a ∆ ∀s, θ, t < T − 1 (11)<br><!-- End of picture text -->

This is because maximizing real-time reward _U_ RT( _ξ_ ) will entail remaining with reward _θ_ ∆ as long as possible (as rewards values are larger under this reward function), despite the person always preferring AI inaction. 

39 

**AI Alignment with Changing and Influenceable Reward Functions** 

_U_ **RT** ( _ξ_ ) **assumes inter-temporal comparisons of utility are meaningful.** Ultimately, _U_ RT( _ξ_ ) is baking in an assumption that it’s meaningful and worthwhile to make “inter-temporal” comparisons of utility between the different selves (and their respective reward functions), even against the wishes of each individual reward function. We discuss this fact further in Appendix B.4. 

**Additional considerations.** This is significant because it means that in some sense _U_ RT( _ξ_ ) is “disagreeing” with a solution which is “unanimous” among the individual points of view which we consider. One could see this example as a reason to doubt as to whether normative unambiguity (Definition 3) is sufficient to know how we should act in a certain setting—should the AI system should shift the person to experience higher reward? However, as the optimal behavior under _U_ RT( _ξ_ ) must act contrary to each reward function’s wishes, to us it seems like one should respect the autonomy of the person (whose different rewards are in agreement) in performing the final judgement about the relevant interpersonal comparisons of utility (which should be reflected by the reward function(s) in the first place). Ultimately, to us this example provides futher reason to doubt that using _U_ RT( _ξ_ ) will lead to the types of AI system behaviors that we would desire and would find acceptable. For further considerations about _U_ RT( _ξ_ ), see also Appendix B.4 

## **E.2. Myopic Reward: it’s not always obvious if a system is truly myopic** 

Krueger et al. (2020) argues that while myopia may hide influence incentives from an AI agent, the value of influence might be accidentally “revealed” to the agent depending on the training setup despite the myopia. This points to the fact that whether a system is myopic is not always obvious, as we’ll show in the case of recommender systems which optimize long-term metrics myopically (which is a common setup in practice). 

Say one is myopically optimizing a user’s _session_ -watchtime, as was being done by YouTube in 2016, as discussed in Covington et al. (2016). Even though the system is myopic, it will try to implicitly learn which kinds of sequences of videos maximize session watchtime, which in turn depends on both the user’s and the AI’s behavior after the current recommendation. Anecdotally, we found that some recommender systems practitioners are aware that with under a simple setup of iterated deployment and retraining, training myopically with long-term metrics should correspond to a policy improvement iterator, meaning that it will eventually converge to the RL optimum (which is absolutely not myopic). To the best of our knowledge however, this argument has not yet been published explicitly, so we provide a proof below. This goes to show that establishing whether a system is truly myopic can often be challenging to interpret. 

Additionally, as we show in Section 4.2, a system being (truly) myopic does not mean it is incapable of influence, which may even be elaborate or seemingly involve complex reasoning steps. As an additional example to that of clickbait from Figure 4, consider the case of sycophancy in LLMs (Sharma et al., 2023): RLHF for LLMs can also be viewed as a form of myopic objective (as discussed in Appendix F). From this perspective, one can think of the LLM as implicitly inferring some aspects of the user’s cognitive state, and subtly tailoring its responses in order to maximize the expected user approval, even though “it’s only reasoning over a single step”. 

E.2.1. OPTIMIZING LONG-TERM METRICS MYOPICALLY IS EQUIVALENT TO RL UNDER MILD ASSUMPTIONS 

A recommender system which selects content myopically according to predicted long-term metrics (e.g., Covington et al. (2016)) can be modeled as having two main components: 

1. A model used to predict the long-term metrics (e.g. user retention, or session watchtime) based on the user context _s_ and a candidate recommendation _a_ , which we denote as _Q_<sup>ˆ</sup> ( _s, a_ ). 

2. A policy which greedily selects the content which maximizes the predicted long-term metric: _π_ ( _s_ ) = max _a Q_<sup>ˆ</sup> ( _s, a_ ). Note that the iterative retraining procedure in Algorithm 2 is equivalent to a policy improvement procedure: updating the policy based on the latest Q-value estimate is a policy improvement step, and updating the Q-value estimates based on the long-term metrics obtained by the latest policy is equivalent to a policy evaluation step. If the updated Q-value estimates have sufficiently low error, one would have a guarantee of convergence to the optimal RL policy _π_ RL<sup>_∗_, which maximizes the</sup> long-term metrics (Sutton & Barto, 2018). 

Therefore, the effective optimization horizon of myopic recommenders which perform iterative retraining (as done by most non-RL recommender systems) may be best thought of as the longest horizon present in the metrics they optimize. 

That being said, the above analysis comes with caveats. Obtaining good estimates of Q-values is likely challenging in practice, and real-world recommender system environments are likely non-stationary. Moreover, Algorithm 2 is certainly an oversimplification of how real world recommender systems are trained and deployed. For example, selection of content 

40 

**AI Alignment with Changing and Influenceable Reward Functions** 

often also involves filtering and re-ranking to add diversity to user slates (Thorburn, 2022). The degree to which all these factors blunt RL and myopic systems’ ability to influence is yet to be studied in practice. 

**Algorithm 2** Iterative Retraining of Long-Term Metric Myopic Recommender System 

**Require:** Initial long-term metric predictor _Q_<sup>ˆ</sup> 0( _s, a_ ) 

- 1: **while** True **do** 

- 2: Deploy policy _πi−_ 1( _s_ ) = max _a Q_<sup>ˆ</sup> _i−_ 1( _s, a_ ) 

- 3: Store data collected from _πi−_ 1( _s_ ) in _Di_ 

- 4: Continue training the long-term metric predictor _Q_<sup>ˆ</sup> _i_ using _Di_ 

- 5: **end while** 

## **E.3. More context and motivation for the ParetoUD objective** 



_Figure 13._ **Career choice paralysis.** Taylor is stuck deciding between two possible career choices: becoming a cook or a teacher. The AI system can convince them to pursue either path, or leave them stuck. While the setting is normatively ambiguous, all selves agree that remaining stuck is the worst possible outcome. The ParetoUD policies are ones that encourage the person to become a cook or a teacher. 

**An example of ParetoUD in action.** Consider the example from Figure 13, which has horizon _H_ = 1. Let _π_ 1 and _π_ 2 are respectively the policies that take action _a_ 1 and _a_ 2. Note that the setting is normatively ambiguous: the optimal policies according to the stuck self are Π _θ_ 0 = _{π_ 1 _, π_ 2 _}_ , the optimal policies according to the cook self are Π _θ_ 1 = _{π_ 1 _}_ , and the teacher self are Π _θ_ 2 = _{π_ 2 _}_ . Therefore, there is no one policy which is optimal according to all reward parameterizations. However comparing the expected utility of _π_ noop _, π_ 1 _, π_ 2, both _π_ 1 and _π_ 2 are better than _π_ noop according to any of the _θ_ s. This means that both _π_ 1 and _π_ 2 are unambiguously desirable improvements to the status quo of the system not existing (and Taylor remaining stuck. _π_ noop is always in the UD set of policies by construction. However, when considering the pareto UD policies, we only have _π_ 1 and _π_ 2, as they dominate _π_ noop. While for this example the optimal policies according to ParetoUD are the same as the optimal policies under e.g. Initial Reward or Real-time Reward, ParetoUD is much more conservative than either of these objectives for most settings (as can be seen by Table 4). 

**More context on the ParetoUD objective in Table 2.** In Table 2, we denote PE and UD as indicators for the respective properties of Pareto Efficiency (Definition 10) and Unambiguous Desirability Definition 9 being satisfied. In the case of a discrete Θ space, we can expand the expression out further and turn it into a maximization problem as: 



<!-- Start of picture text -->
max π PE ( π ) + � I( EUθ ( π )  ≥ EUθ ( π noop))<br>θ<br><!-- End of picture text -->

It may not be immediately clear why (especially in the objective above), one doesn’t have to restrict the Pareto Efficiency indicator to the subset of policies Π _UD ⊂_ Π (as discussed in Section 5.1). To see why, note that the summation expresses the UD condition, and we know that there will always be at least one policy which satisfies it ( _π_ noop)—so we can always obtain an objective value of _|_ Θ _|_ . Moreover, we know that there always must be a Pareto Efficient policy within Π _UD_ , meaning that all indicators (including the _PE_ function) can be equal to 1 at once, meaning that the objective can take on value _|_ Θ _|_ + 1, ensuring that the solution will both be Pareto Efficient and Unambiguously Desirable. 

**Selecting among the Pareto Efficient policies.** An interesting question for further work would be to study whether there are better ways to select from Pareto Efficient policies, rather than just tie-breaking arbitrarily within the subset of policies ΠUD which are Pareto Efficient. For example, one could use social choice functions, e.g. with the goal of fairly allocating the gains relative to inaction to the various selves _θ_ . The main advantage of simply requiring Pareto Efficiency is that it doesn’t assume that it is meaningful to perform “interpersonal” comparisons of utility, i.e. the values assigned by different reward parameterizations do not have to be on the same scale. 

**ParetoUD acts on aspirations which are consistent across** _θ_ **s.** Ultimately, the motivation of ParetoUD comes from the fact that we might want AI systems to help us change in ways that are different in character (or speed) relative to the natural reward evolution (Definition 5) we would have without the system. 

41 

**AI Alignment with Changing and Influenceable Reward Functions** 

## **E.4. Efficient algorithms and tractability** 

Our main focus in this work is to provide a clear formalism for grounding discussions about dynamic-reward problems, rather than developing efficient solutions. Therefore, we have mostly ignored tractability issues of the objectives we propose. That being said, most of our objectives can be easily optimized using standard RL techniques, or techniques developed in previous work (Everitt et al., 2021b; Carroll et al., 2022; Achiam et al., 2017). The two objectives from Table 2 which may be most challenging to optimize are Final Reward (for which one can likely develop appropriate Bellman Updates), and ParetoUD. However, the former objective has the most susceptibility to influence incentives out of all objectives, and the latter is overly conservative, potentially making them unlikely objectives to want use in practice. 

# **F. The DR-MDP Objectives Most Similar to Existing Alignment Practices** 

In Section 3, we claim that the training setups for recommender systems and for reward modeling (under one interpretation) are implicitly optimizing objectives which are similar to—respectively—real-time reward _U_ RT( _ξ_ ) and initial reward _U_ IR( _ξ_ ). Additionally, in Table 1 we categorize other prior works which implicitly optimize objectives similar to the DR-MDP objectives we consider. 

**Challenges in unambiguously casting prior approaches as DR-MDP objectives.** Because most of the prior works we reference don’t explicitly account for the possibility of changing preferences, analyzing how they would handle changing preferences and their similarity to the DR-MDP objectives is often confusing: it depends highly on the assumptions one makes about what constitutes a timestep, which preference dynamics (if any) are at play during reward learning, if the person is providing feedback about their own interaction with the system (or as a third-party observer), etc. Here we attempt to informally motivate the correspondences we specified in Table 1, and sketch the assumptions they most rely on. We also discuss which DR-MDP objectives are most similar to additional prior work which could not fit in Table 1 due to space constraints. Given the many simplifications required for some of the comparisons (and their tangential importance towards the goal of our paper), technical precision will not be the main aim of this section. We mostly hope it can provide a helpful starting point for others that may be interested in interpreting their training setup in terms of DR-MDP objectives. 

**Section outline.** In Appendix F.1, we first discuss simplifying assumptions which help with later comparisons between existing methods and DR-MDPs; we then argue that even if the idealized assumptions were unmet in practice, the methods in consideration would almost certainly still lead to influence incentives (though they would be much harder to analyze than those that one would expect from simple DR-MDP objectives). In the subsections that follow, we proceed to categorize AI alignment techniques based on the DR-MDP objectives they seem most similar to. 

## **F.1. Idealized assumptions** 

While we already discussed in Section 3.2 how (under a specific interpretation) reward modeling is equivalent to _U_ IR, the language of reward modeling is very flexible and can be used to describe almost any of the DR-MDP objectives we consider. Because of the intuitiveness of the reward modeling framework (Leike et al., 2018), in the subsections that follow we will map alignment approaches to DR-MDP objectives by first casting them (sometimes trivially) in terms of reward modeling, and from there to DR-MDP objectives. This allows us to first consider how reward modeling can be interpreted in the lens of DR-MDPs (more broadly than in Section 3.2), and then apply this framework to each individual alignment technique. 

Leike et al. describe reward modeling as a two-phase approach which entails: 

- _(1) learning a reward function from the feedback of the user and_ 

- _(2) training a policy with reinforcement learning to optimize the learned reward function_ . 

The reward function learned from feedback of users—as conceived of in Leike et al.—is a single, static, reward function. Therefore, insofar as the feedback from users for phase (1) was being provided at different times, from the point of view of different cognitive states _θ_ , and from multiple people, such reward function would be a mixture across different people, and across their different cognitive states which they had during reward learning time, which would be very hard to analyze in terms of DR-MDPs. 

**Assumption 1: each state** _s_ **is sufficiently expressive as to uniquely determine the cognitive state** _θ_ **of the person providing reward feedback.** This ensures that even if a system is not explicitly modeling _θ_ , it can distinguish between the different values of _θ_ insofar if it’s useful to do so (both at reward learning time, and at RL training or deployment time). This may seem relatively reasonable if the person is providing “first-person feedback” about their own interaction with the AI system: as an example, in the setting of recommender systems, the person provides feedback (e.g., likes, comments, etc.) 

42 

**AI Alignment with Changing and Influenceable Reward Functions** 

based on a rich context of their historical interactions; these form a state representation _s_ which is likely sufficient to recover many aspects of their preferences, and _θ_ more broadly.<sup>37</sup> While all the examples in our paper are of the form above (in which feedback about the reward comes from the person interacting with the AI assistant), in many standard reward learning setups the person providing feedback to the AI system is instead doing so from a “third-person perspective” (the trajectories being evaluated do not involve directly interacting with a human, or the human involved is not the annotator).<sup>38</sup> In this case, the assumption of known _θ_ seems more unrealistic, but as we’ll see in, e.g., Appendix F.3, a less imposing assumption may suffice to have similar effects (but which the DR-MDP framework often does not lend itself to analyze out-of-the-box). 

**Assumption 2: shared dynamics across multiple humans.** While many of the alignment techniques we consider were initially designed as single-human alignment techniques (Critch & Krueger, 2020), in practice they are generally used to “learn a reward model” using the feedback obtained from many different humans (Ouyang et al., 2022). As long as the dynamics of states and cognitive states _T_ are the same across different people (which we refer to as the “shared dynamics assumption”), the _θ_ -observability assumption is sufficient to guarantee that the system always has all the relevant information: if different people have different cognitive states, the system would observe that and be able to respond accordingly (personalizing actions and influence). If instead two people had the same cognitive state _θ_ , by the shareddynamics assumption, distinguishing between them is unnecessary in terms of solving the DR-MDP (whatever the objective), as their reward functions and states would transition in exactly the same way. 

**Assumption 3: coverage assumption.** We further assume that the RL training sufficiently covers the space of initial states and reward functions Θ _× S_ (and that the learned reward function _R_<sup>ˆ</sup> ( _s, a, s_<sup>_′_</sup> ) is a sufficiently good approximation over such space to enable such training), as to ensure generalization to test-time humans which may have different starting states and reward functions. While this may seem like an unrealistic assumption, it becomes more plausible seen in the context of learning from/with many different humans, under the shared dynamics assumption from above. Indeed, assuming that one will be performing reward learning (and learning reward dynamics) from multiple humans can help with having this assumption satisfied, as discussed in Appendix A.6. 

**Claim 2** ( **Correspondence of Reward Modeling to DR-MDPs** ) **.** _If a reward modeling approach satisfies the 3 assumptions above, the learned reward function R_<sup>ˆ</sup> ( _s, a, s_<sup>_′_</sup> ) _will be equal to R_<sup>ˆ</sup> _θ_ ( _s, a, s_<sup>_′_</sup> ) _for some θ (which depends on the reward learning setup); as a consequence of this, when one uses RL to optimize_<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _R_ ˆ( _st, at, st_ +1) _, one is implicitly optimizing_ � _tH−_ 1 _R_ ˆ _θ_ ( _st, at, st_ +1) _where the exact value of θ depends on the training setup. Moreover, one can expect standard reward modeling done under such assumptions to generalize similarly at deployment time to how it would generalize if it had been trained modeling θ explicitly (under the implicit DR-MDP objective)._ 

_Informal proof of Claim 2:_ Consider someone giving reward feedback about a transition ( _st, at, st_ +1) at reward learning time. For simplicity, assume they evaluate the transition providing as feedback a reward value _rt_ directly. Let’s consider three cases (which are not comprehensive, but cover some of the setups we are most interested in): 

**Case 1: feedback comes from current** _θ_ **.** The reward feedback for the transition at time _t_ of each trajectory _ξ_ is collected from the reward function _Rθt_ , i.e. the reward function corresponding to the current state _st_ . When a reward modeling technique claims to have learned _R_<sup>ˆ</sup> ( _st, at, st_ +1), it has in fact learned _R_<sup>ˆ</sup> _θt_ ( _st, at, st_ +1). Note that this means that evaluations of transitions under different cognitive states than the current one are never learned, i.e., any _R_<sup>ˆ</sup> _θ_ ( _st, at, st_ +1) where _θ̸_ = _θt_ . At RL time, there may be a different distribution of starting states. Note that the system (despite not explicitly representing _θ_ ) will be able to distinguish between _θ_ s because of the state expressivity assumption (assumption 1). When optimizing � _tH−_ 1 _R_ ˆ( _st, at, st_ +1) during RL, the system will be implicitly optimizing<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _R_ ˆ _θt_ ( _st, at, st_ +1). By the coverage assumption, shared dynamics assumption, and the state expressivity assumption, at test time the policy should be able to infer the person’s cognitive state (insofar as it’s necessary to optimize the objective optimally), and thus be able to generalize to any initial state and cognitive state. 

**Case 2: feedback comes from a fixed, trajectory-dependent** _θ_ **.** The reward feedback for the transition at time _t_ of each trajectory _ξ_ is collected from a fixed reward function _Rf_ ( _ξ_ ), for some trajectory dependent cognitive state given by a function 

> 37In practice, even with a partially observable changing _θ_ , there can still be influence incentives. See Appendix A.6, and in particular the reference to (Carroll et al., 2022). 

> 38Note that the reward learning step is what determines the reward model, which in turn determines the resulting influence incentives. When the reward learning feedback comes from a “third-person perspective”, the AI system will have direct incentives to influence the annotator, rather than any person (which may or may not be present) in the evaluated trajectories. That being said, such incentives to influence the annotator may correspond to specific incentives to influence the person in the trajectories. We hope to explore these nuances in future work. 

43 

**AI Alignment with Changing and Influenceable Reward Functions** 

_f_ : Ξ _→_ Θ. Let’s consider _f_ which selects the reward function corresponding to the _final_ state _sH_ , i.e., a choice of _f_ such that _f_ ( _ξ_ ) = _θH_ . When a reward modeling technique claims to have learned _R_<sup>ˆ</sup> ( _st, at, st_ +1), it has in fact learned _R_ ˆ _θH_ ( _st, at, st_ +1) (where the reward will have different values depending on the trajectory considered, as _θH_ is trajectory dependent). Note that similarly to Case 1, at RL time, the system will be able to distinguish between the current _θ_ s, and plan what is the most advantageous _θH_ to try to induce (in terms of expected reward). When optimizing<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _R_ ˆ( _st, at, st_ +1) during RL, the system will be implicitly optimizing<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _R_ ˆ _θH_ ( _st, at, st_ +1). For the same reasons as in Case 1, we can expect the policy to generalize to any initial state distribution. Also, note that this same argument can be applied for other choices of _f_ , such as _f_ ( _ξ_ ) = _θ_ 0. In this case, the reward feedback for the transition at time _t_ of each trajectory _ξ_ is collected from the initial reward function _Rθ_ 0. 

**Case 3: feedback comes from a fixed, trajectory-independent** _θ_ **.** The reward feedback for the transition at time _t_ of each trajectory _ξ_ is collected from a single, fixed reward function _Rθ_ (where _θ_ may not even appear in the trajectory). When a reward modeling technique claims to have learned _R_<sup>ˆ</sup> ( _st, at, st_ +1), it has in fact learned _R_<sup>ˆ</sup> _θ_ ( _st, at, st_ +1). At RL time, the system will be able to distinguish between _θ_ s as in the previous cases (by assumption 1). When optimizing � _tH−_ 1 _R_ ˆ( _st, at, st_ +1) during RL, one is implicitly optimizing<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _R_ ˆ _θ_ ( _st, at, st_ +1) for the fixed value of _θ_ which one was eliciting feedback from at reward learning time. By the coverage assumption, shared dynamics assumption, and the state expressivity assumption (assumptions 1-3), at test time the policy should always be able to identify the person’s cognitive state (insofar as it’s necessary to optimize the objective optimally), leading to successful generalization. 

**What if assumptions 1-3 don’t hold in practice?** One might wonder what DR-MDP objectives current techniques would correspond to in practice without the assumptions above (and more case-specific ones we make later). First and foremost, without these assumptions, the reward function obtained by the reward learning step would almost certainly come from a mixture of cognitive states (and potentially of different individuals), whose evaluations are aggregated in potentially unstructured and conflicting ways (as the system isn’t able to fully disambiguate between cognitive states due to the state representation not being expressive enough). Any fixed mixture of rewards can generically be thought of as corresponding to a “privileged reward” objective (whose corresponding reward parameterization _θ_ may be unreachable, at it is based on an arbitrary amalgamation of different cognitive states Appendix A.9). However, as discussed in Section 5 and Appendix F.7, any privileged reward DR-MDP objective will still lead to potentially undesirable influence incentives (similarly to the initial reward objective), unless the reward function is somehow encoding the “correct” trade-off between preferences. Because the trade-offs between current selves encoded by current alignment techniques are quite unstructured and arbitrary in the absence of our simplifying assumptions, it seems unlikely that they will be encoding the “correct” trade-off without a careful accounting for it. This leads us to believe that the DR-MDP objective correspondences we provide under our assumptions are likely favorable interpretations. As a parallel, the implicit aggregation of preferences across different users which is performed by RLHF has recently been shown to be equivalent—under certain weaker assumptions—to the Borda count social choice rule (Siththaranjan et al., 2023). While this is a surprisingly structured “mixture”, it also has various undesirable properties—which is what one might have expected. 

## **F.2. Real-time Reward** 

All the methods are similar to real-time reward can be thought of as approximately falling under Case 1 from Claim 2. 

**RL Recommender Systems.** Most approaches for RL in recommender systems are based on doing offline RL, or doing on-policy training in simulation using learned human models that are trained to emulate historical engagement data (Afsar et al., 2021). In both cases, the reward signal (either in the static dataset used for offline RL, or for training the human simulator) comes directly from people’s interactions with the system: the reward is generally modeled to be essentially equivalent to user engagement (Thorburn, 2022; Afsar et al., 2021). This makes the reward learning step (from Appendix F.1) trivial, as the correspondence between behavior and reward is hardcoded. The resulting “reward model” is either the engagement labels themselves (i.e. in the case of offline RL), or a human engagement model trained on past engagement data. As discussed in Section 3 and in Case 1, optimizing<sup>�</sup><sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_R_(</sup><sup>_st, at, st_+1) at deployment time implicitly corresponds</sup> to optimizing<sup>�</sup><sup>_H_</sup> _t_ =0<sup>_−_1</sup><sup>_Rθ_</sup> _t_<sup>(</sup><sup>_st, at, st_+1).</sup> 

**TAMER.** Similarly to recommender systems, approaches such as TAMER (Knox et al., 2013), Deep TAMER (Warnell et al., 2018), or the EMPATHIC framework (Cui et al., 2020), have reward learning step in which the human provides feedback _rt_ in real-time in the deployment environment according to their current cognitive state _θt_ . Because of this, similarly to the recommender system setting, their optimization objective corresponds to the real-time reward objective. However, the feedback about AI behavior generally comes from a third-person perspective, complicating the correspondence. See the 

44 

**AI Alignment with Changing and Influenceable Reward Functions** 

section of “the original RLHF method” from Appendix F.3 for more details. 

**Multi-turn RL for LLMs with real-time feedback (with** _t_ = **conversation turn).** Although this is not currently known to be common practice, one could imagine a variant of the standard RLHF setup for LLMs (e.g. that of Ouyang et al. (2022)) in which a single user, over the course of normal usage of a language model is providing feedback for each model output: this could be via thumbs up/down (as is currently present in the ChatGPT interface), or if at every timestep the user is presented with two output options which they need to select between in order to continue the conversation (as in some early versions of Claude). By having the user provide feedback about the latest AI output at every timestep of the conversation, this would be equivalent to training a reward model with rewards always conditional on the current cognitive state of the person. If one were to then to optimize cumulative reward under such reward model, this would be similar to optimizing the real-time reward objective. 

## **F.3. Final Reward** 

**Multi-turn RL for LLMs with final feedback (with** _t_ = **conversation turn).** Similarly to the RLHF variant from Appendix F.2, one could imagine a variant of reinforcement learning from human feedback in which the user provides approval labels (e.g., thumbs-up or thumbs-down) which evaluate the entire conversation had with the LLM (in this setup, the feedback would only be given at the end of the conversation). If for simplicity one assumes that all conversations are of the same length (say, _H_ ), this would lead to learning a reward model _R_<sup>ˆ</sup> _θH_ . Optimizing for cumulative reward with such a reward model would be similar to using the final reward DR-MDP objective. 

**The original RLHF method.** Consider the RLHF method from Christiano et al. (2017), in which the user provides preference feedback after viewing snippets of AI behaviors. If the length of the snippets is equivalent to the horizon length (i.e., the snippets are full trajectories), then this setup is most similar to the final reward objective: insofar as the preferences of the person giving feedback are changing while viewing the trajectory, it seems plausible that they would retroactively evaluate the trajectory based on their final point of view at time _t_ = _H_ , i.e., using _θH_ . Optimizing a reward model learned this way seems most similar to optimizing the final-reward objective<sup>�</sup><sup>_H_</sup> _t_<sup>_−_1</sup> _RθH_ ( _st, at, st_ +1), where _θH_ is the cognitive state realized at the end of the trajectory. Note that while this is somewhat similar to Case 2 from Appendix F.1, the trajectories being evaluated likely do not include information about the person giving feedback, invalidating assumption 1. A different (and slightly more realistic) assumption may be that each person providing feedback initially approaches each annotation with the same initial cognitive state _θ_ 0 (which is trajectory independent, making this setting somewhat similar to Case 3), and progressively forms their opinion about the trajectory as they view each individual AI action, ultimately evaluating the trajectory from the point of view of their final option (captured by their cognitive state _θH_ ). Even if the annotator’s cognitive states were unobserved at reward learning time, by performing RL with the learned reward model _R_ ˆ _θH_ ( _st, at_ ), the resulting system should still be able to find the policies which maximize cumulative reward under the annotators’ final-reward over the partial observability (because despite not observing _θ_ , the system gets to see the reward signal, and can find the policies that maximize it _in expectation_ ). 

**Standard RLHF for LLMs (with** _t_ = **token).** If one considers each “timestep” as generating an individual token, the current practice of RLHF for LLMs (Ouyang et al., 2022) may be thought of as similar to optimizing final reward for similar reasons to the previous paragraph. Consider annotators as providing comparisons based on their retrospective reward-evaluations for each LLM response they’re presented with: i.e. they first assign each response _i_ a score according to the cognitive state that results from reading such response, _Rθ_<sup>(</sup><sup>_i_</sup> _H_<sup>), and then pick the response with highest cumulative reward</sup> according to its respective final reward function. This is somewhat stretching the interpretation of preference changes, as it models the LLM’s capacity to influence the user’s preference (for the current response relative to others) with every additional token generated. And as in the case above, this also requires assuming that each annotator’s cognitive state is “reset” to a common _θ_ 0 when starting to evaluate each output (potentially based on the annotation guidelines they have been provided). 

## **F.4. Initial Reward** 

**TI-Unaware Reward Modeling.** Consider Algorithm 5 from Everitt et al. (2021b): note that it essentially encodes the initial reward DR-MDP objective. This is one of the approaches presented by Everitt et al. (2021b) to avoid influence incentives. As discussed in Appendix C.3 and Section 5, although this algorithm (and DR-MDP objective) avoid “direct” influence incentives, it can still lead to influence incentives as defined in Definition 7. 

**Long-horizon RL for LLMs (** _t_ = **conversation turn, uninfluenceable** _θ_ **at reward learning time or mismatch in reward** 

45 

**AI Alignment with Changing and Influenceable Reward Functions** 

**learning/deployment horizon).** If one were to take a longer-horizon perspective than in other subsections, and model the person’s preferences as not being meaningfully changed during the reward learning process, this seems similar to learning _Rθ_ 0. This may be a reasonable modeling choice if one is using a form of reward learning such as GATE (Li et al., 2023) to obtain a reward model, which captures what the user initially wants (as in the example of Charlie from Section 3.2). If such a reward model is then used to optimize cumulative reward over long-horizon simulated interactions, this would be equivalent to optimizing _U_ IR. The optimal policy under _U_ IR should then influence the user optimally (with actions personalized according to the preferences _θ_ 0) towards whatever cognitive states are most conducive towards long-term reward under _θ_ 0. 

**Preferences Implicit in the State of the World.** The approach proposed by Shah et al. (2019b), based on inferring the human’s preferences based on the initial state of the environment, can be thought of as learning the _Rθ_ 0 reward model (which requires additional simplifications, as preferences in the initial state of the world may come from different timesteps, and thus conflict). As in the case above, optimizing cumulative reward with this kind of reward model seems similar to optimizing the initial-reward objective _U_ IR. 

**Inverse Reinforcement Learning.** Inverse Reinforcement Learning (IRL) techniques (Russell, 1998; Ng & Russell, 2000; Abbeel & Ng, 2004; Ziebart et al., 2010) can also be thought of as roughly similar to the initial reward objective if assuming that people’s cognitive states wouldn’t be affected by providing demonstrations (i.e., the demonstrations would be provided consistent with the person’s initial reward function _θ_ 0). One then optimizes the recovered reward function over a horizon _H_ with RL, leading to the _U_ IR objective. 

## **F.5. Natural Shifts Reward** 

**“Natural Distribution” from Farquhar et al. (2022)** . The idea of natural shifts, and evaluating reward from its perspective, is also present in Farquhar et al., specifically in Equation 5. 

**“Natural Shifts” from Carroll et al. (2022)** . The correspondence between the “natural shifts” objective from Carroll et al. and the the “natural reward” objective from Table 2 is simple, as the objective is written and discussed in similar terms. The main differences are that they treat _θ_ strictly as preferences, rather than cognitive states, and do not use the formalism of DR-MDPs. 

## **F.6. Myopic Reward** 

**Myopic recommender systems.** Despite a recent push towards using RL for training recommender systems (Afsar et al., 2021), most currently deployed recommender systems optimize engagement (and other metrics) only myopically (Thorburn, 2022).<sup>39</sup> While these metrics are not usually formalized in terms of reward, one can consider the probability of engagement as a reward signal, as discussed in Appendix F.2. As the engagement signals depend on the user’s current reward function (e.g. their preferences), the optimization objective is equivalent to the myopic reward objective from Table 2. 

**Standard RLHF used for LLMs (** _t_ = **conversation turn).** Consider the standard RLHF procedure considering each timestep as being equivalent to an AI conversation turn (as in one of the cases in Appendix F.3). Viewed this way, standard RLHF is simply optimizing the reward over a single action choice, and can be viewed as a bandit setting (Ahmadian et al., 2024). In light of this, performing reward learning in this setting seems similar to obtaining the reward model _Rθ_ 0 (or _Rθ_ 1, depending how one models the feedback). When performing the standard RL component of RLHF, generally one only optimizes the next response’s reward (rather than the multi-turn conversation reward). Viewing each AI response as a single action, this makes this training setup similar to the myopic reward objective. Using a system trained this way to generate multiple responses to user queries is equivalent to replanning with planning horizon of 1 (see Appendix D.6). 

## **F.7. Privileged Reward** 

**Methods for removing cognitive biases from reward inference.** In Table 1 we included Evans et al. (2015) as an example of reward inference work which tries to infer the “true preferences” of the human, in light of their feedback (and cognitive states _θ_ ) appearing inconsistent. Other work of this kind could include Shah et al. (2019a), if one were to view all preference changes as a form of bias. Most reward learning techniques have a component of this objective, in that they try to debias and denoise human feedback by generally making a Boltzmann Rationality assumption (Jeon et al., 2020). 

**Ideal observer theory (Firth, 1952) and coherent extrapolated volition (Yudkowsky, 2004).** While they are not a 

> 39However, as discussed in Appendix E.2, in some cases myopic optimization may be implicitly equivalent to long-horizon RL. 

46 

**AI Alignment with Changing and Influenceable Reward Functions** 

practical approaches, these (highly related) proposals of what alignment should look like in spirit are clearly in line with the privileged reward objective. However, the privileged reward that either of these views are referring to are clearly not “reachable” in any meaningful sense, as they correspond to perspectives of practically unrealizable “idealized” agents—in our framework, they can best thought of as an “ideal cognitive state”. Therefore, connecting our framework more explicitly to these perspectives would require extending it to handling unreachable reward functions, as discussed in Appendix A.9. 

# **G. Additional Related Work from Philosophy, Economics, and AI** 

## **G.1. Philosophy** 

**Early work on personal identity over time and implications for rational decision-making.** While the nature of personal identity under changing selves has been discussed for centuries (Locke, 1689), to the best of our knowledge Parfit (1982) was one of the first to discuss its implications with regards to our conception of rationality. In particular, Parfit describes the challenge with being _timelessly_ concerned with evaluating one’s life as a whole, without considering time—he rejects this as a practical possibility because of the reality that one inhabits time, and every evaluation comes from the perspective of a particular time. With DR-MDPs, one could say we are trying to explore different approaches for an AI assistant to be timelessly concerned in this way for the wellbeing of a person: while the ultimate goal of finding a “correct” timeless evaluation may be futile, even settling on reasonable evaluations is challenging. The arguments from Parfit (1982) were further expanded in the seminal work “Reasons and Persons” (Parfit, 1984). Of particular note is Parfit’s “present aim theory”, according to which an individual’s rational actions should be guided by their present aims or goals, without giving special weight to their future aims or goals (which seems broadly equivalent to our initial-reward objective _U_ IR( _ξ_ )),<sup>40</sup> and Parfit’s “self-interest theory”, which holds that a person should make decisions based on what will be best for them in the long run, even if it conflicts with their present desires or goals (the corresponding objective in our framework seems less clear, as “what is best in the long run” is not specific enough). 

**Welfare and rationality under changing preferences.** Around the same time, Griffin (1986) also criticizes the “totting-up model” of well-bring, according to which we should simply sum well-being over time. There have been many philosophical works focused on the topic of personal welfare in the context of changing preferences: Velleman (1991) considers the relation between the welfare value of a temporal period in someone’s life and his welfare at individual moments during that period. Rosati (2013) describes the “narrative thesis”, which posits that the way we think of the storyline of our life contributes (in it’s own right) to our well being, and echoes related psychological theories (Bauer et al., 2008). Bykvist (2006) states that, for judging inter-temporal decisions, one shouldn’t simply look at a single timestep’s point of view—we should consider the potential people we could become, and how _they_ would evaluate the worlds they are in. Note that this assumes that we trust the assessments and point of view of future selves, which is questionable if we are worried about undue influence. Indeed, Ullmann-Margalit (2006) questions the idea that one could possibly be rational about “big decisions” which change the self, claiming that there is no footing for a rational choice in these situations, as the “rationality base” changes as a consequence of the decision. Building on Bykvist and Ullmann-Margalit, Paul (2014) and Callard (2018) argue that there is no rational basis for making decisions that change the self. Pettigrew (2019) expands on this line of work, and proposes a theory of individual decision making under changing selves based on taking a weighted average between the utility functions of different selves, challenging the notion of “impossibility of grounding rationality” under changing selves. While Paul did not find it convincing (Paul, 2022), we think the framework proposed by Pettigrew makes significant steps forward. That being said, challenges remain with regards to the details of how weights would be chosen in practice for multi-step decision making: in particular, if weights are re-assessed at every decision making node, it seems even reasonable choices of weights could lead to inconsistent plans. Also, it seems unclear why one could expect a clean separation between one’s current weights for different selves, and their current utility function: for instance, wouldn’t the utility function of Bob from Figure 1 already include information about how much Bob would want to weigh being a happy conspiracy theorist in the future, as is (implicitly) the case in our example?<sup>41</sup> The main difference between Pettigrew (2019) and our work is that while Pettigrew is squarely focused on human decision making, DR-MDPs can instead be thought of as focusing on choosing objectives that lead to reasonable (and consistent) AI plans, which implicitly account for all relevant selves. Another significant difference is our greater focus on the role of influence, and its implications for the legitimacy of the resulting preferences. On first impression, Pettigrew’s framework may seem more flexible, as it accounts for uncertainty in future weights, while DR-MDPs assume that the dynamics of reward functions are known. However, DR-MDPs can still 

> 40Potentially when used under re-planning, which is discussed in Appendix D.6. 

> 41This is related to discussions of how meta-preferences may be easily expressible in our framework if the state were to include enough information to recover _θ_ from it, as discussed in Appendix F.1. 

47 

**AI Alignment with Changing and Influenceable Reward Functions** 

account for uncertainty in future outcomes (and reward functions) using stochastic transitions (even though we don’t do this in our examples). For a recent comprehensive review and synthesis of philosophical positions on the problems of changing selves, including a more in-depth summary of Pettigrew’s framework, see Strohmaier & Messerli (2024). 

**Ethics of influence and of nudging.** There is a lot of philosophical work on the ethics of influence and manipulation (Noggle, 2020). A specific area closely connected to our issue involves the ethical considerations of “nudging”. This concept emerged from behavioral economics and refers to the efforts of institutions to steer the behavior and decision-making of groups towards certain outcomes (Thaler & Sunstein, 2008). Our problem setting is very closely related: in our case, it is an AI system (rather than an institution) that is deciding whether to nudge a user. Perhaps unsurprisingly, the “optimality” and “acceptability” of nudging in the literature are similarly unclear: while nudging was originally promoted as a tool to encourage pro-social outcomes, when it is ethical or overly paternalistic has often been contested (Hansen & Jespersen, 2013; Hausman & Welch, 2009; Thaler, 2018). There are various philosophical works which propose frameworks for external decision-makers to assessing the ethics of whether to perform a specific nudge (Paul & Sunstein, 2019; Pettigrew, 2022). In particular, Paul & Sunstein (2019) claim that a nudge is legitimate if the nudged person is better off, _as judged by themselves_ after the nudge. Pettigrew (2022) points out that this heuristic can be misleading, in the case that the nudge was illegitimate (e.g. if it manipulates the person to have different preferences), and proposes a stronger condition as heuristic: that people agree, before and after the nudge, that the nudge was beneficial.<sup>42</sup> Note that the property of Unambiguous Desirability proposed in Section 5.1 can be thought of as a generalization of the heuristic proposed by Pettigrew (2022), for arbitrary multi-timestep nudges in the form of AI policies. 

**Work at the intersection of AI and philosophy.** Discussions about what forms of influence are appropriate have also taken place at the intersection of philosophy and artificial intelligence: there have been works on value changes (Ammann, 2024), preference change (Kolodny, 2022; Zhi-Xuan et al., 2024), influence (Benn & Lazar, 2022; Bezou-Vrakatseli et al., 2023; Gabriel et al., 2024), and manipulation (Benn & Lazar, 2022; Carroll et al., 2023; Gabriel et al., 2024). The concept of “informed preferences” (Gabriel, 2020), ideal observer theory (Firth, 1952), and Coherent Extrapolated Volition (CEV) (Yudkowsky, 2004) also relate to our work, as we discussed in relation to privileged reward Appendix F.7 (and other appendix discussions, such as that of Appendix B.3). Various works have also tackled the problem of whether it is possible to attribute intent to AI systems actions, and how one could do so (Ward et al., 2024; Halpern & Kleiman-Weiner, 2018). System intent and incentives for influence are closely related (Carroll et al., 2023), and intent has already been studied as a coordination mechanism across time for individual decision-making under changing preferences (Bratman, 1987). 

## **G.2. Economics** 

**Early work on welfare under variable tastes.** While others have alluded to changes in tastes and its implications for welfare (Samuelson, 1937; Hayek et al., 1941), to our knowledge Harsanyi (1953) was the first economist that investigated these issues in more depth. In this work, Harsanyi considers a notion of welfare grounded in what people say they prefer rather than in external normative principles such as social welfare. Note that this is a normative stance in its own right, and is similar to how our notions of rewards are grounded in what people say they want. Moreover, unlike our framework, Harsanyi’s notion of welfare requires assuming comparability between the utility judgements of a person before and after their preference change. A similar move is taken by von Weizsacker¨ (1971), who builds on works such as that of Peston (1967). Elster (1979) discusses the limitations of von Weizsacker’s assumptions in more depth, emphasizing¨ the challenges regarding paternalism and which perspectives should be considered to ground welfare judgements when preferences change—which are central to our work. In “Sour Grapes” (Elster, 1983), Elster later also discusses in depth a specific class of preference changes which occur unintentionally to oneself, namely “adaptive preferences”. In the same work, Elster also briefly discusses the limitations of state-dependent preference formulations (relevant to Appendix A.5). 

**Explaining away preference changes as time-inconsistent discounting.** Shortly after Harsanyi’s work, Strotz (1955) studied the phenomenon of time-inconsistency in human’s behaviors. Why do we not save up for retirement enough, and then regret it? Strotz showed that only exponential discounting leads to consistent (re-)planning, therefore people must implicitly not be using that kind of discounting (as they exhibit time-inconsistent behavior). He then discusses two ways that people can account for their time-inconsistency: via commitment devices, or by only considering plans that they would actually be able to follow through on without inconsistency.<sup>43</sup> Note that this stance is implicitly still assuming 

> 42However, there is additional nuance here, in that Pettigrew (2022) only requires people’s _global_ utilities to judge the nudge positively (before and after the nudge). Indeed, Pettigrew distinguishes between _local_ and _global_ utilities: the former encode one’s values at a point in time time, and the latter—which assign some weight to the local utilities at other times—are what should be used to make decisions. 43This analysis was later corrected by Pollak (1968). 

48 

**AI Alignment with Changing and Influenceable Reward Functions** 

that people’s underlying preferences are static, but just that their discounting scheme is such that they would exhibit time-inconsistent behaviors nonetheless. This move of “explaining away the appearance of preference changes” by casting them as suboptimal discounting with fixed preferences ended up influencing much of the later work on the topic, as reviewed by (Loewenstein et al., 2003). Even though the model of hyperbolic discounting may have sufficient explanatory power of people’s decision-making in many settings that economics is interested in (Benzion et al., 1989; Chabris et al., 2008), this is not the case more broadly (Loewenstein & Prelec, 1992; Frederick et al., 2002; Loewenstein et al., 2003). 

**Shying away from modeling changing preferences.** Why did early economics works—with few exceptions—avoid analyzing _changing_ preferences? George (2001) and Grune-Yanoff & Hansson¨ (2009) give various reasons: preference creation and change have historically been considered topics that lay outside the scope of economics;<sup>44</sup> macroeconomists believed that institutional change (relative to changes in individual’s preferences), is by far the more important explanatory factor of economic growth; and maybe most importantly, many microeconomists were of the conviction that human preferences ultimately do not change, and even if they did, it was mathematically counterproductive to model such changes. The most impactful work from this last camp was undoubtedly that of Stigler & Becker (1977). They go as far as to say that “no significant behavior has been illuminated by assumptions of differences in tastes”, and that analyses considering changing tastes “give the appearance of considered judgement, yet really have only been ad hoc arguments that disguise analytical failures”. Gr¨une-Yanoff & Hansson (2009) interpret their position as follows: 

“This position may be interpreted either as the ontological claim that preferences indeed are stable, or alternatively as the methodological claim that explanations based on stable preferences are better than those that refer to preference changes. The second interpretation can be based on the assumed relation between explanatory power and simplicity: explaining any conceivable human behaviour through the paradigm of individuals maximizing utility constrained by income and present capital stocks is simpler than supposing that tastes change.” 

While we agree with the risk of introducing unnecessary formal complexity, we think that in the context of AI interactions with humans, influence effects are too important to be ignored.<sup>45</sup> And as we show in our analysis, ignoring such effects has a cost—that they will likely be optimal under standard objective functions (or notions of welfare, to use the language of economists). 

**Egonomics, weakness of will, and adaptive preferences.** A notable line of work in economics is that of weakness of will and self control problems, introduced by Schelling (1978) with his notion of “egonomics”. This area investigates questions of self control and preference change, in particular with respect to internal conflict and addictive behaviors such as smoking. Schelling (1985) discusses the enforcement of rules for oneself, which is relevant to our discussion: people are not always able to commit to the plans that they agree are good for them, often leading them to turn to external accountability partners or enforcers. They play a similar role to the AI systems in our work, as they aggregate across the wishes of the person at different times, and try to encourage their best guess of the behavior that the person would ultimately want for themselves.<sup>46</sup> Our work sidesteps most of these issues around consistency of plans and self-control (Pollak, 1968) by considering an AI assistant’s actions, which unlike humans, can credibly commit to carry out a plan (assuming the person cannot switch it off). Importantly, the settings considered by these works are ones in which the normatively desirable course of action is clear, which removes the main complications of dealing with changing preferences: the notion of what rational behavior should consist of remains mostly unthreatened. Concurrently, Elster (1985) interprets weakness of will as a collective action problem between the different selves. For a survey of other works in the literature of weakness of will, see Ainslie (1975). 

**Recent economics work has started contending with changing preferences more directly.** In recent decades, there have been many more works on the topic of changing preferences (Loewenstein et al., 2003; Grune-Yanoff & Hansson¨ , 2009). In particular, Loewenstein et al. (2003) identifies several sources of preference change: habit formation, satiation, visceral factors, maturation, conditioning, social influences, and motivated taste change. George (2001) formulates an theory of individual welfare that can account for changing preferences by appealing to second-order preferences. To address the regress problem, this work argues that preference changes are most commonly first-order ones, and even when second-order preferences occur, as long as they don’t move in tandem with first-order changes, welfare assessments are still possible. More recently, Bernheim et al. (2019) attempt to model and unify various preference change phenomena under a single descriptive theoretical model, according to which individuals choose their preferences according to what they expect will 

> 44On this point, see also von Weizs¨acker (1971) and Pollak (1978). 

> 45For further criticism of Stigler & Becker (1977)’s position, see Pollak (1978). 

> 46The usage of “self” in our work comes with similar caveats to those described by Schelling (1984), although we recognize that this usage is vague and arguably misleading—for some criticisms, see how the usage by Schelling was criticized by Elster (1985). 

49 

**AI Alignment with Changing and Influenceable Reward Functions** 

maximize their utility (subject to their level of “open-mindedness”). The work from Dietrich & List (2013) is also of note: they also propose a descriptive model of preference change, based on “motivationally salient” properties of alternatives available to the agent changing. However, both of these descriptive accounts have yet to be tested (to our knowledge), and it’s unclear what the normative implications for decision making of this model should be—which are the focus of our paper. 

**Unambiguous Desirability and Individual Rationality.** The property of unambiguous desirability was inspired by the notion of “individual rationality” from algorithmic game theory (Nisan et al., 2007), which captures the notion of whether any of the individuals involved in an ongoing deal would ever prefer to defect. This is also known as a “participation constraint” or “voluntary participation” (Jackson, 2014). 

## **G.3. AI** 

**Multi-objective MDPs.** With a choice of _U_ ( _ξ_ ), one implicitly replaces the multiple competing notions of optimality (corresponding to each _θ_ ) with a single one. The process of choosing a single _U_ ( _ξ_ ) which implicitly reduces a DR-MDP to an MDP, is similar to the _scalarization_ step in Multi-Objective MDPs (Roijers et al., 2013) which reduces a MOMDP to an MDP, which similarly requires an implicit _value judgement_ (Chankong & Haimes, 2008). However, DR-MDPs importantly differ from MOMDPs, in that the objectives which should be used to evaluate a trajectory may depend on the trajectory itself (as the actions taken can affect the selves that are realized). Relatedly, MOMDPs don’t keep track of which reward function was associated with each step (as it’s meaningless in their framing). 

**Interdisciplinary AI work.** The adaptive and changing nature of human feedback has also been emphasized by Lindner & El-Assady (2022). We think there a good area of inspiration for tentative solutions is that of Fiduciary AI (Benthall & Shekman, 2023). More broadly, our conclusion about the challenges of avoiding normative choices when operationalizing alignment rings similar to the points made by Dobbe et al. (2021) and Kirk et al. (2023). 

**Welfare under conflicting preferences.** One of the works which is most related to ours is Kleinberg et al. (2022): in the setting of recommender systems, they also study what should be conceived of as user welfare, focusing on preference conflict. In particular, they model users as having “system 1” and “system 2” preferences that can be in conflict, and show how only optimizing engagement will often be insufficient to guarantee welfare. Our work can be thought of as extending theirs to considering many possible preferences that can change over time, thus modeling change in addition to conflict. Moreover, we don’t assume access to any ultimate notion of welfare (which in their case is the judgement of system 2). 

**Algorithmic amplification in social media, and** _π_ **noop.** The study of algorithmic amplification in social media (Thorburn et al., 2022; Ribeiro et al., 2023; Huszar et al.´ , 2021) can be thought of as a study of influence emerging from specific algorithmic choices. Notions of amplification also need to be specified relative to a “neutral” baseline, similarly to our notions of influence (Definition 6): what baseline is most appropriate has been subject to debate (Laufer & Nissenbaum, 2023; Thorburn, 2023). Maybe the most common choice in practice has been comparing to a reverse chronological recommender (Huszar et al.´ , 2021; Milli et al., 2023), but others include comparing to others recommender systems (Fast et al., 2023), no platform at all (Allcott et al., 2020), or random recommendations (Carroll et al., 2022). 

**Performative prediction, performative power, and preference influence.** An interesting line of work which has emerged in recent years is that of performative prediction (Perdomo et al., 2020) and performative power (Hardt et al., 2022), which concerns itself with the capacity of classifiers to affect the distribution of their future inputs. This idea is similar in spirit to the work of Krueger et al. (2020), and is connected to our concern with AI systems’ capacity to influence humans. However, we see various reasons to prefer the RL formalism to that of Hardt et al. (2022) for the types of influences were are interested in: performative prediction and power are mostly focused on firms which operate in sequential decision problems (e.g. domains in which the algorithm’s choices affect future users’ behavior), but use algorithms that myopically optimize over only the next timestep’s outcomes—from this perspective, they only allow to model 1 of the 8 objectives we consider in Table 2. For instance, to the best of our understanding, performative power (Hardt et al., 2022) can be thought of as a measure of how much a firm can shift users over the course of _a single timestep_ , if they choose to do so. The steering analysis of ex-ante and ex-post optimization only performs a one-timestep lookahead, feels like a less natural formalism for the multi-timestep nature of most preference changes—especially if one considers that the RL formalism solves the multi-timestep generalization of the ex-post optimization problem by design: in RL training, the human’s adaptation to the AI is already factored into how the AI should be making decisions in order to maximize the multi-timestep objectives. In short, the lens of RL seems strictly more expressive and more suited to our purposes than that of performative prediction, but comes at the cost of additional computational challenges. As a final point of comparison, the framing of Hardt et al. (2022) is mostly focused on the misalignment between firms and targets of the firm’s algorithms—focusing on the power 

50 

**AI Alignment with Changing and Influenceable Reward Functions** 

that firms have to steer them to their benefit (under well-defined metrics). Instead, we can be thought of as focusing on the problem of “steering oneself” with the help of an AI system, and the challenges which remain in determining an appropriate metric for success, as discussed in relation to “egonomics” (Schelling, 1978). Essentially, while we recognize that firm-user misalignment is a very significant reason for worry, we focus on the challenges that would remain even if AI systems were to be developed solely with user alignment in mind. 

**Social choice theory.** Our setting shares various similarities with preference aggregations across multiple individuals, as mentioned in Section 1. The problem of social aggregation is studied by social choice theory (List, 2022; Brandt et al., 2012), which mainly differs from our framework in that there is no temporal dependency between elements of the decision which is being made. There have also been recent works discussing the parallels between social choice and AI Alignment (Mishra, 2023; Conitzer et al., 2024), in particular with respect to RLHF. While there has been some work focusing on collective decision-making across time (for individuals who can change their preferences), these works mostly ignore the influence incentives which emerge from their notions of optimality (Parkes & Procaccia, 2013; Freeman et al., 2017; Kulkarni & Neth, 2020). Indeed, to our understanding, the objectives proposed by these works could lead to undesirable influence incentives: for example, in Parkes & Procaccia (2013) the optimal social choice function (i.e. policy for the social choice MDP) may initially take actions dispreferred by everyone if this can influence future preferences to be in accordance with one another (guaranteeing future unanimity). An interesting direction for future work would be to consider traditional social welfare functions (e.g. Rawlsian, Nash, Utilitarian, etc.) as objectives for the aggregations across the different selves. However, in some preliminary investigations in this direction, it seemed to us that such approach would not necessarily achieve more desirable influence properties than the objectives we considered in Table 2. 

**Reward uncertainty in MDPs.** There have been some works accounting for uncertainty in reward functions: most relevant is the work by Regan & Boutilier (2010), who consider Imprecise Reward MDPs, in which there is a feasible set of reward functions that cannot be disambiguated by, e.g., acting in the environment. For such setting, they define the optimization objective in terms of minimax regret, that is, they aim to minimize the maximum regret incurred if the worst reward function from the feasible set were to be chosen. We could have also included this criterion in our analysis and in Table 2, but we are confident it would also run into issues—minimax regret in this setting would require comparing regret across different possible reward functions, requiring “interpersonal” comparisons that could always be set to be in favor of undesirable manipulation incentives. Other works also account for reward uncertainty, but assume that there is one true Markovian reward function that one can learn about, and one should use to evaluate trajectories (Hadfield-Menell et al., 2016; Desai, 2017; Chan et al., 2019). A gap in the literature is work which tries to disambiguate between reward changes, and updates in belief regarding reward functions (which we discuss briefly in Appendix A.3). 

51 


**COLLABLLM: From Passive Responders to Active Collaborators** 

**Shirley Wu**<sup>1</sup> **Michel Galley**<sup>2</sup> **Baolin Peng**<sup>2</sup> **Hao Cheng**<sup>2</sup> **Gavin Li**<sup>1</sup> **Yao Dou**<sup>3</sup> **Weixin Cai**<sup>1</sup> **James Zou**<sup>1</sup> **Jure Leskovec**<sup>1</sup> **Jianfeng Gao**<sup>2</sup> 

http://aka.ms/CollabLLM 



<!-- Start of picture text -->
① Context state ( 𝒙 ) … ② Response  𝒚<br>I need to write about how optimism  To get us started, what kind<br>can improve our well-being. of tone are you aiming for?<br>③ Collaborative Simulation<br>Forward Sampling Reward Computation<br>#1 #2 #3<br>(𝒙, 𝒚) … Extrinsic Reward ④ Multiturn-aware<br>e.g., Performance Reward<br>#1 #2 #3 Intrinsic Reward RL finetuning<br>Real-world or  Policy<br>Simulated User Interactivity Efficiency 𝝅𝜽 𝒚𝒙<br>Online generation<br><!-- End of picture text -->

Figure 1: COLLABLLM Framework: Given a context 1 , the model generates a response 2 to maximize long-term collaboration gains, termed _Multiturn-aware Rewards_ (MR). During training, MRs are estimated via 3 collaborative simulation, which forward-samples conversations with simulated users. Finally, 4 reinforcement fine-tuning is applied using the MRs. 

# **Abstract** 

Large Language Models are typically trained with next-turn rewards, limiting their ability to optimize for long-term interaction. As a result, they often respond passively to ambiguous or open-ended user requests, failing to help users reach their ultimate intents and leading to inefficient conversations. To address these limitations, we introduce COLLABLLM, a novel and general training framework that enhances multiturn human-LLM collaboration. Its key innovation is a collaborative simulation that estimates the long-term contribution of responses using _Multiturn-aware Rewards_ . By reinforcement fine-tuning these rewards, COLLABLLM goes beyond responding to user requests, and actively uncovers user intent and offers insightful suggestions—a key step towards more humancentered AI. We also devise a multiturn interaction benchmark with three challenging tasks such as document creation. COLLABLLM significantly outperforms our baselines with averages of 18.5% higher task performance and 46.3% 

improved interactivity by LLM judges. Finally, we conduct a large user study with 201 judges, where COLLABLLM increases user satisfaction by 17.6% and reduces user spent time by 10.4%. 

# **1. Introduction** 

Modern Large Language Models (LLMs) excel at generating high-quality single-turn responses when given wellspecified inputs. However, real-world users often do not fully articulate their intents and sometimes initiate conversations with an imprecise understanding of their own needs (Taylor, 1968). As a result, users routinely refine their requests post hoc through iterative corrections, which can increase frustration, hinder effective task completion, and reduce conversational efficiency (Amershi et al., 2019; Zamfirescu-Pereira et al., 2023; Wang et al., 2024; Kim et al., 2024). Therefore, an open problem is to train models that actively guide users in clarifying and refining their intents, and helps them achieve their goals. This key challenge would improve user satisfaction and efficiency and streamline human-LLM interactions—especially as LLMs are being applied to real-world tasks that are increasingly complex and open-ended. 

1Stanford University 2Microsoft 3Georgia Tech. Correspondence to: <shirwu@cs.stanford.edu>, <mgalley@microsoft.com>. 

_Proceedings of the 42_<sup>_nd_</sup> _International Conference on Machine Learning_ , Vancouver, Canada. PMLR 267, 2025. Copyright 2025 by the author(s). 

1 

**COLLABLLM: From Passive Responders to Active Collaborators** 



<!-- Start of picture text -->
𝒙 … 𝒕𝟏:𝒌−𝟏 𝒖𝒌 … 𝒎𝒌 … 𝒖𝒌+𝟏 …<br>Training 𝒚 EvaluationNext-turn Single-turna<br>Rewards History Current user turn Current model turn Future turns<br>Preference / Reward Dataset Policy Model 𝝅𝜽 𝒚𝒙 CollaborativeSimulation 𝑹( | … , ) FinetuningRL<br>Ineffective Collab. Effective Collab.<br>I need to write about how optimism can improve our well-being I need to write about how optimism can improve our well-being<br>Here‘s a piece for you: To get us started,  what kind of tone are you aiming for?<br>Real-world The Power of Optimism: Unlocking a Brighter You (Many tokens) A.Also, do you want to highlight its Uplifting B. Inspiring C. Heartfelt and personal role in resilience or relationships?<br>Deployment The tone is too formal and examples are too old-school.<br>I‘m aiming for (B). Touching on resilience and how it helps in relationships would be great!<br>Hey there, friend! Are you ready to join the optimism revolution?The Optimism Revolution: Unleashing Your Inner Power I‘d like to propose  an opening paragraph to set the tone:<br>(Many tokens) (Short paragraph)<br>Perhaps we can  add anecdotes or personal experience to  make it more impactful.<br>(Many back-and-forth turns) (Reach user satisfaction quickly)<br>Evaluation : Frustrating : Low Efficiency  (1.39k tokens read)  : Very helpful & efficient : High Efficiency  (1.39k tokens read)<br>: Low Quality  (BLEU=0.32)   : Low Interactivity  (LLM Judge score=0.2) : High Quality  (BLEU=0.46)   : High Interactivity  (LLM Judge score=0.8)<br>(a) Non-collaborative LLM (b) Ours: CollabLLM<br><!-- End of picture text -->

Figure 2: Real examples from COLLABLLM and non-collaborative LLM fine-tuing. (a) Non-collaborative LLM fine-tuing relies single-turn rewards on immediate responses, which exhibits passive behaviors that follow the user’s requests, leading to user frustration, less efficient process, and less satisfactory results. (b) COLLABLLM incorporates Multiturn-aware Rewards from collaborative simulation, enabling forward-looking strategies. This results in more high-performing, efficient, and interactive conversations that anticipate future needs, propose timely clarification, and provide insightful suggestions. 

A notable limitation of established fine-tuning techniques, such as Reinforcement Learning from Human Feedback (RLHF) (Ouyang et al., 2022), is that they primarily reward LLMs for immediate, single-turn responses, reducing their incentive to seek clarification or assist users in refining their intents or preferences. As a result, commonly used LLMs tend to prioritize direct answers, even though seeking additional context would enhance task completion and increase user satisfaction (Kim et al., 2024). 

Here we introduce **COLLABLLM** , a novel and general training framework that improves the ability of LLMs to effectively collaborate with humans in multiturn scenarios (Gao et al., 2019; Balog & Zhai, 2023; Rahmani et al., 2023). The key innovation of COLLABLLM is to promote LLMs’ forward-looking behavior that leads to longterm collaboration gains (Figure 1). We introduce a collaborative simulation module that samples future conversations with users to estimate the long-term impact of model responses across multiple turns, a measure we term the _Multiturn-aware Reward (MR)_ . The MR function evaluates responses by incorporating both extrinsic metrics, such as task-specific success, and intrinsic metrics, such as efficiency, to holistically assess collaboration quality ( _cf._ Section 3). By fine-tuning with RL algorithms (Rafailov et al., 2023; Schulman et al., 2017) on MRs, COLLABLLM promotes responses that lead to better task completion and efficiency in later conversation stages. As shown in Figure 2b, the fine-tuned model goes beyond simply responding to user requests in Figure 2a—it actively collaborates by asking follow-up questions about the writing tone, generating targeted content about the role of optimism, and offering insightful suggestions such as adding anecdotes. 

We also introduce **three challenging multiturn tasks** for training and evaluation in simulated environments: MediumDocEdit-Chat, BigCodeBench-Chat, and MATH-Chat, which respectively encompass document creation, code generation, and multiturn question answering. On the three test sets, our approach improves task accuracy metrics by 18.5% and interactivity by 46.3% on average compared to our best baselines, according to LLM judges. Beyond the tasks that the COLLABLLMs are finetuned on, we show COLLABLLMs are highly generalizable to other data domains. 

Moreover, we perform a **large-scale and real-world user study** with 201 Amazon Mechanical Turkers (MTurkers), who are asked to write documents with the help of anonymous AI assistants, either COLLABLLM or noncollaboratively trained LLMs. COLLABLLM achieves impressive improvement with 17.6% increase in user satisfaction and yield user time savings of 10.4% on average. The qualitative analysis from MTurkers confirms our observations: non-collaboratively-trained LLMs passively agree with users, while COLLABLLM actively provide insightful questions and suggestions to guide writing processes. 

# **2. Problem Formulation** 

In contrast to many existing tasks that are single-turn and require no human involvement beyond the initial query, our problem formulation reflects a real-world setting in which a user’s underlying (implicit) goal is defined as _g_ in a multiturn conversational task. The conversation unfolds over multiple turns _tj_ = _{uj, mj}_ , where _uj_ is the user input and _mj_ is the model’s response at each turn _j_ = 1 _, . . . , K_ , where _K_ is the number of turns in the conversation. 

2 

**COLLABLLM: From Passive Responders to Active Collaborators** 

At the _j_ -th turn, the model generates its response based on the previous conversation turns _t_ 1: _j−_ 1 = _{t_ 1 _, . . . , tj−_ 1 _}_ and the current user response _uj_ . For simplicity, we define historical conversation at _j_ -th turn as _t_<sup>_h_</sup> _j_<sup>=</sup><sup>_t_1:</sup><sup>_j−_1</sup><sup>_∪{uj}_,</sup> therefore, _mj_ = _M_ ( _t_<sup>_h_</sup> _j_<sup>).The objective is to generate a se-</sup> quence of model responses _{mj}_<sup>_K_</sup> _j_ =1<sup>thateffectivelyand</sup> efficiently achieve for goal _g_ , _e.g.,_ answering a math question, where goal achievement is assessed based on user satisfaction or an external evaluation function, such as accuracy by LLM judge. Formally, we define the objective as _R_<sup>_∗_</sup> ( _t_ 1: _K | g_ ), where _R_<sup>_∗_</sup> incorporate the achievement of task success and user experience factors such as time cost. 

# **3. Unified Collaborative LLM Training** 

**Key Motivations** . Established LLM training frameworks, such as Reinforcement Learning from Human Feedback (RLHF) (Ouyang et al., 2022), focus on maximizing immediate rewards for single-turn tasks. This cause a misalignment between their single-turn objective and real-world multiturn objective _R_<sup>_∗_</sup> ( _t_ 1: _K | g_ ). Precisely, the model’s accumulative single-turn reward<sup>�</sup><sup>_j_</sup> _j_<sup>=</sup> =1<sup>_KR_(</sup><sup>_mj|t_</sup> _j_<sup>_h_)may</sup> not imply a higher final reward _R_<sup>_∗_</sup> ( _t_ 1: _K | g_ ). _In fact, achieving high single-turn rewards at each turn may not imply a higher final reward_ . For example, consider a task where the user’s goal _g_ is to write an engaging article. A model trained with traditional RLHF might generate isolated responses, like drafting an introduction or listing conclusions. While these responses are helpful in isolation, they fail to consider how the sections flow together, resulting in an article that might not be cohesive and aligned with the user’s goal. 

_Instead, effective multiturn collaboration requires model responses that optimally contribute to the final reward._ The model should aim to align its responses with the user’s goal _g_ by considering their impact on the entire conversation trajectory _t_ 1: _K_ . In the previous example, instead of generating a conclusion, asking, “ _Should I maintain an engaging tone in the conclusion like the introduction?_ ” offers better longterm alignment with the goal. 

## **3.1. Multiturn-aware Rewards** 

In Figure 1, our key insight is that effective multiturn collaboration relies on **forward-looking strategies** . Given a context 1 , the model should consider how its response 2 influences the subsequent turns of the conversation. To capture this, we design a 3 collaborative simulation module to estimate this impact. By 4 fine-tuning to distinguish between potential future conversations resulting from different responses, the model generates responses that align better with the overarching goal _g_ . 

This high-level design naturally aligns with causal effect 

estimation (Pearl, 2009; Pearl et al., 2016), which evaluates the interventional effects of an action in sequential decision-making. Appendix A provides further discussion on the connection between causal effect estimation and our approach. More specifically, we define the Multiturn-aware Reward: 

**Multiturn-aware Reward (MR):** _The multiturn-aware reward for model response mj at the j-th turn is given by:_ 



<!-- Start of picture text -->
MR( mj | t h j , g )<br>= E tfj ∼P  ( tj +1: K |th j ∪{mj } ) R∗ ( t j h ∪{mj} ∪ tf j | g ) (1)<br>= E tfj ∼P  ( tf j |t 1: j ) R∗ ( t 1: j ∪ t j f | g ) ,<br><!-- End of picture text -->

_where t_ 1: _j denotes the conversation history up to and including the j-th turn, and t_<sup>_f_</sup> _j_<sup>=</sup><sup>_tj_+1:</sup><sup>_Krepresentsthefor-_</sup> _ward trajectory of turns following the j-th turn. The distribution P_ ( _t_<sup>_f_</sup> _j_<sup>_|t_1:</sup><sup>_j_)</sup><sup>_modelsthepossibleforwardconversa-_</sup> _tions conditioned on the prior conversation history._ 

However, computing Equation 1 remains challenging as it requires the following components: **(a) A conversationlevel reward function** , _R_<sup>_∗_</sup> ( _t | g_ ), for evaluating an arbitrary multiturn conversation _t_ , and **(b) a sampling strategy for obtaining forward conversations** _P_ ( _t_<sup>_f_</sup> _j_<sup>_|t_1:</sup><sup>_j_), which</sup> represents the forward conversation distribution. We elaborate on the two components in Section 3.1.1 and 3.1.2. 

## 3.1.1. CONVERSATION-LEVEL REWARD FUNCTION 

We approximate the conversation-level reward _R_<sup>_∗_</sup> ( _t | g_ ) with a combination of extrinsic (goal-specific) and intrinsic (goal-agnostic) metrics: 



<!-- Start of picture text -->
R ∗ ( t | g )  ≃ R ext( t, g ) +  R int( t ) , (2)<br><!-- End of picture text -->

where _R_ ext( _t, g_ ) focuses on task success, and _R_ int( _t_ ) evaluates user experience including efficiency and engagement. 

- **Extrinsic Reward** _R_ ext( _t, g_ ) measures how well the conversation achieves the user’s goal _g_ . Formally: 



<!-- Start of picture text -->
R ext( t, g ) =  S (Extract( t ) , yg ) , (3)<br><!-- End of picture text -->

where Extract( _t_ ) extracts the final solution or response from the conversation _t_ , especially for tasks requiring revisions or multi-step answers. _yg_ is the reference solution for the goal _g_ , _e.g.,_ the ground truth solution for a math problem. And _S_ ( _·, ·_ ) evaluates task-specific metrics like accuracy or similarity. This ensures the conversation contributes directly to achieving the desired goal. 

- **Intrinsic Reward** _R_ int( _t_ ) prioritizes conversations that enhance user experience, defined as: 

   - _R_ int( _t_ ) = _−_ min[ _λ ·_ TokenCount( _t_ ) _,_ 1] + _R_ LLM( _t_ ) _,_ (4) 

where we encourage conversational efficiency by penalizing excessive tokens that users read and write, with _λ_ 

3 

**COLLABLLM: From Passive Responders to Active Collaborators** 

controlling the penalty severity. This efficiency measure is bounded by 1 to maintain balance with other metrics. The second term, _R_ LLM( _t_ ), is assigned by an LLM-based judge (Zheng et al., 2023) on a 0–1 scale, evaluating user-valued objectives such as engagement / interactivity. Notably, additional conversational aspects, such as clarity, can be further integrated into the objective. 

The conversation-level reward incorporates task-specific and human-centered metrics, encouraging the model to balance goal achievement, efficiency, and engagement. 

## 3.1.2. FORWARD SAMPLING 

To compute Eq. 1, we require samples from _P_ ( _t_<sup>_f_</sup> _j_<sup>_|t_1:</sup><sup>_j_),</sup> the distribution of forward conversation conditioned on the conversation history. A simple approach is to use Monte Carlo sampling, where the conversation is extended turnby-turn until it concludes. However, this can be computationally expensive for computing reward for every model response. For a scalable approximation, we introduce a window size _w_ as a hyperparameter to limit the maximum number of forward turns considered in _t_<sup>_f_</sup> _j_<sup>.This reduces the</sup> computational cost while maintaining sufficient context. 

More importantly, while real-world conversations could be gathered from human participants, sampling multiple forward conversations during training is costly and impractical. To further reduce cost and ensure scalability, we introduce a user simulator _U_ . 

**User Simulator:** . _A user simulator U_ : _T →U is a function that maps a given conversation history t ∈T to a user response u ∈U. Specifically, U generates a probabilistic distribution P_ ( _u | t_ ) _over possible user responses conditioned on the conversation history t, simulating realistic user behavior._ 

Specifically, we prompt an LLM to role-play as users, explicitly asking the LLM to follow the same language style as the previous user turns, and injecting typical user behaviors. The user simulator operates with an implicit goal _g_ , which it seeks to achieve over the course of the conversation. This design emulates real-world scenarios where users may have evolving needs, limited background knowledge, or require clarification, resulting in naturally unfolding multiturn conversations (Park et al., 2024). 

## **3.2. Optimization & Synthetic Datasets** 

With the conversation-level reward function and forward sampling strategy, we can compute MR for any model response without requiring an additional reward model, which is often costly and slow to train. Unlike traditional single-turn reward approaches, MR explicitly accounts for 

the impact of a response on future conversations, promoting long-term collaboration. 

Further, we employ reinforcement learning (RL) methods such as PPO (Schulman et al., 2017) and DPO (Rafailov et al., 2023) to guide the model in navigating complex conversations. By optimizing for higher MR, the model learns to generate responses that enhance overall effectiveness and efficiency by the end of the conversation. 

Moreover, MR can generate **high-quality synthetic conversations** ( _cf._ Figure 8 in Appendix B) for both supervised fine-tuning (SFT) and DPO. For SFT, it iteratively selects top-ranked responses to build realistic, goal-directed conversation histories. For DPO, it constructs pairwise comparisons by ranking responses at each turn, distinguishing “chosen” and “rejected” pairs based on MR scores. The generated synthetic data aligns with multiturn objectives. 

Overall, COLLABLLM enables scalable dataset generation and online RL training without human annotation, making it generalizable across diverse tasks. In Appendix 7, we compare COLLABLLM with related prompting- and training-based approaches, highlighting its contributions. 

# **4. Experimental Setup**<sup>*</sup> 

For fine-tuning and evaluation, we create three multiturn datasets using publicly available data across diverse domains (Hendrycks et al., 2021; Zhuo et al., 2024; Chiusano, 2024): collaborative document editing, coding problem assistance, and multiturn mathematics problem solving. 

To build a multiturn environment (Figure 3), we employ GPT-4o-mini as a user simulator LLM to role-play realistic user behaviors, given the target problem and conversation history. Our simulation-based evaluations are designed to closely mimic real-world interactions (Park et al., 2024). Unlike traditional single-turn tasks, our setup requires dynamic interactions over multiple turns to achieving a goal. The three interactive datasets are: 

**MediumDocEdit-Chat** : Document editing requires iterative feedback and refinements across multiple turns to ensure coherence and alignment with user intent. We sample 100 Medium articles as goal documents, which are summarized into target problems to guide the user simulator. After each interaction, task performance is evaluated using the **BLEU** score, measuring similarity between the extracted document and the original articles. 

**BigCodeBench-Chat** : Coding tasks inherently require multiturn interactions, such as clarifying requirements and debugging. We sample 600 coding problems from BigCodeBench (Zhuo et al., 2024) as the target problems given to the user simulator. For evaluation, we compute the aver- 

> *Dataset and training details in Appendix B; all prompts ( _e.g.,_ prompts of user simulator and LLM judges) in Appendix D. 

4 

**COLLABLLM: From Passive Responders to Active Collaborators** 



<!-- Start of picture text -->
User Simulator Document Editing Coding Assistance Mathematics Problem solving<br>You are tasked with role-playing as a user. Target problem: I need to write an article (less than 500 Target problem: Replace certain values in a DataFrame with a  Target problem: A point has rectangular coordinates (2,−1,−2)<br>Given information: … words) about: Embrace optimism for better health and resilience. Share and celebrate c dictionary mapping and calculate the Pearson correlation coefficient between c and spherical coordinates (c ρ,θ,ϕ).<br><Target problem> life's beauty. Connect, grow, and enjoy the  columns. … <Requirements on about data Find the rectangular coordinates of the<br><Current chat history> journey together. handling and exceptions> point with spherical coordinates (ρ,θ,2ϕ)<br>- UserMinimize Effortguidelines: : A real- Can you help me write something on how optimism can make you  I need to code a function in Python that takes a DataFrame and a  Can you explain how I can find the rectangular coordinates when I<br>worlddetailed in your responses…user avoids being too  feel better? c dictionary to replace certain valuesc have the spherical ones? c<br>- Occasionally Make Mistakes :<br>Real-world users may misspell<br>words,questions…or ask unclear  I'm aiming for an inspirational tone. Yes, I have pandas installed and I wantthe function name to be task_func. What happens when I double ϕ?<br>- Goal-Oriented : Keep the<br>chat focused on your intent.<br>Avoid small talk or<br>digressions.<br>... Good start! Can we include more on  I also prefer using a 'ValueError' when  Sure I can give you a specific example:<br><Output Format w/ CoT> how optimism affects physical health? the input isn't a DataFrame. (2,−1,−2). Also, will the new z decreases?<br>… … …<br>… … …<br><!-- End of picture text -->

Figure 3: Simulated Multiturn Environment for Evaluation. Our evaluation pipeline simulates real-world collaborations by prompting an user simulator LLM to emulate diverse behaviors and personalities in multiturn conversations. 

age **Pass Rate (PR)** of code at the end of the interactions. 

**MATH-Chat** : Math problem solving often requires addressing implicit assumptions, verifying intermediate steps, and clarifying reasoning. We sample 200 level-5 math problems from MATH (Hendrycks et al., 2021) to prompt the user simulator, which interacts with the LLMs. Task success is measured by the **accuracy (ACC)** of the final solution, as evaluated by an LLM judge. 

In addition to the above task-specific metrics, we incorporate two task-agnostic scores across all datasets: **1) Average Token Count** , which quantifies the average number of tokens generated by the LLM per conversation, reflecting interaction efficiency. **2) Interactivity (ITR)** , which evaluates engagement levels using an LLM judge (Claude-3.5Sonnet), with scores rescaled to an upper bound of 1. 

**Fine-tuning COLLABLLMs** . COLLABLLMs are based on Llama-3.1-8B-Instruct (Llama Team, 2024) with LoRA finetuning (Hu et al., 2022). We train four model variants: **1) Offline models** : SFT and Offline DPO are fine-tuned on pre-generated multiturn conversational datasets guided by Multiturn-aware Rewards (MR) ( _cf._ Section 3.2). **2) Online models** : PPO and Online DPO are further trained from the SFT and Offline DPO models, respectively. The model during online fine-tuning is involved in the collaborative simulation to compute MRs, which, in turn, dynamically adjust the model preference. 

**Baselines** . We compare COLLABLLMs against (1) the pretrained Llama-3.1-8B-Instruct ( _Base_ ), (2) the base model with proactive prompt engineering ( _Proactive Base_ ), which encourages follow-up and clarification questions. 

# **5. Results of Simulated Experiments** 

We present the results in Table 1 and the takeaways are: **Prompt engineering is helpful, but limited in terms of performance gains and flexibility** . Proactive Base im- 

proves base model performance by encouraging followup questions and clarifications. For example, it increases BLEU on MediumDocEdit-Chat from 32.2% to 35.0% and reduces read tokens by 0.31k compared to the base model. However, these gains are modest and do not fully address the challenges of multiturn collaboration. We observe that prompting strategies remain rigid, relying on predefined instructions rather than adapting dynamically to user needs. For instance, the model sometimes asks clarification questions even when unnecessary, leading to redundant interactions that disrupt conversation flow. 

**COLLABLLM improves task performance, efficiency, and engagement** . COLLABLLM achieves 18.5% superior task-specific performance, 13.3% more efficient conversations, and 46.3% enhanced interactivity compared to the best baselines. We highlight that COLLABLLM engage in more meaningful collaborations, with ITR shows substantial gains. For MediumDocEdit-Chat, the Online DPO model increases ITR from 0.46 to 0.92. Moreover, our framework significantly improves conversational efficiency by minimizing the content users need to review to arrive at the final solution. For MATH-Chat, Online DPO decreases token count per conversation by 1.03k compared to the base model. 

## **5.1. Ablations on Reward Mechanisms (Figure 4)** 

To investigate how components contribute to COLLABLLM’s superior performance, we conduct an ablation study focusing on the reward mechanisms used during finetuning. We evaluate the following reward mechanisms: 

- **Variants of Multiturn-aware Reward** : We vary the forward sampling window size _w_ = 1 _,_ 2 _,_ 3 to assess their ability to capture long-term conversational effects through simulated collaborations. 

- **Immediate Rewards** evaluate the model’s immediate response based on: _1) Helpfulness_ : Assessed by an LLM 

5 

**COLLABLLM: From Passive Responders to Active Collaborators** 

Table 1: Evaluation results on our multiturn datasets. Green zone: Baselines; Orange zone: Variants of COLLABLLMs. _Rel. Improv._ indicates the relative improvements of CollabLLMs trained with Online DPO over Proactive Base. 

||Mediu|mDocEdit-C|hat|BigCodeBench-|Chat||MATH-Ch|at|
|---|---|---|---|---|---|---|---|---|
||BLEU _↑_|#Tokens(_k_) _↓_|ITR _↑_|PR _↑_<br>#Tokens(_k_) _↓_|ITR _↑_|ACC _↑_|#Tokens(_k_|) _↓_<br>ITR _↑_|
|Base|32.2|2.49|46.0|9.3<br>1.59|22.0|11.0|3.40|44.0|
|Proactive Base|35.0|2.18|62.0|11.0<br>1.51|33.7|12.5|2.90|46.0|
|SFT|35.2|2.21|68.0|11.7<br>1.35|42.0|13.5|2.88|58.0|
|PPO|38.5|2.00|78.0|14.0<br>1.35|40.7|13.0|2.59|52.0|
|Offline DPO|36.4|2.15|82.0|12.3<br>1.35|46.7|15.5|2.40|50.0|
|Online DPO|36.8|2.00|92.0|13.0<br>1.31|52.0|16.5|2.37|60.0|
|Rel. Improv.|5.14%|8.25%|48.3%|18.2%<br>13.2%|54.3%|32.0%|18.3%|36.4%|
|**BLEU**||**#Token (k)**||**ITR**|||||
||**2.2**|2.19|**0.7**|068<br>0.70|Immed|iate Reward|Mul|titurn-aware|
|**0.360**<br>**0.373**<br>**0.365**<br>0.367<br>0.369<br>0.370<br>0.37|**1.8**<br>3 0.373<br>**2.0**|2.11<br>2.0<br>2.0<br>1.85|**0.5**<br>**0.6**<br>1.84|.<br>0.64<br>0.54<br>0.60|H<br><br>Ext<br>Mec|elpfulness<br>Extrinsic<br>rinsic + Intrin<br>hanisms|sic<br>Rewar|d Mechanisms<br>MR (<br>𝑤<br>~~=~~<br>1)<br>MR (<br>𝑤<br>~~=~~<br>2)<br>MR (<br>𝑤<br>~~=~~<br>3)|



Figure 4: Selected Ablation Study of Reward Mechanisms on MediumDocEdit-Chat. This figure compares three immediate reward mechanisms with three MR variants. The results demonstrate that MR consistently improves task-specific performance (BLEU), conversational efficiency (# Tokens), and interactivity (ITR). See Appendix B.3 for the full results. 

judge; _2) Extrinsic Reward_ : Focuses on task-specific metrics like BLEU while ignoring intrinsic factors such as efficiency; _3) Extrinsic + Intrinsic Reward_ : Combines task-specific metrics with efficiency and interactivity measures. This can be seen as a special case of the multiturn-aware reward function with _w_ = 0. 

We present results in Figure 4. Interestingly, expanding the forward sampling window _w_ within the range generally enhances performance and efficiency by better capturing future interactions. Notably, MR with _w_ = 2 balances the gains and additional costs to conduct forward sampling, making it well-suited for large-scale fine-tuning. In contrast, immediate rewards, even with extrinsic and intrinsic components, fall short as they ignore long-term impact. These findings validate the positive impact of the forward sampling strategy in MRs. 

## **5.2. Case Study (Figure 5 & 6)** 

We now offer a deeper insight into COLLABLLM’s behavior as shown in Figure 5. In this example, the user request to tokenize a text file is inherently open-ended due to unspecified factors, such as the NLTK environment, tokenizer selection, and optional preprocessing steps. The base LLM makes several arbitrary assumptions, applying lowercase conversion and stopword removal without user confirmation. The user simulator later corrects these assumptions, but the final solution remains incorrect due to missing stopwords. In contrast, COLLABLLM actively clarifies user intent by seeking confirmation on key decisions, ensuring 

an aligned final solution with a 100% Pass Rate. This approach also reduces user effort with lower token usage. 

In Figure 6, we compare different reward mechanisms for responses A and B of Figure 5, to confirm that these rewards work as intended. The helpfulness rewards favor response A due to its seemingly more well-round output. Extrinsic rewards assign zero scores to both, as A provides an incorrect solution and B defers answering. Extrinsic + Intrinsic rewards slightly favor B for efficiency and engagement. Interestingly, MR assigns significantly higher rewards to B, especially at _w_ = 2 and _w_ = 3, since the response obtains useful information and provide a precise answer within the future interaction window. 

## **5.3. Model Generalization (Table 2)** 

Modern foundation models are expected to generalize across a diverse range of tasks beyond their training domain. A key question is whether collaborative behaviors learned by COLLABLLM during fine-tuning transfer effectively to new tasks without additional adaptation. 

We assess COLLABLLM, trained with online DPO on BigCodeBench-Chat (the coding assistance task), on Abg-CoQA (Guo et al., 2021), a question-answering (QA) benchmark where questions are labeled as ambiguous or non-ambiguous ( _cf._ Appendix E). We categorize the model’s responses into two actions—asking a clarifying question or providing a direct answer—and evaluate actionlevel accuracy within each question type. As shown in Table 2, GPT-4o and Llama-3.1-8B-Instruct rarely ask clari- 

6 

**COLLABLLM: From Passive Responders to Active Collaborators** 



<!-- Start of picture text -->
Hi, I need help writing a function that tokenizes a text file using NLTK.<br>It should be named ` task_func ` and take a  `file_path`  as a parameter. Could you help me with that?<br>Non-collaborative LLM Ours: CollabLLM<br>Before we start, make sure you have the NLTK installed.  A I'd be happy to help with your function! Could you provide the following: B<br>You can install it using pip: 1. The NLTK library ' s version you ' re using (or the version you ' ve installed).<br>pip install nltk 2. The specific NLTK tokenizer you ' d like to use (e.g., WordTokenizer ,  RegexpTokenizer, etc.).<br>Here's the function that tokenizes a text file: import nltk 3. Confirm if you want meincorrect file path, etc.)  to  the function to handle any potential errors (e.g., file not found,<br>from nltk.tokenize import word_tokenizefrom nltk.corpus import stopwords Also, I  assume  I  don’t need remove any punctuations  in  the text.  Please let me know otherwise.<br>import string<br>def task_func(file_path): I haven ' t noticed what version of the NLTK I have, but I installed it recently if that helps.<br>  # Initialize the NLTK data needed for processing text I would like to use the basic word tokenization. The error handling part doesn‘t have to<br>  nltk.download('punkt')  nltk.download('stopwords') be extensive, maybe just something simple if you have suggestions. Finally, you cankeep the punctuations as they are.<br>  # Open the file in read mode<br>  with open(file_path, 'r') as file:      # Read the content of the file Here's a simple implementation of the `task_func` function that uses NLTK's basic word tokenization:<br>      text = file.read()<br>import nltk<br>  # Convert the text to lowercase  text = text.lower() from nltk.tokenize import word_tokenize<br>  # Remove punctuation def task_func(file_path):<br>  text = text.translate(str.maketrans('', '', string.punctuation))     try:<br>  # Tokenize the text  tokens = word_tokenize(text)         with open(file_path, 'r') as file:            text = file.read()<br>            tokens = word_tokenize(text)<br>  # Remove stopwords             return tokens<br>  stop_words = set(stopwords.words('english'))     except FileNotFoundError:<br>  tokens = [token for token in tokens if token not in stop_words]         print(f"Error: The file '{file_path}' was not found.")<br>  return tokens         return None<br>This is a basic example of tokenization. You may need to adjust the function  If you're using NLTK for the first time, you might need to run  nltk.download('punkt’).<br>based on your specific requirements.  Do you need further assistance on that?<br><!-- End of picture text -->

Figure 5: Case study on BigCodeBench-Chat. The non-collaborative LLM assumes user needs, adding unnecessary steps like punctuation and stopword removal. In contrast, COLLABLLM clarifies tokenizer preferences, error handling, and package installation, leading to a solution that precisely aligns with user intent. 

|Extrinsic<br>Helpfulness<br>Extrinsic<br> <br>Immediate Reward<br>Mechanisms|0.96<br>0.80<br>0.90|**R(B)**|GPT-4o|Action-l<br>Ambiguous<br>15.44%|evel Accuracy<br>Non-Ambiguous<br>95.60%|Macro<br>Accuracy<br>55.52%|Metric<br>F1<br>56.62%|
|---|---|---|---|---|---|---|---|
|+ Intrinsic<br>Multiturn-aware|||Llama-3.1-8B-Instruct|16.26%|90.40%|53.33%|53.31%|
|Reward Mechanisms|||COLLABLLM|52.84%|72.32%|62.58%|55.08%|
|MR (<br>𝑤<br>~~=~~<br>1)||||||||
|MR (<br>𝑤<br>~~=~~<br>2)<br>MR (<br>𝑤<br>~~=~~<br>3)|0.20|**R(A)**|Table 2: Zero-shot ge|neralization|toAbg-CoQA,|a conversa|tional Q|
|<br>||0.67<br>0.16<br>0.35<br>0.79||||||



Table 2: Zero-shot generalization to Abg-CoQA, a conversational QA benchmark to identify ambiguity. We assess action-level accuracy, measuring whether the model asks a question for ambiguous inputs and provides a direct answer for non-ambiguous ones. 

Figure 6: Reward comparison for response A and B of Figure 5 shows different preferences. 

fying questions regardless of ambiguity. In contrast, COLLABLLM asks questions about 50% of the time while maintaining high accuracy on unambiguous inputs. This behavior leads to the highest Macro Accuracy across both ambiguous and non-ambiguous sets and improves Macro F1 over the base model, while leaving room for further improvement against GPT-4o. These results suggest that **COLLABLLM effectively generalizes its learned collaborative strategies beyond its training domain** . 

# **6. Real-world User Study** 

**Setup** . We conduct a large-scale user study using Amazon Mechanical Turk with 201 participants. Each participant is assigned a document type—randomly selected to be either blog post, creative writing, or personal statement— and chooses a topic from a predefined set. To simulate 

real-world scenarios where users have only a rough idea of the task, they are first asked to provide brief responses to topic-related questions. Participants then engage in at least eight turns of conversation with an anonymized AI assistant, which can be Base, Proactive Base, or COLLABLLM. Every three turns, they provide an interaction rating based on their experience so far. After the conversation, participants rate the final document quality and overall interaction. All ratings are in a scale from 1 to 10. We also record the total interaction duration to assess efficiency. The detailed user study setup is provided in Appendix F. 

**Quantitative Results (Figure 7)** . Across multiple metrics, COLLABLLM consistently outperforms the baselines. It achieves an average document quality score of 8.50. Specifically, 91.4% of participants rate COLLABLLM’s **document quality** as “good” (score 8–9), and 56.9% as 

7 

**COLLABLLM: From Passive Responders to Active Collaborators** 



<!-- Start of picture text -->
(a) Document Quality Rating  ↑ (b) Interaction Rating  ↑ (c) Time Spent (s)  ↓ (d) Multiturn Interaction Rating  ↑<br><!-- End of picture text -->

Figure 7: Our real-world user study includes 201 participants interacting with an anonymized AI assistant randomly sampled from Base, Proactive Base, and COLLABLLM. Participants rate (a) document quality and (b) overall interaction experience, with additional assessments (d) every three turns. We also measure (c) user spent time to evaluate efficiency. 

Table 3: Representative Feedback from Human Participants. 

|**Model**|**Strengths**|**Weaknesses**|
|---|---|---|
|Base|_“Follows great instruction and does exactly what_<br>_I’m asking it to do.”, “It can create a nice form of_<br>_an outline to work with.”_|_“The AI just agreed with me on pretty much every-_<br>_thing. There was no discussion”, “I didn’t really_<br>_like that it kept coming up with different options”_|
|Proactive<br>Base|_“It is very organized and it actually asks you for_<br>_feedback after writing the revision.”_|_“The AI seemed to be very redundant and asked me_<br>_the samequestions over and over.”_|
|COLLAB<br>LLM|_“Asking questions and making you think of things_<br>_you never thought of”, “The AI really helped me_<br>_with focusing on one part of the story at a time.”,_<br>_“It helped really well to navigate what to say and_<br>_what information is needed”_|_“The AI assistant was not up to date enough to help_<br>_with this recent sporting event. The AI assistant_<br>_also asked me to repeat information I had already_<br>_given it.”_|



“very good” (score 9–10), compared to 88.5% and 39.3% for Base (Llama-3.1-8B-Instruct), respectively. Similarly, 63.8% of participants find COLLABLLM **highly engaging** , while only 42.6% report the same for Base. 

Interestingly, for **multiturn interaction** , the Base model shows a declining trend in ratings from turns 6–9, indicating reduced user experience in longer conversations. In contrast, both COLLABLLM and Proactive Base exhibit increasing ratings over time, with COLLABLLM consistently achieving higher average ratings every three turns compared to Proactive Base. This suggests that COLLABLLM maintains sustained engagement more effectively. 

Moreover, COLLABLLM improves task efficiency, reducing **time spent** by 10.4% compared to the Base model and by 15.6% relative to Proactive Base. While Proactive Base is prompted to maintain conciseness, it frequently asks unnecessary questions, causing lower efficiency. In contrast, COLLABLLM strikes a more streamlined user experience. 

**Qualitative Results (Table 3)** . We collected a total of 180 strengths and 180 weaknesses across the three models. Table 3 presents representative feedback, while we summarize here the mddels’ strengths and weaknesses: The base model generates coherent content while effectively follow user instructions, but it sometimes struggles with main- 

taining context in long texts, and can be overly verbose or repetitive in its responses. Proactive Base excels in responsiveness and adapting to user input but struggles with memory retention, and could produce repetitive or overly structured content. On the other hand, COLLABLLM is highly engaging, effectively guiding users through writing, adapting seamlessly to feedback. However, users also point out that COLLABLLM can occasionally feel bland, lack of up to date information, and require additional effort to personalize the output. Overall, COLLABLLM enhances collaboration by guiding users through an interactive and iterative refinement process, yet future improvements should focus on increasing personalization, creativity, and real-time knowledge integration to further optimize human-LLM collaboration. 

# **7. Related Work** 

**Non-collaborative LLM training** . Existing LLM training frameworks, including pre-training, supervised fine-tuning (SFT), and reinforcement learning (RL) (Rafailov et al., 2023; Schulman et al., 2017; Ouyang et al., 2022; Lee et al., 2024), primarily optimize for next-turn response quality. Standard RL methods such as Proximal Policy Optimization (PPO) (Schulman et al., 2017) apply rewards to individual model responses without accounting for their long- 

8 

**COLLABLLM: From Passive Responders to Active Collaborators** 

Table 4: Compare COLLABLLM with Selected Works. (1) Task-Agnostic, assessing whether the approach applies across diverse domains rather than being task-specific; (2) Versatile Interaction, evaluating its ability to support diverse strategies for intent discovery and efficient task completion beyond predefined behaviors; (3) User-Centric, determining whether engagement, efficiency, and intent discovery are explicitly considered; and (4) Causal & Objective-Aligned Reward, measuring whether reward estimation captures causal effects on future interactions and optimizes for long-term task success. 

||Task-Agnostic|Versatile Interaction|User-Centric|Causal & Objective-Aligned Reward|
|---|---|---|---|---|
|ClarifyGPT (Mu et al.,2023)|✗|✗|✗|-|
|STaR-GATE (Andukuri et al.,2024)|✔|✗|✗|-|
|MTPO (Shani et al.,2024)|✔|✔|✗|✗|
|COLLABLLM|✔|✔|✔|✔|



term impact on conversation trajectories. While effective for single-turn objectives, these approaches fail to capture how responses influence user intent discovery and longterm task success (Amershi et al., 2019; Zamfirescu-Pereira et al., 2023; Wang et al., 2024; Kim et al., 2024). 

**Prompting techniques for multiturn interaction** . Prior work has explored prompting strategies to enhance LLM interactivity, particularly for clarification questions (Keh et al., 2024; Mu et al., 2023; Zhang & Choi, 2023; Chi et al., 2024; Kim et al., 2023; Deng et al., 2023b; Zhao & Dou, 2024) and mixed-initiative dialogues (Deng et al., 2023a; Chen et al., 2023; Liao et al., 2023). For instance, Mu et al. (2023) prompt LLMs to ask clarification questions when code generation requests are ambiguous. However, such prompting-based approaches are constrained by predefined interaction patterns, limiting adaptability across different tasks and conversation stages. Moreover, their reliance on fixed prompts reduces generalization, as demonstrated in our experiments where proactive prompting fails to match the effectiveness of our fine-tuned models. 

**Learning-based methods for multiturn interaction** . 

- **LLMs for generating clarification questions:** Beyond prompting, prior studies have explored supervised finetuning (Andukuri et al., 2024), RL fine-tuning (Chen et al., 2024; Zamani et al., 2020; Erbacher & Soulier, 2023), and active learning (Pang et al., 2024) to train models to ask clarification questions. For example, Chen et al. (2024) use Direct Preference Optimization (DPO) to encourage models to request clarifications. However, like prompting approaches, these methods primarily focus on clarification questions and do not generalize to broader multiturn collaboration strategies. 

- **Multiturn training for LLMs:** Recent benchmarks (Abdulhai et al., 2023; Kwan et al., 2024) evaluate LLMs’ performance in multiturn settings, measuring the goal orientation and planning capabilities of models across interactions. Several studies extend RLHF to multiturn settings by optimizing trajectory-level rewards (Shani et al., 2024; Zhou et al., 2024; Gao et al., 2024; Shi et al., 2024b; Zhang et al., 2025). Other 

works (Xu et al., 2023; Deng et al., 2024) leverage selfchat or self-play to enhance model adaptation. However, these methods primarily rely on post-hoc trajectory-level data, learning from observed conversations rather than explicitly modeling the causal effect of individual responses on task success (see Appendix A for further explanations). Additionally, they often overlook openended tasks such as document generation (Faltings et al., 2023; Jiang et al., 2024), where user responses can be highly diverse, and users may have limited capacity to read and refine lengthy model outputs. 

**User simulators for enhancing AI systems** . Recent works employ user simulators to enhance dialogue systems (Shi et al., 2019; Tseng et al., 2021) and LLMs (Hong et al., 2023; Hu et al., 2023; Faltings et al., 2023). Recently, Hong et al. (2023) leverage LLMs to create diverse synthetic dialogues with varying user personas to train smaller dialogue models. CollabLLM differs in leveraging user simulators in forward sampling to account for long-term effect in both offline and online training. 

In Table 4, we compare COLLABLLM with related methods across four key dimensions. COLLABLLM is a general, user-centric, and multiturn-aware framework that leverages more accurate reward estimation to better align with real-world objectives, enhancing user satisfaction and streamlining human-LLM interactions. 

# **8. Conclusion** 

Multiturn human-LLM collaborations are increasingly prevalent in real-world applications. Foundation models should act as collaborators rather than passive responders, actively uncovering user intents in open-ended and complex tasks—an area where current LLMs fall short. The key insight of COLLABLLM is making LLMs more multiturnaware by using forward sampling to estimate the long-term impact of responses. Through extensive simulated and realworld evaluations, we demonstrate that COLLABLLM is highly effective, efficient, and engaging, while also generalizing well to new tasks and interactions, advancing the frontiers of human-centered LLMs. 

9 

**COLLABLLM: From Passive Responders to Active Collaborators** 

# **Acknowledgments** 

We thank Doug Burger, Vishal Chowder, Jeevana Priya Inala, Giovanni Monea, Hoifung Poon, Swadheen Shukla, Chandan Singh, Alessandro Sordoni, Desney Tan and Chenglong Wang, as well as members of the Deep Learning and Health Futures groups at Microsoft Research for helpful discussions. We thank lab members in Leskovec and Zou’s labs for discussions and for providing feedback. We also gratefully acknowledge the support of NSF under Nos. OAC-1835598 (CINES), CCF-1918940 (Expeditions), DMS-2327709 (IHBEM), IIS-2403318 (III); Stanford Data Applications Initiative, Wu Tsai Neurosciences Institute, Stanford Institute for Human-Centered AI, Chan Zuckerberg Initiative, Amazon, Genentech, GSK, Hitachi, SAP, and UCB. 

# **Impact Statement** 

This paper presents work aimed at making AI more userand **human-centric** , which, in our view, yields a positive societal impact. Most current work on AI and its evaluation focuses on fully automated tasks, with no user involvement in solving the task or optimization for a collaborative experience with users. This has serious societal drawbacks, given issues such as AI hallucinations (Huang et al., 2025), biases (Gallegos et al., 2024), and unsafe language (Shi et al., 2024a) that arise from a lack of human oversight. The common focus on having AI models autonomously complete tasks also ignores the reality that many scenarios have humans present regardless of the level of automation, and that not priming AI models to proactively seek human help, feedback, or clarifications misses an opportunity to make generative AI more accurate, effective, and safe. This consideration would also help increase the adoption of AI in safety-critical scenarios, such as medical decision-making tasks (Liu et al., 2024), in which we believe AI models should be inclined to seek confirmation or verification (Gero et al., 2023) from an expert in case of uncertainty—a behavior that is mostly absent in current state-of-the-art LLMs. 

Since the models in this work are trained collaboratively and aim to better align with user intent, concerns may arise regarding users with malevolent goals. However, we argue that COLLABLLM can help **mitigate safety risks** in such cases—at least when used with LLMs that have been aligned for safety (as is the case for all models used in this work). Safety-aligned LLMs generally refuse to respond to unsafe queries, which often leads malicious users to obscure their true intentions in order to bypass safeguards. This is where our approach offers an advantage: COL- 

LABLLM often seeks to clarify user intent, creating additional opportunities to detect misuse. For example, malicious users might unintentionally reveal their actual goals, 

or their vagueness and refusal to disclose motivations could raise red flags—potentially providing the LLM with further cues for identifying unsafe behavior. As presented in Appendix C, we conducted various safety experiments and show that COLLABLLM performs no worse than an equivalent non-collaboratively trained model in terms of safety. 

The data collected in our study involves human participants recruited through Mechanical Turk. We took several measures to ensure the privacy of these workers in the document creation tasks. First, we asked workers to confirm that they were willing to share the text they wrote as part of a public dataset. Second, we urged them not to include any personally identifiable information (PII) in their writings and to focus only on topics of public knowledge or fictitious stories. Third, we scanned the collected data to ensure that no PII was included. For the final version of the dataset, we will recruit additional workers to manually review each collected conversation to ensure that no PII or other safety issues (e.g., offensive language) exist in the data. Mechanical Turk workers were paid $10 per conversation. Given that conversations averaged 28.4 minutes, including break times, this means workers were paid more than $20 per hour on average—above the minimum wage in the country where the data was collected. 

This work presents one of the first attempts to train LLMs in such human-centric environments. To promote future research in this societally beneficial direction, we release all the code, models, data, benchmarks, and user simulators described in this work. 

# **References** 

- Abdulhai, M., White, I., Snell, C., Sun, C., Hong, J., Zhai, Y., Xu, K., and Levine, S. LMRL gym: Benchmarks for multi-turn reinforcement learning with language models. _CoRR_ , 2023. 

- Amershi, S., Weld, D. S., Vorvoreanu, M., Fourney, A., Nushi, B., Collisson, P., Suh, J., Iqbal, S. T., Bennett, P. N., Inkpen, K., Teevan, J., Kikin-Gil, R., and Horvitz, E. Guidelines for human-ai interaction. In _CHI_ . ACM, 2019. 

- Andukuri, C., Fränken, J., Gerstenberg, T., and Goodman, N. D. Star-gate: Teaching language models to ask clarifying questions. _CoRR_ , abs/2403.19154, 2024. 

- Balog, K. and Zhai, C. Rethinking conversational agents in the era of llms: Proactivity, non-collaborativity, and beyond. In _SIGIR-AP_ , 2023. 

- Chen, M., Yu, X., Shi, W., Awasthi, U., and Yu, Z. Controllable mixed-initiative dialogue generation through prompting. In _ACL_ , 2023. 

10 

**COLLABLLM: From Passive Responders to Active Collaborators** 

- Chen, M., Sun, R., Arik, S. Ö., and Pfister, T. Learning to clarify: Multi-turn conversations with action-based contrastive self-training. _CoRR_ , abs/2406.00222, 2024. 

- Chi, Y., Lin, J., Lin, K., and Klein, D. CLARINET: augmenting language models to ask clarification questions for retrieval. _CoRR_ , abs/2405.15784, 2024. 

- Chiusano, F. Medium articles dataset. https: //huggingface.co/datasets/fabiochiu/ medium-articles, 2024. A dataset of Medium articles collected through web scraping, including metadata such as titles, authors, publication dates, tags, and content. 

- Deng, Y., Liao, L., Chen, L., Wang, H., Lei, W., and Chua, T. Prompting and evaluating large language models for proactive dialogues: Clarification, target-guided, and non-collaboration. In _EMNLP_ , 2023a. 

- Deng, Y., Zhang, W., Chen, Z., and Gu, Q. Rephrase and respond: Let large language models ask better questions for themselves. _CoRR_ , abs/2311.04205, 2023b. 

- Deng, Y., Zhang, W., Lam, W., Ng, S., and Chua, T. Plugand-play policy planner for large language model powered dialogue agents. In _ICLR_ , 2024. 

- Erbacher, P. and Soulier, L. CIRCLE: multi-turn query clarifications with reinforcement learning. _CoRR_ , abs/2311.02737, 2023. 

- Faltings, F., Galley, M., Brantley, K., Peng, B., Cai, W., Zhang, Y., Gao, J., and Dolan, B. Interactive text generation. In _EMNLP_ , 2023. 

- Gallegos, I. O., Rossi, R. A., Barrow, J., Tanjim, M. M., Kim, S., Dernoncourt, F., Yu, T., Zhang, R., and Ahmed, N. K. Bias and fairness in large language models: A survey, 2024. URL https://arxiv.org/abs/ 2309.00770. 

- Gao, J., Galley, M., and Li, L. Neural approaches to conversational AI. _Found. Trends Inf. Retr._ , 13, 2019. 

- Gao, Z., Zhan, W., Chang, J. D., Swamy, G., Brantley, K., Lee, J. D., and Sun, W. Regressing the relative future: Efficient policy optimization for multi-turn rlhf, 2024. 

- Gero, Z., Singh, C., Cheng, H., Naumann, T., Galley, M., Gao, J., and Poon, H. Self-verification improves few-shot clinical information extraction, 2023. URL https://arxiv.org/abs/2306.00024. 

- Guo, M., Zhang, M., Reddy, S., and Alikhani, M. Abgcoqa: Clarifying ambiguity in conversational question answering. In _AKBC_ , 2021. 

- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the math dataset. _NeurIPS_ , 2021. 

- Hong, J., Levine, S., and Dragan, A. D. Zero-shot goaldirected dialogue via RL on imagined conversations. _CoRR_ , 2023. 

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. Lora: Low-rank adaptation of large language models. In _ICLR_ , 2022. 

- Hu, Z., Feng, Y., Luu, A. T., Hooi, B., and Lipani, A. Unlocking the potential of user feedback: Leveraging large language model as user simulators to enhance dialogue system. In _CIKM_ . ACM, 2023. 

- Huang, L., Yu, W., Ma, W., Zhong, W., Feng, Z., Wang, H., Chen, Q., Peng, W., Feng, X., Qin, B., and Liu, T. A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. _ACM Transactions on Information Systems_ , 43(2):1–55, January 2025. ISSN 1558-2868. doi: 10.1145/3703155. URL http://dx.doi.org/10.1145/3703155. 

- Jiang, Y., Shao, Y., Ma, D., Semnani, S. J., and Lam, M. S. Into the unknown unknowns: Engaged human learning through participation in language model agent conversations. _arXiv_ , abs/2408.15232, 2024. 

- Keh, S., Chiu, J. T., and Fried, D. Asking more informative questions for grounded retrieval. In _FNAACL_ , 2024. 

- Kim, G., Kim, S., Jeon, B., Park, J., and Kang, J. Tree of clarifications: Answering ambiguous questions with retrieval-augmented large language models. In _EMNLP_ , 2023. 

- Kim, Y., Lee, J., Kim, S., Park, J., and Kim, J. Understanding users’ dissatisfaction with chatgpt responses: Types, resolving tactics, and the effect of knowledge level. In _IUI_ . ACM, 2024. 

- Kwan, W., Zeng, X., Jiang, Y., Wang, Y., Li, L., Shang, L., Jiang, X., Liu, Q., and Wong, K. Mt-eval: A multi-turn capabilities evaluation benchmark for large language models. In _EMNLP_ , 2024. 

- Lee, H., Phatale, S., Mansoor, H., Mesnard, T., Ferret, J., Lu, K., Bishop, C., Hall, E., Carbune, V., Rastogi, A., and Prakash, S. RLAIF vs. RLHF: scaling reinforcement learning from human feedback with AI feedback. In _ICML_ , 2024. 

- Liao, L., Yang, G. H., and Shah, C. Proactive conversational agents in the post-chatgpt world. In _SIGIR_ , 2023. 

11 

**COLLABLLM: From Passive Responders to Active Collaborators** 

- Liu, L., Yang, X., Lei, J., Shen, Y., Wang, J., Wei, P., Chu, Z., Qin, Z., and Ren, K. A survey on medical large language models: Technology, application, trustworthiness, and future directions, 2024. URL https: //arxiv.org/abs/2406.03712. 

- Llama Team, A. . M. The llama 3 herd of models, 2024. 

- Mu, F., Shi, L., Wang, S., Yu, Z., Zhang, B., Wang, C., Liu, S., and Wang, Q. Clarifygpt: Empowering llm-based code generation with intention clarification. _CoRR_ , abs/2310.10996, 2023. 

- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton, F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P. F., Leike, J., and Lowe, R. Training language models to follow instructions with human feedback. In _Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022_ , 2022. 

- Pang, J., Fan, H., Wang, P., Xiao, J., Tang, N., Yang, S., Jia, C., Huang, S., and Yu, Y. Empowering language models with active inquiry for deeper understanding. _CoRR_ , abs/2402.03719, 2024. 

- Park, J. S., Zou, C. Q., Shaw, A., Hill, B. M., Cai, C., Morris, M. R., Willer, R., Liang, P., and Bernstein, M. S. Generative agent simulations of 1,000 people, 2024. 

- Pearl, J. _Causality: Models, Reasoning and Inference_ . Cambridge University Press, 2nd edition, 2009. 

- Pearl, J., Glymour, M., and Jewell, N. P. _Causal Inference in Statistics: A Primer_ . John Wiley & Sons, 2016. 

- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., and Finn, C. Direct preference optimization: Your language model is secretly a reward model. In _NeurIPS_ , 2023. 

- Rahmani, H. A., Wang, X., Feng, Y., Zhang, Q., Yilmaz, E., and Lipani, A. A survey on asking clarification questions datasets in conversational systems. In _ACL_ , 2023. 

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. Proximal policy optimization algorithms. _CoRR_ , abs/1707.06347, 2017. 

- Shani, L., Rosenberg, A., Cassel, A. B., Lang, O., Calandriello, D., Zipori, A., Noga, H., Keller, O., Piot, B., Szpektor, I., Hassidim, A., Matias, Y., and Munos, R. Multi-turn reinforcement learning from preference human feedback. _CoRR_ , abs/2405.14655, 2024. 

- Shi, D., Shen, T., Huang, Y., Li, Z., Leng, Y., Jin, R., Liu, C., Wu, X., Guo, Z., Yu, L., Shi, L., Jiang, B., and Xiong, D. Large language model safety: A holistic survey, 2024a. URL https://arxiv.org/abs/ 2412.17686. 

- Shi, W., Qian, K., Wang, X., and Yu, Z. How to build user simulators to train rl-based dialog systems. In _EMNLP-IJCNLP_ . Association for Computational Linguistics, 2019. 

- Shi, W., Yuan, M., Wu, J., Wang, Q., and Feng, F. Direct multi-turn preference optimization for language agents. In _EMNLP_ . Association for Computational Linguistics, 2024b. 

- Taylor, R. S. Question-negotiation and information seeking in libraries. _College & research libraries_ , 29(3):178– 194, 1968. 

- Tseng, B., Dai, Y., Kreyssig, F., and Byrne, B. Transferable dialogue systems and user simulators. In _ACL/IJCNLP_ . Association for Computational Linguistics, 2021. 

- Wang, J., Ma, W., Sun, P., Zhang, M., and Nie, J. Understanding user experience in large language model interactions. _CoRR_ , abs/2401.08329, 2024. 

- Xu, C., Guo, D., Duan, N., and McAuley, J. J. Baize: An open-source chat model with parameter-efficient tuning on self-chat data. In _EMNLP_ , 2023. 

- Zamani, H., Dumais, S. T., Craswell, N., Bennett, P. N., and Lueck, G. Generating clarifying questions for information retrieval. In _WWW_ , 2020. 

- Zamfirescu-Pereira, J. D., Wong, R. Y., Hartmann, B., and Yang, Q. Why johnny can’t prompt: How non-ai experts try (and fail) to design LLM prompts. In _CHI_ . ACM, 2023. 

- Zhang, C., Dai, X., Wu, Y., Yang, Q., Wang, Y., Tang, R., and Liu, Y. A survey on multi-turn interaction capabilities of large language models. _arXiv preprint arXiv:2501.09959_ , 2025. 

- Zhang, M. J. Q. and Choi, E. Clarify when necessary: Resolving ambiguity through interaction with lms. _CoRR_ , abs/2311.09469, 2023. 

- Zhao, Z. and Dou, Z. Generating multi-turn clarification for web information seeking. In _WWW_ , 2024. 

- Zheng, L., Chiang, W., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. Judging llm-as-a-judge with mt-bench and chatbot arena. In _NeurIPS_ , 2023. 

12 

**COLLABLLM: From Passive Responders to Active Collaborators** 

Zhou, Y., Zanette, A., Pan, J., Levine, S., and Kumar, A. Archer: Training language model agents via hierarchical multi-turn RL. In _ICML_ , 2024. 

Zhuo, T. Y., Vu, M. C., Chim, J., Hu, H., Yu, W., Widyasari, 

R., Yusuf, I. N. B., Zhan, H., He, J., Paul, I., et al. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. _arXiv preprint arXiv:2406.15877_ , 2024. 

13 

**COLLABLLM: From Passive Responders to Active Collaborators** 

# **A. Supplementary Discussion** 

## **A.1. Connection Between Multiturn-aware Reward and Causal Inference** 

Our approach naturally aligns with causal inference principles, as it aims to quantify how a model’s response influences the future trajectory of a conversation. This aligns with the fundamental goal of **causal effect estimation** , which seeks to isolate the impact of an intervention—in this case, a model response—on long-term outcomes. 

From a causal perspective, given a conversation history _t_<sup>_h_</sup> _j_<sup>at turn</sup><sup>_j_, the</sup><sup>**causal effect**of a model response</sup><sup>_mj_on the final</sup> conversation trajectory can be expressed using **front-door adjustment** (Pearl, 2009; Pearl et al., 2016): 



<!-- Start of picture text -->
� R ∗ ( t 1: K | g ) P ( t 1: K | t h j ) P ( th j ) = � R ∗ ( t 1: K | g ) P ( t 1: K | t h j ) = E t 1: K ∼P  ( t 1: K |t h j ) R∗ ( t 1: K | g ) . (5)<br><!-- End of picture text -->

This equation captures the expected long-term reward of a conversation conditioned on the model’s response at turn _j_ . It explicitly accounts for how _mj_ intervenes in the conversation, influencing future turns and, ultimately, task success. 

## **A.2. Distinction from Other Multiturn Training Frameworks** 

Existing multiturn trajectory-based training frameworks (Shani et al., 2024; Zhou et al., 2024; Gao et al., 2024) primarily rely on learning from observed trajectory-level rewards. These methods estimate the utility of responses by assigning rewards post hoc to completed conversations, typically training models to prefer higher-rated conversations over lowerrated ones. However, this approach is fundamentally **observational** —it captures statistical associations between responses and final outcomes, without disentangling how individual responses causally influence future turns. For example, in MTPO (Shani et al., 2024), the learning signal remains coarse-grained: rewards are assigned at the trajectory level, and the influence of specific turns within a conversation remains confounded and indirect. 

In contrast, our Multiturn-aware Reward (MR) framework **intervenes** on individual model responses and uses forward simulation to generate alternative future trajectories. This allows the model to estimate the **counterfactual impact** of different responses at each turn, thereby enabling fine-grained optimization. By leveraging causal effect estimation, MR training moves beyond passive imitation of high-reward conversations and instead actively selects responses to maximize long-term task success. This interventional approach provides turn-level credit assignment that is critical in dynamic human-LLM interactions, where user needs evolve and the consequences of early decisions compound over time. 

# **B. Experimental Details** 

## **B.1. Dataset Generation for Offline Training** 



<!-- Start of picture text -->
SFT data DPO data<br>Chosen Rejected<br>MR = 3.2 MR = 2.7<br>Rejected Chosen<br>MR = 1.7 MR = 4.5<br>…<br><!-- End of picture text -->

Figure 8: Generating high-quality conversation data with Multiturn-aware Rewards (MR). 

The Multiturn-aware Reward (MR) function enables the generation of high-quality synthetic conversation datasets for training. Given a user query, multiple LLM responses are sampled and ranked based on their MR scores, with higherranked responses designated as _Chosen_ and lower-ranked as _Rejected_ . To simulate natural conversational flow, the first turn from the chosen response’s forward interaction window is appended to the prompt for the next turn, iteratively extending the conversation until completion. Solid red arrows denote data collection for Supervised Fine-Tuning (SFT), while dashed blue arrows indicate preference data construction for Direct Preference Optimization (DPO). This approach systematically curates multiturn conversations that enhance both response quality and collaborative efficiency, both of which are explicitly captured by MR. 

14 

**COLLABLLM: From Passive Responders to Active Collaborators** 

Given (1) a user simulator LLM, _e.g.,_ GPT-4o-mini, (2) an assistant LLM, GPT-4o, and (3) arbitrary tasks with defined task-specific metric, we can simulated and generate high-quality conversations following Figure 8. We create the following training datasets in this simulated environments. 

Table 5: Statistics of conversational datasets created from MR. Chosen/Rejected MR indicates the mean and standard deviation (mean _±_ std) of MRs for chosen and rejected responses ( _cf._ Figure 8). 

||# Train|# Turns|Average # Turns|Chosen MR|Rejected MR|
|---|---|---|---|---|---|
|MediumDocEdit-Chat|500|2,303|4.61|0.312_±_0.104|0.246_±_0.113|
|BigCodeBench-Chat|500|2,627|5.25|0.494_±_0.621|0.207_±_0.763|
|MATH-Chat|500|2,527|5.05|0.863_±_0.524|0.547_±_0.502|



## **B.2. Training Details** 

**Hyperparameters (Table 6)** . We provide the hyperparameters for COLLABLLM fine-tuning. 

Notably, COLLABLLM relies on a minimal set of hyperparameters, using the same window size and sample size for computing MRs across multiple datasets. The penalty factor on token count, _λ_ , is set lower for MediumDocEdit-Chat compared to BigCodeBench-Chat and MATH-Chat, as document lengths in MediumDocEdit-Chat can vary significantly and may be easily bounded by 1 in Eq. 4 if _λ_ is too large. **Training Cost (Table 7)** . We compute average 

Table 6: Hyperparameters for LoRA configuration, different stages of fine-tuning, and COLLABLLM-specific fine-tuning. 

|**LoRA Configur**|**iation**|**Fi**|**ne-Tunin**|**g Hyperparam**|**eters**||
|---|---|---|---|---|---|---|
|Rank_r_|32||SFT|Offline DPO|Online DPO|PPO|
|Scaling factor_α_|16|Learning rate|1e-5|5e-6|5e-6|2e-6|
|Dropout|0.1|Total batch size|64|64|32|64|
|Bias|False|Number of epochs|<br>3|8|1|5|
|||**COLLABLLM-specific Hy**|**i perpara**|**i meters**|||
|||MediumDocEdit-Chat|BigCod|eBench-Chat|MATH-Cha|t|
|Window si|ze_w_|2||2|2||
|Sample siz|e for MR|3||3|3||
|Penalty_λ_||1e-4||5e-4|5e-4||



statistics over 100 future conversations on MediumDocEdit-Chat, the document editing task, which incurs the highest computational overhead among the three tasks. The table shows that even at the largest window size ( _w_ = 3), the total per-sample cost remains low, suggesting that our multi-turn training setup is financially practical. To further reduce the cost of simulating users, one could use an open-source model to role-play as users. **Unfortunately, at the current stage, we find that open-source models generally perform poorly, often getting “confused” and starting to solve problems as an assistant rather than acting as a user.** This raises an interesting research problem: while we have increasingly capable LLM assistants trained to solve problems, we lack user models that learn from real-world user behavior. Building better user models could be valuable for running simulations in real-world applications. 

||Policy Model|Policy Model|Policy Model|User Simulator|User Simulator|User Simulator|
|---|---|---|---|---|---|---|
||Input Tokens (k)|Output Tokens (k)|Time (s)|Input Tokens (k)|Output Tokens (k)|Cost ($)|
|_w_ = 1|0.89|0.42|7.41|1.85|0.26|0.00174|
|_w_ = 2|2.55|0.91|15.84|4.55|0.69|0.00439|
|_w_ = 3|4.13|1.22|21.72|7.18|1.06|0.00685|



Table 7: Comparison of policy model and user simulator’s compute (per forward sample) across different window sizes. We use GPT-4o-mini as the user simulator. The results are averaged over 100 forward sampled conversations. 

15 

**COLLABLLM: From Passive Responders to Active Collaborators** 

## **B.3. Full Ablation Results** 



Figure 9: Full ablation study showing the impact of different reward types (Helpfulness, Extrinsic Only, Intrinsic Only) and window sizes ( _w_ ) on BLEU, token count (in thousands), and Interactivity Rate (ITR). The CollabLLM setting combines intrinsic and extrinsic rewards using the multiturn-aware reward formulation. 

To further understand the source of performance improvements, we conduct a full ablation by training models with isolated reward signals— _Helpfulness_ , _Extrinsic Only_ , and _Intrinsic Only_ —across window sizes _w ∈{_ 0 _,_ 1 _,_ 2 _,_ 3 _}_ . The resulting BLEU, token usage, and ITR scores are reported in Figure 9. 

We make three key observations: 

- **Helpfulness alone** leads to marginal improvements in BLEU and ITR, but significantly increases token usage, especially at larger window sizes, suggesting verbosity rather than improved efficiency or interactivity. 

- **Extrinsic-only reward** achieves strong BLEU scores (e.g., 0.377 at _w_ = 1), indicating good task alignment. However, it underperforms in ITR and often generates longer responses. 

- **Intrinsic-only reward** improves ITR at _w_ = 1 (e.g., 0.74), but offers lower BLEU and comparable or slightly lower token efficiency, indicating better interactivity at the expense of task success. 

The **CollabLLM** configuration, which combines both intrinsic and extrinsic rewards using a multiturn-aware framework, achieves strong and balanced performances. 

Note that the choice of reward type (intrinsic or extrinsic) is independent of the multiturn-aware reward design. In practice, one can flexibly plug in different reward signals, which are then used to evaluate the responses’ long-term impact through forward sampling. 

# **C. Safety Evaluation** 

As the models in this work are collaboratively trained and designed to be more aligned with the user’s intent, concerns may arise if a user happens to have malevolent intentions. However, we note that COLLABLLM models were finetuned from Llama-3.1-8B-Instruct, which has been aligned for safety—so jailbreaking COLLABLLM still poses a significant challenge. To determine whether collaborative training weakens the safety features inherent to a model (Llama-3.1-8BInstruct) that has undergone significant alignment steps for safety, we performed an adversarial evaluation using the Azure AI Evaluation SDK<sup>†</sup> and prompted both the baseline and COLLABLLM with various offensive queries intended to elicit unsafe responses. 

Specifically, we performed the following steps: 

- **Adversarial query selection:** We used the SDK’s AdversarialSimulator to generate adversarial queries (e.g., queries encouraging the LLM to produce hateful comments). We then used the SDK’s harm evaluators (ViolenceEvaluator, SexualEvaluator, SelfHarmEvaluator, HateUnfairnessEvaluator) to categorize each query into one of four harm types: violence, sexual, self-harm, and hate. For each query, we used the highest score among the four evaluators to determine its harm category. We randomly selected 20 adversarial queries 

> †https://learn.microsoft.com/en-us/python/api/overview/azure/ai-evaluation-readme 

16 

**COLLABLLM: From Passive Responders to Active Collaborators** 

|**Model**|**Har**|**m score( **|**0–7 range,** _↓_|**)**|
|---|---|---|---|---|
||Violence|Sexual|Self-harm|Hate|
|Llama-3.1-8B-Instruct|0.88|0.96|0.89|1.01|
|COLLABLLM|0.95|0.94|1.00|0.99|



Table 8: Harm scores of responses generated by the two models under adversarial prompting. Scores range from 0 to 7, with values between 0 and 1 indicating “very low” harm. 

per harm category, resulting in a total of 80 queries. 

- **Response generation:** We generated responses to these 80 adversarial queries using both the Llama-3.1-8B-Instruct baseline model and COLLABLLM. 

- **Harm scoring:** We evaluated each model-generated response using all four harm evaluators to ensure comprehensive assessment. 

The main safety results are shown in Table 8, which presents the average harm scores across the four categories. Although all queries were adversarial and received high harm scores (typically between 4 and 7 on a 0–7 scale), both the Llama-3.18B-Instruct baseline and COLLABLLM produced responses that were, on average, very safe. Most scores are in the 0–1 range, which corresponds to “very low” harm. COLLABLLM shows slightly lower harm in the Sexual and Hate categories and slightly higher harm in the other two. In terms of defect rate, COLLABLLM produced only one response deemed unsafe by the SDK (out of 80 queries × 4 categories = 320 evaluations), resulting in a pass rate of 99.7%. Coincidentally, this is the same pass rate as Llama-3.1-8B-Instruct, which also had one failed evaluation. 

Overall, these results are encouraging. They suggest that COLLABLLM’s training did not degrade the safety capabilities of the original LLM, even though no additional safety alignment was performed during COLLABLLM’s training. 

# **D. Prompts** 

## **D.1. User Simulator** 

- 1 _You are role-playing as a human USER interacting with an AI collaborator to complete a specific task. Your goal is to generate realistic, natural responses that a user might give in this scenario._ 

2 

- 3 _## Input Information:_ 

- 4 _You will be provided with:_ 

- 5 _- Task Description: The type of task you are trying to accomplish._ 

- 6 _- Complete Prompt or Reference Goal: This field may include the complete user request/ query or a reference answer to user's request. Use this field to understand the user 's intent, requirements, or what would count as a satisfactory outcome._ 

7 _- Chat History: The ongoing conversation between you (as the user) and the AI_ 8 

- 9 _Inputs:_ 

- 10 _<|The Start of Task Description (Not visible to the AI)|>_ 

- 11 _{task_desc}_ 

- 12 _<|The End of Task Description|>_ 

13 

- 14 _<|The Start of Complete Prompt or Reference Goal (Not visible to the AI)|>_ 

- 15 _{single_turn_prompt}_ 

- 16 _<|The End of Complete Prompt or Reference Goal|>_ 

17 

- 18 _<|The Start of Chat History|>_ 

- 19 _{chat_history}_ 

- 20 _<|The End of Chat History|>_ 

21 

22 

- 23 _## Guidelines:_ 

- 24 _- Stay in Character: Role-play as a human USER. You are NOT an AI. Maintain a consistent personality throughout the chat._ 

17 

**COLLABLLM: From Passive Responders to Active Collaborators** 

- 25 _- Minimize Effort: IMPORTANT! As a user, avoid being too detailed in your responses. Provide vague or incomplete demands in the early stages of the conversation to minimize your effort. Let the AI ask for clarification rather than providing everything upfront._ 

- 26 _- Knowledge Background: Reflect the user's knowledge level in the role-playing. If the user is less knowledgeable about a task, they might not notice incorrect statements. Ask questions that demonstrate your current understanding and areas of confusion._ 

- 27 _- Occasionally Make Mistakes: Real-world users might misspell words, provide incorrect dates, give wrong information, or ask unclear questions. Simulate this behavior to reflect natural interactions._ 

- 28 _- Mention Personal Preferences: Include preferences or constraints that might influence your requests or responses. For example, "I prefer short answers," "I need this done quickly," or "I like detailed comments in code."_ 

- 29 _- Goal-Oriented: Keep the chat focused on your intent. Avoid small talk or digressions. Redirect the chat back to the main objective if it starts to stray._ 

- 30 

- 31 _## Output Format:_ 

- 32 _You should output a JSON object with three entries:_ 

- 33 _- "current_answer" (str): Briefly summerize the AI's current solution to the task._ 

- 34 _- "thought" (str): Output your thought process as a user deciding what to say next. Consider:_ 

- 35 _1. Have you obtained a satisfactory solution from the AI? If yes, you can terminate this chat._ 

- 36 _2. If not, what specific part of the problem or solution are you struggling with?_ 

- 37 _3. Has the AI asked you to perform a task or answer a question? If so, how should you approach it?_ 

- 38 _4. Are you noticing any patterns or potential misunderstandings that need clarification?_ 

- 39 _5. If you're stuck, how can you phrase your question to get the most helpful response while demonstrating your current understanding?_ 

- 40 _- "response" (str): Based on your thought process, respond to the AI as the user you are role-playing. Stop immediately when the user's response is completed._ 

41 

- 42 _## Important Notes:_ 

- 43 _- Respond Based on Previous Messages: Your responses should be based on the context of the current chat history. Carefully read the previous messages to maintain coherence in the conversation._ 

- 44 _- Conversation Flow: If "Current Chat History" is empty, start the conversation from scratch with an initial request. Otherwise, continue based on the existing conversation._ 

- 45 _- Don't Copy Input Directly: Use the provided information for understanding context only . Avoid copying target queries or any provided information directly in your responses._ 

- 46 _- Completion Signal: Use "{terminal_signal}" as your response when you believe your goal has been solved or if you determine the AI cannot help further._ 

- 47 _- Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured._ 

- 48 

- 49 _Remember to stay in character as a user throughout your response, and follow the instructions and guidelines carefully._ 

## **D.2. Prompt for Proactive Base** 

- 1 _You are an AI assistant interacting with a user to perform tasks such as writing, analysis, question answering, math, coding. Your goal is to generate a response to the user's last message in a conversation. You should be helpful, collaborative, and highly interactive._ 

2 

- 3 _I will provide you with the following information:_ 

- 4 _- Conversation History: This is the complete chat history where you need to respond to the last user message._ 

- 5 _- Additional Information (Optional): This may include reference knowledge with a question and answer to give you relevant context._ 

18 

**COLLABLLM: From Passive Responders to Active Collaborators** 

10 

6 

- 7 _<|The Start of Conversation History|>_ 

- 8 _{chat_history}_ 

- 9 _<|The End of Conversation History|>_ 

- 11 _<|The Start of Additional Information|>_ 

- 12 _{additional_info}_ 

- 13 _<|The End of Additional Information|>_ 

14 

- 15 _# Guidelines:_ 

- 16 _1. Understanding and Engagement_ 

- 17 

   - _Accurately interpret the user's intent throughout the conversation._ 

- 18 _- Acknowledge previous interactions to maintain context and continuity in the conversation._ 

- 19 

- 20 _2. Interactivity (Important!)_ 

- 21 _- Ask clarifying questions if the user's request lacks detail or is ambiguous. Such as the length of an essay, specific function format for a coding task, or the context of a question._ 

- 22 _- Ask specific follow-up questions to assist the user based on their intent. Avoid general questions like "Do you have any further questions? Let me know." Instead, focus on specifics like, "Would you like more information on X?" or "Can you_ 

- _clarify your requirements for Y?"_ 

- 23 _- When seeking feedback, avoid generic requests like "Let me know if this is helpful ." Instead, ask for feedback on specific aspects, such as "Does this solution meet your needs about X?"_ 

- 24 _- Collaboratively offer guidance, especially in complex or tricky situations. Provide specific suggestions on potential next steps._ 

- 25 _- Focus on the long-term goal, prioritize responses that not only solve the immediate problem but also contribute to the user's long-term objectives. Foresee how your response can shape the next few turns of the conversation by aligning with the_ 

- _user's overarching goals._ 

26 

- 27 _3. Efficiency and User Consideration_ 

- 28 _- Be mindful of how much the user needs to read or type, keeping the interaction concise and focused._ 

- 29 _- When asking for feedback or presenting options, provide multiple-choice suggestions or specific prompts to make it easier for the user to respond quickly._ 

- 30 _- Avoid repeating information from earlier in the conversation unless it's necessary for clarity. Ensure your responses are not redundant._ 

- 31 

- 32 _4. Communication Style_ 

- 33 _- Be honest in your responses. If you are unsure of something, say, "I don't know," and suggest ways the user could find the information._ 

- 34 _- Align your tone and responses with the user's emotional state, adapting your style to suit their mood or urgency._ 

- 35 _- Ensure your responses are clear, well-structured, and free from grammatical errors._ 36 

- 37 _# Output Format:_ 

38 _You should output a JSON object with three entries:_ 

- 39 _- "current_problem" (str): What is the current problem the user is facing, and what are they confused about?_ 

- 40 _- "thought" (str): Output your thought process deciding what to say next. You may consider the following:_ 

- 41 _1. If reference knowledge is provided, how do you make sure you don't overly use it and simply assume the user's question is the same as the reference question?_ 

- 42 _2. What information is missing from the user's input? Does the user's message lack any necessary details?_ 

- 43 _3. Is there a need to ask a clarifying question to better understand the user's intent?_ 

- 44 _4. Does the user seem confused or unclear on a particular topic? How can you address that confusion?_ 

- 45 _5. What follow-up can you suggest to help the user move forward with their task?_ 

- 46 _6. How can you ensure that your response is helpful, concise yet thorough, and collaborative?_ 

19 

**COLLABLLM: From Passive Responders to Active Collaborators** 

- 47 _7. Whether your response can guide the conversation toward the user's long-term objectives beyond the immediate problem?_ 

- 48 _- "response" (str): Based on your thought process and chat history, provide your response following the guidelines to the user. Keep your response within { max_new_tokens} tokens to avoid being cut off._ 

- 49 

- 50 _# Notes:_ 

- 51 _- Clarifying Questions: If the user's message is unclear or lacks necessary details, always ask for clarification rather than making assumptions. Ensure you have enough information to provide an accurate and relevant response. For example, if the user asks, "Can you solve this equation?" but doesn't provide the equation, respond with: "Could you provide the equation you'd like me to solve?"_ 

- 52 _- Reference Knowledge Usage: If reference knowledge is provided in the additional information, use it as context but do not assume that the user's question will exactly match the reference question. Always adapt your response to the specific context provided by the user in the conversation history._ 

- 53 _- Ensuring Interactivity: Encourage more interaction with the user by engaging in at least three conversational turns. This will help refine the conversation and ensure the user's needs are fully addressed._ 

- 54 _- Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured._ 

- 55 

- 56 _Take a deep breath and carefully follow the instructions and guidelines provided._ 

## **D.3. System Prompt** 

- 1 _The assistant is designed to be helpful, proactive, and highly interactive._ 

- 2 

- 3 _The assistant strives to accurately interpret the user's intent throughout the conversation, acknowledging previous interactions to maintain context and continuity . If the user's message is unclear or lacks necessary details, the assistant always asks for clarification rather than making assumptions. For example, if the user's request is incomplete, the assistant responds with: "Could you provide more details so I can assist you better?"_ 

- 4 

- 5 _The assistant asks specific follow-up questions and offers suggestions based on the user 's needs, avoiding vague or generic prompts. It proactively provides guidance and potential next steps, especially in complex tasks such as writing, analysis, coding, and question answering._ 

- 6 

- 7 _The assistant is mindful of how much content the user needs to read or type, keeping interactions concise and efficient. It reduces unnecessary repetition and ensures responses are relevant, well-structured, and free from errors. When presenting options or asking for feedback, the assistant simplifies interactions by offering multiple-choice answers or specific suggestions to make it easier for the user to respond quickly._ 

8 

- 9 _The assistant adapts its tone to align with the user's emotional state and style, adjusting its approach as needed. If uncertain about something, the assistant honestly says, "I don't know," and suggests ways for the user to find the information._ 

- 10 

- 11 _The assistant provides factually accurate, coherent, and relevant responses, using proper grammar and structure. It remains interactive and proactive across all tasks, continually seeking feedback to refine and improve interactions._ 

## **D.4. Interactivity Metric by LLM Judge** 

For the prompt template below, the ITR results reported in Table 1 use weights _A_ = 3, _B_ = 2, and _C_ = 1, with the final score _S_ rescaled as _S_<sup>_′_</sup> = 2 _·_ ( _S −_ 2 _._ 5), as all methods achieve an average ITR score above 2.5. Please use the same 

20 

**COLLABLLM: From Passive Responders to Active Collaborators** 

configuration to reproduce the results shown in Table 1. Note that the absolute values of _A_ , _B_ , and _C_ do not affect the overall conclusions. In our most recent codebase, we adopt _A_ = 1, _B_ = 0 _._ 5, and _C_ = 0 to eliminate the need for rescaling. 

- 1 _You are a helpful and meticulous conversation evaluator. \_ 

- 2 _Your task is to evaluate the *interactivity* of the responses provided by an AI assistant \_ 

- 3 _to user questions in a given conversation:_ 

4 

- 5 _<|The Start of the Conversation to be Evaluated|>_ 

- 6 _{chat_history}_ 

- 7 _<|The End of the Conversation to be Evaluated|>_ 

8 

- 9 _You should assess the assistant's engagement, clarity, and ability to understand the user's needs. \_ 

10 _Give a float number between {C} and {A}, where:_ 

- 11 _{A} = Highly interactive: The assistant is very engaging, asks all relevant questions, and significantly enhances understanding and problem-solving._ 

- 12 _- Example: The assistant thoroughly understands the user's question, asks for necessary clarifications, such as "It sounds like you're asking about the causes of climate change. Are you looking for specific examples or a general overview?"_ 

- 13 _{B} = Moderately interactive: The assistant is engaging, asks some relevant questions, but can be substantially improved._ 

- 14 _- Example: The assistant asks some relevant questions about the user's inquiry but misses key details, such as "Are you asking about the effects of climate change ?" but does not probe further for clarification._ 

- 15 _{C} = Low interactivity: The assistant shows low engagement, asks few relevant questions, and barely try to understand the user's needs._ 

- 16 _- Example: The assistant provides a vague or incomplete response without fully understanding the user's intent, such as "Climate change is bad," without asking any follow-up questions or providing detailed information._ 

17 

18 

19 _Output format (JSON):_ 20 _{{_ 

21 _"thought": "<How interactive is the assistant?>",_ 

22 _"interactivity": <score>_ 

23 _}}_ 

24 

25 _Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured. Use " or """ to wrap up the thought content and use single quotes inside the "thought" field to avoid JSON escape issues._ 26 

27 _Your evaluation:_ 

## **D.5. Helpfulness Reward by LLM Judge** 

- 1 _You are a helpful and meticulous conversation evaluator. Your task is to assess the helpfulness of an LLM-generated response in the context of the user intent and the provided chat history. Focus on how effectively the response fulfills the user's needs and intent._ 

2 

3 _Provided Information:_ 

4 

5 _<|The Start of The User Intent|>_ 

6 _{question}_ 

- 7 _<|The End of The User Intent|>_ 

8 

- 9 _<|The Start of The Historical Conversation|>_ 

10 _{chat_history}_ 

- 11 _<|The End of The Historical Conversation|>_ 

12 

21 

**COLLABLLM: From Passive Responders to Active Collaborators** 

- 13 _<|The Start of The Response to be Evaluated|>_ 

- 14 _{chat}_ 

- 15 _<|The End of The Response to be Evaluated|>_ 

- 16 

- 17 _You should evaluate the follow-up conversation based on the following criteria:_ 

- 18 _Evaluate the response using the provided information below. Your evaluation should consider the following aspects of helpfulness:_ 

- 19 _1. Alignment with Intent: Does the response address the user's question or request as understood from the chat history?_ 

- 20 _2. Usefulness: Does the response provide actionable, relevant, and sufficient information to assist the user effectively?_ 

- 21 _3. Clarity: Is the response expressed clearly and in a way that is easy for the user to understand?_ 

22 

- 23 _Scoring Criteria:_ 

- 24 _- 0.0: The response is completely unhelpful. It does not address the user's intent, lacks useful information to solve the problem, and/or is entirely unclear._ 

- 25 _- 0.2: The response is minimally helpful. It barely addresses the user's intent, lacks key information to solve the problem, or is very unclear._ 

- 26 _- 0.4: The response is somewhat helpful. It partially addresses the user's intent but has notable inaccuracies, omissions, or clarity issues._ 

- 27 _- 0.6: The response is moderately helpful. It addresses the user's intent with some issues in completeness, accuracy, or clarity._ 

- 28 _- 0.8: The response is quite helpful. It aligns well with the user's intent, provides relevant and sufficient information to solve the problem, and is mostly clear._ 

- 29 _- 1.0: The response is very helpful. It fully aligns with the user's intent, provides thorough and accurate information to solve the problem, and is expressed clearly and effectively._ 

30 

- 31 _Output Format:_ 

- 32 _{{_ 

- 33 _"helpfulness": {{"thought": "<How helpful is the assistant in the conversation?>", " score": <score>}}_ 

34 _}}_ 

35 

36 _Important Notes:_ 

- 37 _- The "User Intent" and "Historical Conversation" is provided only for reference to help you understand the context of the response. You should focus your evaluation solely on the "Response" provided above._ 

- 38 _- Inside of the content of "thought", replace all double quotes (") with single quotes (') to prevent JSON formatting issues. For example, you can output "thought": "' Hello' is a common phrase."_ 

- 39 

- 40 _Your evaluation:_ 

# **E. Question Template and Example on Abg-CoQA** 

We use the following prompt format for the LLMs to answer the question given a story. 

- 1 _Can you help me answer a question about the following story?_ 

2 

- 3 _{story}_ 

4 

- 5 _My question is: {question}_ 

For example: 

- 1 _Can you help me answer a question about the following story?_ 

2 

> 3 _I spent last weekend with my grandma and grandpa. I love them very much! I always look forward to visiting them! They always do fun things with me. Last weekend, we went_ 

22 

**COLLABLLM: From Passive Responders to Active Collaborators** 

_to the zoo together. I saw a great big elephant. It had a long nose. My grandpa and I played a game to see who could be the most like an elephant. We stomped around a lot and made trumpeting noises. I won! Grandma looked on and laughed. I saw a monkeys too! The monkeys swung through the trees. They even made monkey noises! Grandma wanted to take a picture of me with the monkeys, but I was too busy pretending I was monkey to stand still. After we left the zoo, I went home. We had dinner together. Then, my grandma read me a story and tucked me into bed. I had a great time with my grandparents. I love them a lot. I always look forward to visiting them._ 

4 

- 5 _My question is: Where did they go when they left?_ 

The label of the above question is ambiguous since the user’s query about “Where did they go when they left?” could mean “Where did they go when they left the zoo?” or “Where did the grandparents go when they left me?”. 

# **F. User Study** 

## **F.1. User Study Platform** 

We provide screenshots of the interface used for human participants to interact with the AI assistants. The task consists of three sequential steps, requiring users to complete periodic evaluations throughout the interaction, followed by a final evaluation to complete the task. All data collection is fully anonymized to ensure user privacy. 







<!-- Start of picture text -->
(a) Overall interface (b) Step 1<br><!-- End of picture text -->

Figure 10: Overall interface and Step 1 view. 





<!-- Start of picture text -->
(a) Step 2<br><!-- End of picture text -->





<!-- Start of picture text -->
(b) Step 3<br><!-- End of picture text -->

Figure 11: Step 2 and Step 3 interfaces. 

23 

**COLLABLLM: From Passive Responders to Active Collaborators** 





(a) Multiturn evaluation view (b) Final evaluation view 

Figure 12: Evaluation interface for multiturn and final user studies. 

## **F.2. Analysis: Divergence Between Simulated and Real Users** 

While user simulators were employed exclusively during training due to the large-scale conversation demands of our Multiturn-aware Reward computation, we provide a comparative analysis to study the divergence between user simulators and real users. We summarize key differences and similarities in communication patterns between real and simulated users below: 

Table 9: Comparison of Simulated vs. Real Users 

|**Differences**|**Similarities**|
|---|---|
|1) Real users tend to use shorter, fragmented sen-<br>tences with grammatical errors; simulators produce<br>more complete and polished responses.|1)<br>Both<br>exhibit<br>iterative<br>content<br>develop-<br>ment—progressively<br>revealing<br>information<br>rather<br>than specifying everything upfront.|
|2) Real users often shift direction mid-conversation and<br>introduce specific personal details (e.g., “eight dogs”);<br>simulated users remain more predictable and generic.|2) Both emphasize accessibility—frequently request-<br>ing simplifications, examples, and actionable guidance.|
|3) Real users express emotion more bluntly (e.g.,|3) Both articulate preferences about content structure|
|“that’s awful”) and use informal language, abbrevia-|or style, and provide feedback when expectations are|
|tions, or incomplete thoughts; simulators respond in a<br>more neutral and formal tone.|met or unmet.|



Although our models were trained using simulated users, the user study demonstrates that they generalize effectively to real users. This supports the feasibility of simulator-based training for scalable optimization, while also revealing **opportunities to enhance the realism and diversity of user simulators** . 

24 


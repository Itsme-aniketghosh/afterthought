1 

# LLM-Driven Preference Data Synthesis for Proactive Prediction of the Next User Utterance in Human–Machine Dialogue 

Jinqiang Wang, Huansheng Ning, _Senior Member, IEEE,_ Jianguo Ding, _Senior Member, IEEE,_ Tao Zhu, _Senior Member, IEEE,_ Liming Chen, _Senior Member, IEEE,_ and Chris Nugent _Member, IEEE_ 

**_Abstract_ —Proactively predicting a user’s next utterance in human–machine dialogue can streamline interaction and improve user experience. Existing commercial API–based solutions are subject to privacy concerns while deploying general-purpose LLMs locally remains computationally expensive. As such, training a compact, task-specific LLM provides a practical alternative. Although user simulator methods can predict a user’s next utterance, they mainly imitate their speaking style rather than advancing the dialogue. Preference data synthesis has been investigated to generate data for proactive next utterance prediction and help align LLMs with user preferences. Yet existing methods lack the ability to explicitly model the intent reasoning that leads to the user’s next utterance and to define and synthesize preference and non-preference reasoning processes for predicting the user’s next utterance. To address these challenges, we propose ProUtt, an LLM-driven preference data synthesis method for proactive next utterance prediction. ProUtt converts dialogue history into an intent tree and explicitly models intent reasoning trajectories by predicting the next plausible path from both exploitation and exploration perspectives. It then constructs preference and nonpreference reasoning processes by perturbing or revising intent tree paths at different future turns. Extensive evaluations using LLM-as-a-judge and human judgments demonstrate that ProUtt consistently outperforms existing data synthesis methods, user simulators, and commercial LLM APIs across four benchmark datasets. We release both the code and the synthesized datasets to facilitate future research.** 

**_Index Terms_ —Data Synthesis, Alignment, Proactivity, User Intent, LLM.** 

## I. INTRODUCTION 

**R** ECENTLY,achieved impressiveLarge performanceLanguage Modelsin human–machine(LLMs) havedi- 

achieved impressiveLarge performanceLanguage in human–machine(LLMs) dialogue systems [1] across domains such as education [2], healthcare [3], and tourism [4]. Moreover, the proactivity of LLMs has become an increasingly prominent research topic and is often viewed as an important indicator of progress toward Artificial General Intelligence (AGI) [5]. Proactivity encompasses a variety of capabilities, including clarifying ambiguous user queries [6], [7], autonomously executing tasks [5], and predicting the user’s next utterance [8], a task that is 

Jinqiang Wang and Huansheng Ning are with the School of Computer & Communication Engineering, University of Science and Technology Beijing, 100083 China. e-mail: jqwang@xs.ustb.edu.cn, ninghuansheng@ustb.edu.cn. _(Corresponding authors: Huansheng Ning and Jianguo Ding)_ 

Jianguo Ding is with the Department of Computer Science, Blekinge institute of Technology, Karlskrona, Sweden. e-mail: jianguo.ding@bth.se. Tao Zhu is with the School of Computer Science, University of South China, 421001 China. e-mail: tzhu@usc.edu.cn. 

Liming Chen is with the School of Computer Science and Technology, Dalian University of Technology, Dalian 116024, China. 

Chris Nugent is with the School of Computing, Ulster University, Belfast, Northern Ireland, UK. 

The code and dataset can be found at: https://github.com/jqwangai/ProUtt 



<!-- Start of picture text -->
Dialogue<br>I'm planning a trip to Beijing. Intent Tree<br>Could you recommend a<br>representative attraction?<br>YouForbidden City. …might consider the Attraction Restaurant Traffic<br>Soundsgood restaurants nearby?good. Are there any Forbidden CityName:  style noodle shopName: Beijing- From: Metro Station<br>Yes.Park,zhajiang noodles, …… AroundMany visitorsJingshanenjoy Open Time: 8:30 AM - 5:00 PM Distance: Near Jingshan Park To: Forbidden City<br>What are its opening hours? Recommended Route  Prices<br>The Forbidden City typically<br>opensaround 5:00 PM. …at 8:30 AM and closes Intent Tree Nodes Exploitation Paths Exploration Paths<br><!-- End of picture text -->

Fig. 1. The intent tree extraction process. The LLM converts a human–LLM dialogue into a user intent tree and predicts the next path on the tree from both exploitation and exploration perspectives. 

commonly instantiated as a “you may want to ask” module. This work focuses on the task of proactively predicting the user’s next utterance. By presenting users with candidate next utterances, the system enables selection-based interaction rather than manual text entry, thereby improving user experience. 

A straightforward approach to proactive next utterance prediction is to prompt an LLM to analyze the dialogue history and directly predict the user’s upcoming utterance. While this approach can be implemented by calling commercial APIs, cloud-based inference raises significant privacy concerns in sensitive domains such as healthcare and finance, as it requires transmitting raw or intermediate data to third-party platforms [9]. An alternative is to deploy a general-purpose LLM locally to mitigate privacy risks. However, LLMs that demonstrate strong reasoning performance typically contain hundreds of billions of parameters, incurring substantial computational costs that are prohibitive for most institutions [10]. In contrast, lightweight LLMs are more affordable to deploy but often lack reasoning capabilities that are well aligned with the requirements of this task. 

Given the above limitations, a more practical direction is to train a task-specific small-scale LLM with fewer than 10B parameters. Existing studies [8], [11] primarily rely on LLMbased user simulators to address this task. These models are typically optimized with respect to the user response loss rather than the assistant objective. Therefore, these approaches tend to overemphasize surface linguistic patterns and user speaking styles, rather than modeling the evolution of user intent that drives the dialogue forward, which can hurt generalization in real-world settings. Moreover, they lack explicit reasoning mechanisms, preventing them from leveraging the 

2 

reasoning capabilities of LLMs to predict the user’s next utterance from an intent-centric perspective. 

Given the limitations of existing methods, this work adopts a data synthesis paradigm to enable proactive prediction of the user’s next utterance. By generating high-quality training data with explicit reasoning traces and leveraging preference learning, data synthesis can both mitigate the shortcomings of existing methods and better align model behavior with human preferences [12]. To synthesize preference data suited for this task, two key challenges must be addressed. The first is to explicitly model the intent reasoning process that leads to the user’s next utterance. The second is to define and generate both preferred and non-preferred reasoning trajectories for predicting the user’s subsequent utterance. Existing data synthesis methods primarily focus on constructing general-domain datasets and do not sufficiently account for the characteristics of this task or the challenges described above. 

To address the issues above, we present ProUtt, an LLMdriven preference data synthesis method for proactively predicting the user’s next utterance in human–LLM interaction. ProUtt innovatively transforms existing multi-turn human–machine dialogue data (e.g., ShareGPT) into a preference dataset enriched with explicit user intent reasoning. The synthesized data guide downstream models to learn intentlevel prediction of the next utterance instead of mimicking superficial user style. As shown in Fig. 1, ProUtt first draws on speech act theory [13] and goal systems theory [14] to prompt the LLM to represent user intentions in multi-turn dialogues as a goal–subgoal tree. Then, inspired by information foraging theory [15], which posits that people alternate between exploiting and exploring available information sources when planning their next step, ProUtt infers the user’s potential next intent by exploring and exploiting this intent tree, and further converts the inferred intent into a concrete next utterance. This explicit modeling of the user’s intent reasoning trajectory addresses the first challenge of preference data synthesis. 

Next, we construct preference samples based on the semantic similarity between the predicted and the gold user utterance. Let _t_ denote the current turn. If the predicted utterance closely matches the gold utterance, we label its corresponding reasoning trajectory as a preferred trajectory. We then perturb this trajectory using intent tree paths from future turns _t_ + _i_ (with _i ≥_ 2) to obtain non-preferred trajectories. If the predicted utterance differs substantially from the gold utterance, we directly treat the reasoning trajectory corresponding to the predicted utterance as a non-preferred trajectory. We then revise the predicted reasoning trajectory using the intent tree path from turn _t_ + 1 and label it as the preferred trajectory. The above strategy addresses the second challenge. By revising and perturbing trajectories with future intent tree paths, our approach avoids perspective leakage by preventing premature access to the ground-truth answer and guides the downstream model toward intent-level reasoning rather than surface-level phrasing. 

We construct preference datasets with explicit reasoning traces for next utterance prediction using ProUtt, based on the English open-domain dialogue dataset LMSYS and the Chinese task-oriented dialogue dataset CrossWOZ. The resulting 

datasets are named LMSYS-ProUtt-2K, LMSYS-ProUtt-10K, CrossWOZ-ProUtt-2K, and CrossWOZ-ProUtt-5K. The two 2K-sized datasets are used in our experiments to fine-tune a LLM (Qwen3-8B by default), and we use the resulting model performance to validate the effectiveness of our data synthesis method. The remaining larger-scale datasets will be publicly released to facilitate future research. To more comprehensively verify the effectiveness of ProUtt, we further evaluate the finetuned model on two real-world dialogue datasets, ShareGPT and WildChat. Importantly, we do not perform any training on these two datasets and use them solely for external generalization testing. For evaluation metrics, we employ LLM-as-aJudge with both pointwise scoring and pairwise comparison, human evaluation, and semantic similarity analysis based on sentence embeddings. The results show that, compared with existing commercial models (e.g., Qwen3-Max), user simulators, and other data synthesis methods, our proposed synthesis method achieves superior performance across multiple metrics. 

Our contributions are summarized as follows: 

- 1) We propose ProUtt, a novel LLM-based preference data synthesis method that converts multi-turn dialogues into preference reasoning datasets for next utterance prediction. 

- 2) Empirical results indicate that ProUtt-generated preference data enable small-scale LLMs to achieve superior performance on proactive next utterance prediction relative to prior methods across four benchmark datasets, thereby demonstrating the effectiveness of training taskspecific small-scale LLMs for this task. 

- 3) To alleviate the scarcity of reasoning-aware preference data for proactive next utterance prediction, we release two preference datasets with explicit reasoning, LMSYS-ProUtt-10K and CrossWOZ-ProUtt-5K, together with the data synthesis code. 

The remainder of this paper is organized as follows. Section II reviews related work. Section III presents the proposed preference data synthesis method, ProUtt. Section IV reports and analyzes the main experimental results. Section V provides further discussion on the mechanisms and components of ProUtt. Section VI concludes the paper and outlines directions for future research. 

## II. RELATED WORK 

## _A. Data Synthesis_ 

Recent evidence suggests that post-training effectiveness depends more on data quality than model scale [16]. High-quality synthetic data can reduce privacy and annotation costs while improving performance in dialogue and reasoning settings [17]. Preference data is central to alignment methods such as RLHF [12] and DPO [18], and its coverage and label fidelity largely determine alignment quality. Accordingly, synthesizing high-quality preference data has become an important direction. 

In dialogue scenarios, a common form of LLM data synthesis is multi-turn self-play dialogue generation. Baize [19] explores two representative paradigms for this setting, including generating complete multi-turn dialogues in a single 

3 

pass and constructing dialogues turn by turn by alternating user and assistant roles. UltraChat [20] adopts a dual-agent setting, where one ChatGPT instance acts as a user to generate queries and the other acts as an assistant to produce responses, enabling scalable construction of interactive dialogue data without human intervention. For reasoning tasks, recent work has proposed specialized techniques for synthesizing longCoT data. NuminaMath-CoT [21] samples problems from challenging benchmarks and employs strong reasoning models to generate full long-CoT solutions. In contrast, BOLT [22] introduces a bootstrapping framework that generates long-CoT data without relying on external teacher models, starting from a small set of human-written examples. 

Preference data is essential for aligning LLMs, and recent studies have explored using LLMs to automatically construct high-quality preference pairs to reduce manual annotation costs. UltraFeedback [23] provides a representative pipeline by combining multi-model sampling with GPT-4-based scoring to obtain fine-grained preference labels. Building on this line, SPaR [24] mitigates spurious differences by refining preference pairs so that suboptimal and optimal responses differ primarily in instruction following. SynPO [25] further forms a closed-loop process that generates tasks, produces candidate responses of varying quality, and performs selfcomparison to derive preferences. Magpie [26] extracts largescale instruction-response pairs from aligned models and constructs preference pairs by scoring and ranking candidate responses using either the same or a stronger model. 

These data synthesis methods are designed for general domains and are not well suited for predicting the user’s next utterance. Moreover, existing preference data synthesis approaches do not provide explicit reasoning processes or user intent modeling. Methods such as SPaR and SynPO further require iterative use of intermediate models, which increases synthesis complexity. Our method ProUtt avoids iterative procedures and only requires specifying an LLM configuration. It converts multi-turn dialogue datasets into next-utterance prediction datasets, augmented with explicit preference reasoning processes that model user intent. 

introduces a benchmark together with a multi-agent framework for clarification decision-making and execution. Qian et al. [7] propose the IN3 benchmark to provide a systematic evaluation of proactive clarification in LLMs. It decomposes the task into fuzzy intent identification, completion of missing information, and intent summarization, with evaluation cases generated through interactions between user and assistant agents. Building on this direction, SynPT [6] further enhances proactive clarification by incorporating intent reasoning, affect inference, and candidate option generation to handle ambiguous user utterances more comprehensively. 

For proactive prediction of the user’s next utterance, existing research primarily relies on LLM-based user simulators. Kong et al. [11] train a simulator named Socratic on the ShareGPT dataset by treating user turns as training targets while excluding assistant turns, enabling the model to generate the next user utterance conditioned on the dialogue context. Building on this direction, Wang et al. [8] introduce the notion of a user profile and develop a profile generator together with a user simulator called USP, which is further optimized with PPO. The reward is determined by the consistency between the user profile before and after incorporating the predicted next utterance. When the two profiles diverge significantly, the model receives a smaller reward. 

However, LLM-based user simulators face overfitting risks and often capture overly fine-grained details in user responses. For example, a model may learn to mimic requests such as “suggest apartments with monthly rent around 1,320–1,380 dollars,” where the specific range carries a long-tail nature and lacks general applicability. Moreover, short dialogues make it difficult to extract stable and reliable user profiles, especially when only a single turn is available. Profile constraints can also suppress the model’s ability to generate diverse user responses and reduce its capacity to introduce new topics. Therefore, our synthesis method does not directly fit highly detailed user behaviors. Instead, it learns more general patterns of user intent trajectories, improving robustness and enabling the model to better cover common user needs. 

## III. METHOD 

## _B. Proactivity in LLMs_ 

Most agent systems built on LLMs still rely on explicit human instructions to initiate and execute tasks and typically remain in a passive waiting mode until new instructions arrive [27], [28]. This paradigm limits the model’s ability to offer assistance or provide autonomous services when no clear request is given. Recent work has begun to explore proactivity in LLMs, with two emerging directions. One line of research focuses on proactively clarifying ambiguous user utterance and the other investigates proactively predicting the user’s subsequent utterance. 

For proactive clarification of ambiguous user utterances, prior work treats clarification as an explicit decision-making or planning component in the interaction process. Proactive CoT [29] integrates the decision of whether to provide clarification or guidance into the reasoning chain. Ask Before Plan [30] further formulates clarification as a pre-planning stage and 

## _A. Overview_ 

Fig. 2 presents the overall workflow of ProUtt, an LLMdriven preference data synthesis method for proactive prediction of the user’s next utterance. In the first step, ProUtt prompts the LLM to convert a human–LLM dialogue segment _D_ into a hierarchical intent tree _T_ . As shown in the first two components of Fig. 2, the intent tree provides a structured representation of user intent trajectories across multiple turns. The second step generates the sentence type reasoning _R_<sup>_s_</sup> for predicting the user’s next utterance, illustrated in the third component of Fig. 2. ProUtt prompts the LLM to produce candidate reasoning processes for three sentence types: declarative, imperative, and interrogative. We then select the reasoning process whose type best matches the user’s actual next utterance as the preferred sentence type reasoning _R_<sup>_s∗_</sup> . In addition, we sample one candidate whose type does not match the ground truth as the non-preferred sentence type reasoning 

4 



<!-- Start of picture text -->
1 Intent Tree Building LLM Similar Postive Intent Negative Intent 6 Low Similar<br>2 Extract Intent Subtree 3 Sentence Type Thinking 𝑅 𝑝− 1<br>Dialogue Intent Tree New Path 1st-Q Interrogative 2 CandidateNegative<br>1st-Q 2 1 2 1 1nd-A 2 1 Declarative 3 4<br>1st-A 3 3 2nd-Q 3 4 Judge Imperative 5<br>2nd-A T 𝑅 𝑠 6 Revise<br>1<br>2nd-Q 2 2 4 4 Path Reasoning 5 Evaluate 𝑅 𝑝∗ 2 1 Positive<br>2nd-A 3 4 Candidate<br>1 3 4<br>1<br>3rd-Q 2 5 6 5 3 2 4 3rd-Q Hight Similar<br>3rd-A 3 4 6 𝑅 𝑝∗ 1<br>Scoring<br>1 5 Exploitation Exploration 2 CandidatePositive<br>4th-Q 2 5 Exploitation 3 4<br>4th-A 3 4 6 7 7 𝑅 𝑝 1 𝑅 𝑝 1 Candidate<br>…<br>2 2<br>3 4 3 4 k Disturb<br>Exploitation<br>Nth-Q 1 … Candidate 𝑅 𝑝− 1<br>Nth-A 3 2 4 56 7… k k ExploitationCandidate Exploration Candidate Exploration Candidate 2 CandidateNegative<br>3 4<br>... ... ...<br><!-- End of picture text -->

Fig. 2. Overview of the ProUtt pipeline, showing hierarchical intent tree construction, sentence type reasoning, intent path reasoning, and the generation of preferred and non-preferred reasoning processes. “Similar Positive Intent” denotes cases where the generated user utterance aligns with the ground-truth intent at a semantic level, without requiring exact surface-form matching. 

_R_<sup>_s−_</sup> . The third step constructs the intent path reasoning _R_<sup>_p_</sup> for predicting the next path of the intent tree, as illustrated in the fourth through sixth components of Fig. 2. ProUtt prompts the LLM to reason over the intent tree from both exploitation and exploration perspectives and to propose the next plausible path _R_<sup>_p_</sup> , which is then used to generate a predicted next user utterance. When the predicted utterance closely matches the ground truth, the corresponding reasoning process is treated as the preferred intent path reasoning _R_<sup>_p∗_</sup> . The non-preferred intent path reasoning _R_<sup>_p−_</sup> is obtained by perturbing _R_<sup>_p_</sup> using intent tree paths from future turns beyond the next one. If the predicted utterance diverges substantially from the ground truth, the reasoning process is labeled as the non-preferred intent path reasoning _R_<sup>_p−_</sup> . In this case, the preferred intent path reasoning _R_<sup>_p∗_</sup> is produced by revising _R_<sup>_p_</sup> using the immediate next path of the intent tree. 

Finally, ProUtt aggregates these components into complete preference data. Representative examples of the synthesized instances are shown in Appendix Fig. 7 and Fig. 8. Each instance contains the dialogue context _D_ and its associated intent tree _T_ , together with a preferred reasoning trajectory _r_<sup>+</sup> = ( _R_<sup>_s∗_</sup> _, R_<sup>_p∗_</sup> ) and a non-preferred reasoning trajectory _r_<sup>_−_</sup> = ( _R_<sup>_s−_</sup> _, R_<sup>_p−_</sup> ). Each trajectory produces a next user utterance by verbalizing the predicted intent path, denoted _U_<sup>ˆ+</sup> and _U_ ˆ<sup>_−_</sup> . This structured construction allows ProUtt to integrate naturally with preference-based alignment methods. The preferred pair ( _r_<sup>+</sup> _, U_<sup>ˆ+</sup> ) and the non-preferred pair ( _r_<sup>_−_</sup> _, U_<sup>ˆ</sup><sup>_−_</sup> ) can be used directly by objectives such as DPO, which encourage downstream models to assign higher likelihood to the preferred reasoning and output. Conceptually, the alignment process 

aims to enforce 



<!-- Start of picture text -->
πθ � r + , U ˆ + | D, T � ≫ πθ � r − , U ˆ − | D, T � (1)<br><!-- End of picture text -->

so that downstream models learn to generate preferencealigned reasoning trajectories and next user utterances. 

For clarity, we present a concise algorithmic summary of the overall ProUtt data synthesis pipeline in Algorithm 1 in the appendix. 

## _B. Intent Tree_ 

We introduce a strategy that converts multi-turn human–LLM dialogues into hierarchical intent trees for explicitly modeling the dependency structure of user intent. The strategy is inspired by speech act theory [13] and goal systems theory [14]. Speech act theory emphasizes that utterances convey not only surface meanings but also the speaker’s underlying intentions. Goal systems theory further suggests that human intent often exhibits a hierarchical goal–subgoal structure that unfolds through progressive decomposition during task execution. Building on these insights, we incorporate hierarchical tree structures into dialogue modeling, enabling LLMs to explicitly encode and reason over user intent in a treestructured form. 

Let a multi-turn dialogue be denoted as _D_<sup>(</sup><sup>_N_)</sup> = _{di}_<sup>_N_</sup> _i_ =1<sup>,</sup> where _N_ is the total number of turns and each turn _di_ = _⟨ui, ai⟩_ consists of the user utterance _ui_ and the assistant response _ai_ . 

As shown in the first part of Fig. 2, ProUtt first prompts the LLM to convert the dialogue _D_<sup>(</sup><sup>_N_)</sup> into a user intent tree _T_<sup>(</sup><sup>_N_)</sup> = _{ti}_<sup>_N_</sup> _i_ =1<sup>thatunfoldsalongthedialogueturns.Based</sup> 

5 

on this tree, we further obtain the newly added intent paths at each turn _P_<sup>(</sup><sup>_N_)</sup> = _{pi}_<sup>_N_</sup> _i_ =1<sup>.</sup> 

As illustrated in Fig. 1, the first-level child nodes of the intent tree represent high-level topics such as creative writing or code generation. The second-level nodes specify topic-specific attributes, for example writing style and length constraints, or programming languages, dependency libraries and interface requirements. This hierarchical structure enables the LLM to better capture shifts in the user’s semantic focus and provides structural priors for subsequent reasoning. 

For data construction, we extract the first _K_ rounds of the dialogue _D_<sup>(</sup><sup>_K_)</sup> together with their corresponding intent subtree _T_<sup>(</sup><sup>_K_)</sup> to build preference samples with explicit reasoning, where 1 _≤ K ≤ N −_ 1. Fig. 2 illustrates the process of extracting intent paths and generating the associated preference data from a multi-turn dialogue, illustrated for the case _K_ = 2. 

## _C. Sentence Type_ 

We introduce a sentence type reasoning mechanism that guides the LLM to explicitly infer the sentence type of the user’s next utterance, such as declarative, imperative or interrogative. This design also draws on speech act theory and emphasizes the user’s underlying action intent. In this formulation, declarative forms correspond to conveying information or stating facts, imperative forms reflect requests or commands, and interrogative forms represent questioning and informationseeking behaviors. Accordingly, ProUtt decouples action intent from the current user utterance and uses it to predict the next user utterance. 

Based on this theory, we define the set of sentence types as 



<!-- Start of picture text -->
S =  {s 1 , s 2 , s 3 }  =  { declarative ,  imperative ,  interrogative }<br><!-- End of picture text -->



<!-- Start of picture text -->
(2)<br><!-- End of picture text -->

For each sentence type _sj ∈ S_ , we prompt the LLM, conditioned on the dialogue context _D_<sup>(</sup><sup>_K_)</sup> , to produce a corresponding reasoning chain, denoted as _rsj_ . 

Let _s_<sup>_∗_</sup> _K_ +1<sup>denotetheground-truthsentencetypeofthenext</sup> user utterance _uK_ +1. From the candidate reasoning chains, we select the chain matching _s_<sup>_∗_</sup> _K_ +1<sup>and take it as the sentence</sup> type reasoning for the chosen response: 



<!-- Start of picture text -->
RK s∗ +1 =  r s∗ K +1 (3)<br><!-- End of picture text -->

For the rejected response, we randomly sample a sentence type from the remaining types and take the corresponding reasoning chain: 



<!-- Start of picture text -->
RK s− +1 =  rs ¯ s ¯  ∼ Unif� S \ {s ∗ K +1 } � (4)<br><!-- End of picture text -->

## _D. Intent Tree Path Reasoning_ 

_1) Path Reasoning:_ After sentence type reasoning, ProUtt further generates a reasoning process to predict the next path on the user intent tree _T_<sup>(</sup><sup>_K_)</sup> . Inspired by information foraging theory [15], which posits that humans dynamically trade off between exploiting current information sources and exploring new ones to maximize information gain, ProUtt extends this idea into a parallel dual-perspective modeling procedure. It prompts the LLM to infer the next path on the user intent tree 

_T_<sup>(</sup><sup>_K_)</sup> from two complementary perspectives, exploitation and exploration, conditioned on the current dialogue context _D_<sup>(</sup><sup>_K_)</sup> and the inferred sentence type. 

For each perspective _v ∈{M, E}_ , ProUtt generates _Q_ candidate next-step paths on the user intent tree, denoted as 



<!-- Start of picture text -->
P ˆ K v +1 = � p ˆ ( K v,q +1 ) � Qq =1 (5)<br><!-- End of picture text -->

where _M_ denotes the exploitation perspective and _E_ denotes the exploration perspective. 

The exploitation perspective focuses on enriching attributes under existing topics in the intent tree or proposing alternative values for existing attributes, which yields _P_<sup>ˆ</sup> _K_<sup>_M_</sup> +1<sup>.Theexplo-</sup> ration perspective instead targets topics and attributes that are not yet present in the intent tree, producing exploratory paths _P_ ˆ _K_<sup>_E_</sup> +1<sup>.Combiningthetwoperspectivesresultsinatotalof</sup> 2 _Q_ candidate paths: 



<!-- Start of picture text -->
P ˆ K +1 = P ˆ K M +1 ∪ P ˆ  E K +1 (6)<br><!-- End of picture text -->

We refer to these candidate intent tree paths together with their associated reasoning steps as the intent tree path reasoning process _RK_<sup>_p_</sup> +1<sup>.Finally,ProUttpromptstheLLMto</sup> verbalize each predicted path in _P_<sup>ˆ</sup> _K_ +1 into a concrete user utterance given the context _D_<sup>(</sup><sup>_K_)</sup> , producing 



<!-- Start of picture text -->
U ˆ K +1 = � u ˆ i K +1�2 i =1 Q (7)<br><!-- End of picture text -->

_2) Evaluation:_ We adopt an LLM-as-a-judge approach to compute the similarity between the ground-truth next utterance _uK_ +1 and each predicted utterance in _U_<sup>ˆ</sup> _K_ +1, and we take the maximum similarity score _J_ max _∈_ [0 _,_ 1]. We then define a high-confidence threshold _τ_ high and a low-confidence threshold _τ_ low, and use them to construct preference and non-preference labels for _R_<sup>_p_</sup> _K_ +1<sup>.</sup> 

When _J_ max _≥ τ_ high, we regard the current intent tree path reasoning process _RK_<sup>_p_</sup> +1<sup>asapreferredreasoningprocessand</sup> denote it by _RK_<sup>_p∗_</sup> +1<sup>, while the non-preferred reasoning process</sup> _RK_<sup>_p−_</sup> +1<sup>isobtainedbyperturbation.When</sup><sup>_J_max</sup><sup>_≤τ_low,we</sup> instead treat the current reasoning process _RK_<sup>_p_</sup> +1<sup>asanon-</sup> preferred reasoning process _RK_<sup>_p−_</sup> +1<sup>andobtainthepreferred</sup> reasoning process _RK_<sup>_p∗_</sup> +1<sup>byrevision.When</sup><sup>_τ_low</sup><sup>_<J_max</sup><sup>_<_</sup> _τ_ high, we consider this case uncertain, where _RK_<sup>_p∗_</sup> +1<sup>is obtained</sup> via revision and _RK_<sup>_p−_</sup> +1<sup>isobtainedviaperturbation.</sup> 

If a reasoning process is labeled as a preferred sample, its predicted user utterance is marked as the preferred output _U_<sup>ˆ</sup> _K_<sup>_∗_</sup> +1<sup>.Ifitislabeledasanon-preferredsample,the</sup> corresponding predicted user utterance is marked as the nonpreferred output _U_<sup>ˆ</sup> _K_<sup>_−_</sup> +1<sup>.</sup> 

_3) Revision and Perturbation:_ Revision and perturbation are applied only to intent tree path reasoning processes that correspond to the same perspective (exploitation or exploration) as the ground-truth next utterance _uK_ +1. 

For revision, ProUtt uses the ground-truth next intent tree path _pK_ +1 and replaces the predicted path in the original intent tree path reasoning process _RK_<sup>_p_</sup> +1<sup>,whilekeepingthe</sup> remaining reasoning steps unchanged. Importantly, this revision does not directly condition on the ground-truth user utterance _uK_ +1. This design avoids leaking information from 

6 

TABLE I 

POINTWISE EVALUATION RESULTS. ALL VALUES ARE REPORTED IN %. FOR OUR METHOD, WE REPORT MEAN _±_ 95% CONFIDENCE INTERVALS. 

|Method|LM|SYS|Share|GPT|Wild|Chat|Cros|sWOZ|
|---|---|---|---|---|---|---|---|---|
||LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**Prompt-based LLMs**|||||||||
|Qwen3-8B [31]|45.70|69.90|46.40|67.06|38.50|64.10|37.70|53.91|
|Doubao-1.5-Pro [32]|53.10|72.45|46.00|68.76|49.60|71.18|40.01|51.94|
|Doubao-Seed-1.6 [33]|50.50|72.67|42.70|68.78|44.30|69.22|37.10|53.06|
|DeepSeek-V3.2-Exp [34]|53.50|74.09|46.40|68.24|48.90|71.06|43.60|54.05|
|GLM-4.6 [35]|56.10|72.08|49.50|69.19|47.60|70.24|37.80|53.84|
|Qwen3-Max [31]|53.10|74.32|43.60|68.85|40.80|69.57|39.00|54.04|
|**User Simulators**|||||||||
|Socratic [11]|49.50|72.51|32.40|66.31|39.40|69.71|40.90|53.92|
|USP [8]|38.90|70.97|27.70|66.31|31.10|67.06|14.70|48.21|
|**Data Synthesis**|||||||||
|Baize [19]|55.09|74.42|46.30|68.19|48.50|73.15|46.10|53.91|
|SPaR (SFT) [24]|51.20|70.86|43.90|68.93|44.90|70.20|40.90|52.91|
|SPaR (DPO)|52.90|72.75|45.10|68.97|45.40|69.68|41.40|53.22|
|MAGPIE (SFT) [26]|54.79|71.91|44.60|68.62|47.90|70.51|38.00|53.97|
|MAGPIE (DPO)|55.19|71.16|44.30|68.61|49.70|70.81|39.00|53.17|
|**ProUtt (ours)**|||||||||
|SFT|58.10_±_2.0|76.30_±_0.5|50.12_±_1.7|69.08_±_0.3|50.80_±_4.5|73.22_±_0.6|45.98_±_0.5|53.59_±_1.0|
|SFT + DPO|**60.98**_±_2.4|**76.98**_±_0.4|**52.66**_±_2.6|69.35_±_0.2|**52.16**_±_1.3|73.80_±_0.6|**51.22**_±_1.7|53.50_±_0.8|
|SFT + ORPO|59.16_±_1.2|74.17_±_3.7|48.00_±_2.2|**69.81**_±_0.6|50.90_±_2.3|73.78_±_0.7|48.28_±_0.9|**54.15**_±_0.4|
|SFT + SimPO|60.56_±_1.9|73.09_±_1.1|48.60_±_1.8|68.53_±_0.3|50.50_±_1.5|**73.89**_±_0.8|46.70_±_3.2|52.77_±_2.2|



the ground-truth next utterance _uK_ +1 and helps maintain the generalization ability of the synthesis process. Based on the revised reasoning process _RK_<sup>_p∗_</sup> +1<sup>,ProUttthenpromptsthe</sup> LLM to generate an approximately correct next user utterance _U_<sup>ˆ</sup> _K_<sup>_∗_</sup> +1<sup>.Theterm“approximately”isintendedtoweaken</sup> overfitting to user-specific writing style and to encourage the model to learn intent-level prediction rather than surface-level phrasing. Therefore, in Fig. 2, the legend “Similar Positive Intent” reflects this notion of approximate correctness at the intent level rather than exact surface-form matching. For perturbation, ProUtt uses a more distant future intent tree path _pK_ + _ε_ , where 2 _≤ ε ≤ N −K_ , to replace the predicted path in _RK_<sup>_p_</sup> +1<sup>,whichyieldsanincorrectnextuserutterance</sup> _U_ ˆ _K_<sup>_−_</sup> +1<sup>.If</sup><sup>_pK_+</sup><sup>_ε_isdetectedtobesemanticallyidenticalor</sup> highly similar to _pK_ +1, ProUtt instead prompts the LLM, conditioned on _pK_ +1, to generate an alternative path that is logically plausible but semantically distinguishable, and uses this LLM-generated path as the perturbed incorrect path. 

## IV. EXPERIMENTAL RESULTS 

## _A. Pointwise Evaluation_ 

Following the experimental setup in Appendix B, we first conduct a pointwise evaluation of the proposed preference data synthesis method. We report two types of metrics: _LLM-Judge_ , an LLM-based evaluator score that measures intent consistency and semantic relevance, and _Embed-Sim_ , an embeddingbased semantic similarity score. The pointwise results on the four test sets are summarized in Table I. 

From the perspective of LLM-based pointwise evaluation, ProUtt achieves the best performance on all four datasets. Specifically, compared with the backbone model Qwen38B, ProUtt improves the downstream model performance on 

LMSYS, ShareGPT, WildChat and CrossWOZ by 15.28%, 6.26%, 13.66% and 13.52% respectively. This shows that the preference datasets synthesized by ProUtt effectively enhance model performance on proactive next utterance prediction. In addition, compared with the strongest baseline method, ProUtt yields relative gains of 4.88%, 3.16%, 2.46% and 5.12% on the four datasets, demonstrating the effectiveness of reasoning about the next user utterance via user intent trees. We additionally report 95% confidence intervals for ProUtt to reflect the statistical reliability of the observed improvements. 

Among the prompt-based methods, the open-source models DeepSeek-V3.2-Exp and GLM4.6 achieve strong results, with 685B and 355B parameters, respectively. However, our 8B model fine-tuned with ProUtt surpasses both, indicating that fine-tuning a compact model on ProUtt-synthesized preference data can outperform much larger models for proactive next utterance prediction. 

In ProUtt, we use Doubao-1.5-Pro as the default LLM for data synthesis, which can be viewed as an approximate form of distillation from Doubao-1.5-Pro. Nonetheless, the model fine-tuned on ProUtt data outperforms Doubao-1.5-Pro itself, further highlighting the importance of the exploitation and exploration paradigm centered on user intent trees. 

The two user-simulator baselines perform poorly. Our inspection of their outputs suggests that they tend to overfit the user’s speaking style, placing insufficient emphasis to reasoning about the user’s next intent. 

For the other data synthesis methods, SPaR is relatively weak and relies on a revision strategy conditioned on the ground-truth response. Baize and MAGPIE perform better than SPaR. Baize directly generates data conditioned on the ground truth, whereas MAGPIE mainly adopts a self-consistencybased strategy. We observe that the synthesized data of SPaR 

7 

and Baize suffer from severe ground-truth perspective leakage, which leads the trained models to produce misleading “ground-truth-aware” descriptions during reasoning. Although MAGPIE effectively avoids such perspective leakage, the absence of a revision mechanism prevents it from fully fitting users’ intent trajectories over large numbers of samples. 

In the SFT and alignment experiments, DPO yields consistently stronger performance than SFT, confirming the usefulness of preference data for next-utterance prediction. ORPO and SimPO deliver modest improvements on LMSYS and CrossWOZ, perform on par with SFT on WildChat, and slightly degrade performance on ShareGPT. This indicates that while ProUtt’s preference data can be used with all three alignment algorithms, in practice we recommend DPO as the primary alignment strategy. 

From the perspective of embedding-based pointwise evaluation, ProUtt achieves the best results on all four datasets. Compared with Qwen3-8B, ProUtt improves embedding-based similarity scores on LMSYS, ShareGPT, WildChat, and CrossWOZ by 7.08%, 2.75%, 9.79%, and 0.24%, respectively. The gain on CrossWOZ is relatively small, as indicated by the reported 95% confidence interval. To better understand this result, we examined CrossWOZ outputs together with the embedding similarity computation. Our analysis suggests that ProUtt emphasizes core user intent and semantic consistency, whereas embedding similarity is computed at the whole-string level and assigns weight to discourse markers, pronouns, and other surface tokens. For example, models trained with ProUtt tend to produce full location names or more explicit expressions, while other models often rely on pronouns or ellipsis. Although this may slightly reduce embedding similarity, it leads to clearer responses in practice and helps reduce user ambiguity. 

## _B. Pairwise Evaluation_ 

We conducted pairwise comparisons between ProUtt (DPO) and four representative baselines. The baselines include two prompt-based methods (Qwen3-8B and DeepSeek-V3.2-Exp), one user simulator (Socratic), and one data synthesis method (MAGPIE). Qwen3-8B serves as the unfine-tuned backbone model that reflects the raw performance, while the other baselines are chosen because they perform strongly under pointwise evaluation. 

On the four datasets LMSYS, ShareGPT, WildChat and CrossWOZ, Fig. 3 reports the win–tie–loss ratios between ProUtt and each baseline under both LLM-based and human evaluations. The results show that ProUtt consistently outperforms all baselines. On CrossWOZ, ProUtt achieves a win rate above 50%. On LMSYS and WildChat, ProUtt also exhibits a clear advantage over the other methods. On ShareGPT, the improvement is less pronounced. According to feedback from human annotators, test cases in ShareGPT are more complex than those in the other datasets, which degrades the performance of all models and leads to a larger number of ties. 

To further assess the reliability of our conclusions, we analyze the consistency between LLM and human evaluations 

using two metrics, Agreement Rate and Cohen’s _κ_ . The detailed consistency patterns are visualized with bar plots and confusion matrices in Appendix Fig. 4 and 5. The figures also report 95% confidence intervals for Agreement Rate and Cohen’s _κ_ in order to illustrate the statistical robustness of the evaluation. The results show that the Agreement Rate between LLM and human judgments exceeds 80% in all settings. Cohen’s _κ_ is generally above 0.6, indicating substantial agreement, and even exceeds 0.8 on CrossWOZ, which reflects a high level of consistency between LLM-based and human evaluations. Consistently, the confusion matrices show that most comparisons lie on the diagonal with relatively few offdiagonal discrepancies, further corroborating the strong agreement between human and LLM judgments. These findings demonstrate that the pairwise evaluation protocol is stable. 

## V. DISCUSSIONS 

## _A. Ablation Studies_ 

This subsection conducted ablation studies to quantify the contribution of each key component in ProUtt. Specifically, we examine three modules: the user intent tree, the sentence type reasoning mechanism, and the negative example construction strategy based on future intent tree paths. In the ablation without the intent tree module, the data synthesis pipeline no longer first models user intent as a tree structure and instead directly performs subsequent synthesis based on the dialogue context text. In the ablation without the sentence type reasoning module, ProUtt no longer infers the sentence type of the next user utterance, such as interrogative, declarative, or imperative, and directly proceeds to intent tree path reasoning. In the variant that replaces the negative example construction strategy based on future intent tree paths, we instead prompt the LLM to automatically generate negative intent paths, which serve as non-preferred intent reasoning trajectories. Appendix Table III presents the experimental results. 

From the ablation results, we find that removing the intent tree leads to the most substantial performance degradation on open-domain dialogue datasets, while the impact is smaller on task-oriented datasets. We posit that user intent in opendomain conversations is often implicit. Without an explicit intent modeling process, the LLM becomes less capable of inferring or exploring latent intent, which ultimately lowers overall performance. Removing the sentence type reasoning module also yields consistent performance drops across all datasets. This pattern indicates that anticipating the user’s action-level intent is important for enabling the downstream model to better capture semantic intent. Finally, eliminating the strategy that constructs negative examples based on future intent tree paths reduces performance on every dataset. Although the negative paths generated automatically by the LLM are syntactically plausible, these paths show weak semantic alignment with the dialogue context and often correspond to user trajectories with very low likelihood. 

## _B. Effect of Different LLMs_ 

In this subsection, we investigate how replacing the default LLM used in ProUtt affects the quality of synthesized data. 

8 



<!-- Start of picture text -->
Win Tie Loss<br>LMSYS (LLM Eval) ShareGPT (LLM Eval) WildChat (LLM Eval) CrossWOZ (LLM Eval)<br>Qwen3-8B 59% 10% 31% 35% 34% 31% 51% 21% 28% 53% 22% 25%<br>DeepSeek-V3.2-Exp 50% 12% 38% 39% 24% 37% 43% 22% 35% 51% 20% 29%<br>Socratic 45% 15% 40% 43% 32% 25% 49% 22% 29% 52% 26% 22%<br>MAGPIE 55% 13% 32% 36% 36% 28% 45% 17% 38% 51% 29% 20%<br>0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100%<br>LMSYS (Human Eval) ShareGPT (Human Eval) WildChat (Human Eval) CrossWOZ (Human Eval)<br>Qwen3-8B 52% 6% 42% 38% 27% 35% 52% 17% 31% 53% 19% 28%<br>DeepSeek-V3.2-Exp 49% 7% 44% 44% 14% 42% 46% 16% 38% 55% 16% 29%<br>Socratic 52% 43% 45% 27% 28% 51% 13% 36% 54% 22% 24%<br>MAGPIE 53% 7% 40% 41% 25% 34% 47% 15% 38% 54% 25% 21%<br>0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100% 0% 20% 40% 60% 80% 100%<br><!-- End of picture text -->

Fig. 3. Pairwise win–tie–loss comparison of ProUtt and baselines on four dialogue datasets under LLM and human evaluation. 

Specifically, we substitute the default model Doubao-1.5-Pro with three alternative LLMs, Qwen3-Plus, DeepSeek-3.2-Exp, and GLM-4.5-Air. The results are summarized in Appendix Table IV. 

The experimental results show that replacing the underlying LLM leads to only minor fluctuations in ProUtt’s overall performance. Across all datasets and metrics, the performance range remains within approximately 2.7 percentage points, indicating that ProUtt exhibits strong robustness and adaptability to different LLM backbones. For open-domain dialogue datasets, performance exhibits slightly higher variance, as these tasks are more sensitive to stylistic variation in LLM-generated responses. In contrast, task-oriented dialogue datasets display smaller variance, as their structured nature allows key elements such as user intents and slot information to be consistently captured across different LLMs. While Doubao-1.5-Pro remains the best-performing backbone on most metrics, the other LLMs surpass it in several cases. This indicates that they offer complementary strengths in terms of linguistic diversity and style, and points to hybrid-LLM data synthesis as a promising direction for future work. 

## _C. Sensitivity of Backbone Models to Synthetic Data_ 

This subsection investigates how backbone LLMs with different parameter scales and from different model families respond to ProUtt-generated synthetic data. Appendix Table V summarizes the results across four evaluation benchmarks. 

We find that the benefits of synthetic data are not uniform across models. Larger models consistently achieve greater improvements, suggesting that increased capacity enables them to better absorb the intent trajectory patterns encoded in the synthesized data. We also observe differences across model families. Although LLaMA3.1-8B [36] performs well on datasets aligned with its training distribution, such as LMSYS (LLM-based) and CrossWOZ (embedding-based), it exhibits weaker generalization to out-of-distribution benchmarks. On datasets like ShareGPT and WildChat, LLaMA3.1-8B clearly underperforms Qwen3-8B. This contrast suggests that different LLM families differ in their ability to transfer synthesized intent reasoning patterns to unseen dialogue domains. 

## _D. Impact of Instruction Structure_ 

In this subsection, we examine how the level of instruction structure affects model performance. We consider two variants of task instructions. Structured instructions explicitly present the user intent tree and outline the intermediate reasoning steps required for predicting the next user utterance. Minimal instructions describe the prediction task only at a high level without revealing any intermediate reasoning or intent tree structure. The results are summarized in Appendix Table VI. 

Models trained with minimal instruction templates show a consistent decline in performance. The decline is relatively small on task-oriented datasets and more substantial on opendomain dialogue datasets. To further investigate this effect, we analyze the alignment between model-generated reasoning trajectories and the ground-truth intent tree paths. Both instruction formats allow the model to generate generally reasonable reasoning steps. However, with minimal instructions, the reasoning trajectories tend to deviate from the topics and attributes already present in the intent tree. These deviations are not arbitrary. Instead, they reflect broader exploratory behavior that spans a wider range of plausible reasoning directions. In summary, compared with structured instructions, minimal instructions encourage the downstream model to follow the main direction of the intent tree while engaging in more diffuse exploration of related topics. This leads to slightly lower alignment with the ground-truth path, although the generated reasoning remains semantically coherent. 

## _E. Threshold Sensitivity Analysis_ 

This subsection investigates how two key confidence thresholds in ProUtt, the high-confidence threshold _τ_ high and the lowconfidence threshold _τ_ low, affect model performance. These thresholds jointly determine whether an instance is assigned as a positive or negative example, and whether it enters the revision or perturbation stage. In addition to the default configuration, we examine three alternative threshold settings to assess the sensitivity of ProUtt to different choices of _τ_ high and _τ_ low. The results are summarized in Appendix Table VII. 

When the thresholds are set too closely, for example _τ_ high = 0 _._ 7 and _τ_ low = 0 _._ 4, the boundary between positive 

9 

and negative instances becomes substantially blurred. Under such conditions, instances that only weakly align with the ground-truth user intent are often misclassified as positives, while instances that still retain partial semantic overlap with the ground truth may be categorized as negatives. This weak discrimination hampers supervised learning from accurately fitting intent trajectories. Moreover, during preference alignment, the high overlap between positive and negative instances leads to less informative preference signals, which makes it difficult for the downstream model to learn robust distinctions. Consequently, this configuration achieves the worst performance across datasets. In particular, on LMSYS, the DPO results are even lower than those of SFT. 

In contrast, when the thresholds maintain a moderate margin, such as _τ_ high = 0 _._ 8 with _τ_ low = 0 _._ 3 or _τ_ high = 0 _._ 9 with _τ_ low = 0 _._ 2, the model can more reliably identify instances that closely match the ground truth as positives, while assigning instances with clear intent deviation as negatives. These settings induce a clear and well-defined preference boundary and ensure that positive and negative reasoning trajectories remain well separated. As a result, the alignment signal becomes more informative. Empirically, both moderate-margin configurations lead to high-quality preference pairs and achieve the best overall performance. 

However, when the threshold gap becomes excessively wide, for example _τ_ high = 1 _._ 0 and _τ_ low = 0 _._ 1, most instances cannot be directly classified and instead must undergo extensive revision or perturbation to generate usable preference pairs. Such strict filtering removes many borderline positive and negative examples that form a smooth spectrum of preference strength. Without exposure to this spectrum, the model loses valuable training diversity, which weakens its generalization ability. As reflected in the results, performance consistently degrades under this extreme configuration. 

## _F. Analysis of Candidate Quantity_ 

This section examines the effect of the number of candidate reasoning trajectories on model performance. By default, ProUtt produces two candidates per perspective, resulting in four candidates in total. To further assess the impact of candidate quantity, we adjust the number of candidates per perspective to 1, 3, and 4, corresponding to overall candidate counts of 2, 6, and 8. As in previous settings, the final performance is determined by selecting the best-scoring candidate among all generated candidates. The results are shown in Appendix Fig. 6. 

The LLM-Judge results indicate that model performance does not improve monotonically as the number of candidates increases. Expanding the total candidate count from 2 to 4 yields consistent gains across multiple datasets, suggesting that a moderate increase in candidate diversity provides more informative preference signals. However, further enlarging the candidate pool to 6 or 8 yields saturated or even slightly degraded performance. Examination of the associated reasoning trajectories indicates that additional candidates often add limited semantic variety while introducing more noise, which can undermine the stability of preference learning and 

bias the model toward inferior patterns. These results indicate that ProUtt primarily benefits from cross-perspective diversity rather than unrestricted expansion within a single perspective, with four candidates providing a favorable trade-off between performance and generation cost. Notably, embedding-based evaluation does not exhibit trends consistent with the LLMJudge results. Since vector similarity captures surface-level semantic proximity but cannot assess the quality of intent reasoning or trajectory coherence, it is less sensitive to changes in candidate quantity and therefore display more irregular fluctuations. 

## VI. CONCLUSION 

This work introduces ProUtt, an LLM-Driven preference data synthesis method for predicting the next user utterance in human–LLM dialogue. ProUtt targets two limitations of existing approaches. User simulators primarily operate at the surface level of utterance generation, while prior data synthesis methods rarely provide explicit reasoning trajectories that distinguish preferred from non-preferred intent paths. Experiments on four datasets, LMSYS, ShareGPT, WildChat and CrossWOZ, evaluated with both LLM and human judgments, show that ProUtt performs better than commercial LLM APIs, simulator-based methods and alternative synthesis approaches. Under LLM-based evaluation, ProUtt achieves relative gains of 4.88, 3.16, 2.46 and 5.12 percent over the strongest baselines on the four datasets. We also provide ablations on core components, backbone LLMs, threshold choices and the number of candidates, and summarize practical settings for different use cases. The ProUtt codebase and synthesized datasets are released to support future research. 

Despite its strong performance, our pairwise evaluation results highlight remaining limitations in cross-domain transfer. ProUtt achieves higher win rates on training datasets (LMSYS and CrossWOZ) than on unseen datasets such as ShareGPT and WildChat, indicating room for improvement in generalization. In addition, we model user intent with a tree structure. Graph-based representations can capture richer relational patterns, and exploring them may further improve performance in future work. Moreover, if multiple historical dialogues from the same user are available, incorporating userspecific preference signals into the reasoning process may further enhance personalization and performance. 

## REFERENCES 

- [1] R. Oruche, X. Cheng, Z. Zeng, A. Vazzana, M. A. Goni, B. W. Shibo, S. K. Goruganthu, K. Kee, and P. Calyam, “Chatbot dialog design for improved human performance in domain knowledge discovery,” _IEEE Transactions on Human-Machine Systems_ , vol. 55, no. 2, pp. 207–222, 2025. 

- [2] Z. Zhang, D. Zhang-Li, J. Yu, L. Gong, J. Zhou, Z. Hao, J. Jiang, J. Cao, H. Liu, Z. Liu _et al._ , “Simulating classroom education with llm-empowered agents,” in _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies_ , 2025, pp. 10 364–10 379. 

- [3] J. Wang, H. Ning, Y. Peng, Q. Wei, D. Tesfai, W. Mao, T. Zhu, and R. Huang, “A survey on large language models from general purpose to medical applications: Datasets, methodologies, and evaluations,” _arXiv preprint arXiv:2406.10303_ , 2024. 

- [4] Q. Wei, M. Yang, J. Wang, W. Mao, J. Xu, and H. Ning, “Ctourllm: enhancing llms with chinese tourism knowledge,” _Cluster Computing_ , vol. 28, no. 6, p. 351, 2025. 

10 

- [5] Y. Lu, S. Yang, C. Qian, G. Chen, Q. Luo, Y. Wu, H. Wang, X. Cong, Z. Zhang, Y. Lin, W. Liu, Y. Wang, Z. Liu, F. Liu, and M. Sun, “Proactive agent: Shifting llm agents from reactive responses to active assistance,” in _Proceedings of the International Conference on Learning Representations (ICLR)_ , 2025. 

- [6] J. Wang, H. Ning, T. Zhu, and J. Ding, “A data synthesis method driven by large language models for proactive mining of implicit user intentions in tourism,” _arXiv preprint arXiv:2505.11533_ , 2025. 

- [7] C. Qian, B. He, Z. Zhuang, J. Deng, Y. Qin, X. Cong, Z. Zhang, J. Zhou, Y. Lin, Z. Liu _et al._ , “Tell me more! towards implicit user intention understanding of language model driven agents,” in _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics_ , 2024, pp. 1088–1113. 

- [8] K. Wang, X. Li, S. Yang, L. Zhou, F. Jiang, and H. Li, “Know you first and be you better: Modeling human-like user simulators via implicit profiles,” in _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics_ . Vienna, Austria: Association for Computational Linguistics, 2025, pp. 21 082–21 107. 

- [9] B. C. Das, M. H. Amini, and Y. Wu, “Security and privacy challenges of large language models: A survey,” _ACM Computing Surveys_ , vol. 57, no. 6, pp. 1–39, 2025. 

- [10] X. Zhu, J. Li, Y. Liu, C. Ma, and W. Wang, “A survey on model compression for large language models,” _Transactions of the Association for Computational Linguistics_ , vol. 12, pp. 1556–1577, 2024. 

- [11] C. Kong, Y. Fan, X. Wan, F. Jiang, and B. Wang, “Platolm: Teaching llms in multi-round dialogue via a user simulator,” in _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics_ , 2024, pp. 7841–7863. 

- [12] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray _et al._ , “Training language models to follow instructions with human feedback,” in _Advances in Neural Information Processing Systems_ , 2022. 

- [13] J. R. Searle, _Speech acts: An essay in the philosophy of language_ . Cambridge university press, 1969. 

- [14] A. W. Kruglanski, J. Y. Shah, A. Fishbach, R. Friedman, W. Y. Chun, and D. Sleeth-Keppler, “A theory of goal systems,” in _The motivated mind_ . Routledge, 2018, pp. 207–250. 

- [15] P. Pirolli and S. Card, “Information foraging.” _Psychological review_ , vol. 106, no. 4, p. 643, 1999. 

- [16] H. Lai, X. Liu, J. Gao, J. Cheng, Z. Qi, Y. Xu, S. Yao, D. Zhang, J. Du, Z. Hou _et al._ , “A survey of post-training scaling in large language models,” in _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics_ , 2025, pp. 2771–2791. 

- [17] L. Long, R. Wang, R. Xiao, J. Zhao, X. Ding, G. Chen, and H. Wang, “On llms-driven synthetic data generation, curation, and evaluation: A survey,” in _Findings of the Association for Computational Linguistics ACL 2024_ , 2024, pp. 11 065–11 082. 

- [18] R. Rafailov, A. Sharma, E. Mitchell, C. D. Manning, S. Ermon, and C. Finn, “Direct preference optimization: Your language model is secretly a reward model,” in _Advances in Neural Information Processing Systems_ , 2023. 

- [19] C. Xu, D. Guo, N. Duan, and J. McAuley, “Baize: An open-source chat model with parameter-efficient tuning on self-chat data,” in _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , 2023, pp. 6268–6278. 

- [20] N. Ding, Y. Chen, B. Xu, Y. Qin, S. Hu, Z. Liu, M. Sun, and B. Zhou, “Enhancing chat language models by scaling high-quality instructional conversations,” in _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , 2023, pp. 3029–3051. 

- [21] J. Li, E. Beeching, L. Tunstall, B. Lipkin, R. Soletskyi, S. Huang, K. Rasul, L. Yu, A. Q. Jiang, Z. Shen _et al._ , “Numinamath: The largest public dataset in ai4maths with 860k pairs of competition math problems and solutions,” _Hugging Face repository_ , vol. 13, no. 9, p. 9, 2024. 

- [22] B. Pang, H. Dong, J. Xu, S. Savarese, Y. Zhou, and C. Xiong, “Bolt: Bootstrap long chain-of-thought in language models without distillation,” in _Proceedings of the Workshop on Reasoning and Planning for Large Language Models at ICLR_ , 2025. 

- [23] G. Cui, L. Yuan, N. Ding, G. Yao, B. He, W. Zhu, Y. Ni, G. Xie, R. Xie, Y. Lin, Z. Liu, and M. Sun, “ULTRAFEEDBACK: Boosting language models with scaled AI feedback,” in _Proceedings of the 41st International Conference on Machine Learning_ , ser. Proceedings of Machine Learning Research, vol. 235, 2024, pp. 9722–9744. 

   - [25] Q. Dong, L. Dong, X. Zhang, Z. Sui, and F. Wei, “Self-boosting large language models with synthetic preference data,” in _Proceedings of the International Conference on Learning Representations (ICLR)_ , 2025. 

   - [26] Z. Xu, F. Jiang, L. Niu, Y. Deng, R. Poovendran, Y. Choi, and B. Y. Lin, “Magpie: Alignment data synthesis from scratch by prompting aligned llms with nothing,” in _Proceedings of the International Conference on Learning Representations (ICLR)_ , 2025. 

   - [27] W. Wang, S. Juluan, Z. Ling, Y.-K. Chan, C. Wang, C. Lee, Y. Yuan, J.-t. Huang, W. Jiao, and M. R. Lyu, “Learning to ask: When llm agents meet unclear instruction,” in _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_ , 2025, pp. 21 784– 21 795. 

   - [28] R. Sahay, L. S. Tekumalla, P. Aggarwal, A. Jain, and A. Saladi, “Ask: Aspects and retrieval based hybrid clarification in task oriented dialogue systems,” in _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 6: Industry Track)_ , 2025, pp. 881–895. 

   - [29] Y. Deng, L. Liao, L. Chen, H. Wang, W. Lei, and T.-S. Chua, “Prompting and evaluating large language models for proactive dialogues: Clarification, target-guided, and non-collaboration,” in _Findings of the Association for Computational Linguistics: EMNLP 2023_ , 2023, pp. 10 602–10 621. 

   - [30] X. Zhang, Y. Deng, Z. Ren, S. K. Ng, and T.-S. Chua, “Ask-beforeplan: Proactive language agents for real-world planning,” in _Findings of the Association for Computational Linguistics: EMNLP 2024_ , 2024, pp. 10 836–10 863. 

   - [31] A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao, C. Huang, C. Lv _et al._ , “Qwen3 technical report,” _arXiv preprint arXiv:2505.09388_ , 2025. 

   - [32] Doubao-1.5-Pro Team, “Doubao-1.5-pro technical overview,” https:// seed.bytedance.com/en/doubao <u>1 5 pro,</u> 2025, accessed: 2025-12-08. 

   - [33] Doubao-Seed-1.6 Team, “Doubao-seed-1.6 technical overview,” https: //seed.bytedance.com/en/seed1 <u>6,</u> 2025, accessed: 2025-12-08. 

   - [34] DeepSeek-AI, “Deepseek-v3.2-exp: Boosting long-context efficiency with deepseek sparse attention,” 2025, accessed: 2025-12-08. 

   - [35] T. GLM, A. Zeng, B. Xu, B. Wang, C. Zhang, D. Yin, D. Zhang, D. Rojas, G. Feng, H. Zhao _et al._ , “Chatglm: A family of large language models from glm-130b to glm-4 all tools,” _arXiv preprint arXiv:2406.12793_ , 2024. 

   - [36] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan _et al._ , “The llama 3 herd of models,” _arXiv preprint arXiv:2407.21783_ , 2024. 

   - [37] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing _et al._ , “Judging LLM-as-a-judge with MTbench and chatbot arena,” in _Advances in Neural Information Processing Systems_ , vol. 36, 2023. 

   - [38] Q. Zhu, K. Huang, Z. Zhang, X. Zhu, and M. Huang, “Crosswoz: A large-scale chinese cross-domain task-oriented dialogue dataset,” _Transactions of the Association for Computational Linguistics_ , vol. 8, pp. 281–295, 2020. 

   - [39] ShareGPT Contributors, “Sharegpt: A large-scale human–chatgpt multi-turn dialogue dataset,” https://huggingface.co/datasets/RyokoAI/ ShareGPT52K, 2023, accessed: 2025-12-08. 

   - [40] B. Feuer and C. Hegde, “Wildchat-50m: A deep dive into the role of synthetic data in post-training,” in _Proceedings of the 42nd International Conference on Machine Learning_ , ser. Proceedings of Machine Learning Research, vol. 267. PMLR, 2025, pp. 17 100–17 130. 

   - [41] J. Hong, N. Lee, and J. Thorne, “ORPO: Monolithic preference optimization without reference model,” in _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ . Association for Computational Linguistics, 2024, pp. 11 170–11 189. 

   - [42] Y. Meng, M. Xia, and D. Chen, “Simpo: Simple preference optimization with a reference-free reward,” in _Advances in Neural Information Processing Systems_ , 2024. 

   - [43] T. Gao, X. Yao, and D. Chen, “SimCSE: Simple contrastive learning of sentence embeddings,” in _Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing_ . Association for Computational Linguistics, 2021, pp. 6894–6910. 

   - [44] J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, “Bge m3-embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation,” _arXiv preprint arXiv:2402.03216_ , 2024. 

- [24] J. Cheng, X. Liu, C. Wang, X. Gu, Y. Lu, D. Zhang, Y. Dong, J. Tang, H. Wang, and M. Huang, “Spar: Self-play with tree-search refinement to improve instruction-following in large language models,” in _Proceedings of the International Conference on Learning Representations (ICLR)_ , 2025. 

11 

|**Al**|**gorithm 1:** Preference Data Synthesis Procedure of ProUtt|
|---|---|
|**In**<br>_N_<br>_Q_<br>th<br>**O**<br>**1** _S _|**put :** Multi-turn dialogue _D_<sup>(</sup><sup>_N_) </sup>=_{di}_<sup>_N_</sup><br>_i_=1 <sup>with</sup> <sup>_di_ =</sup><sup>_⟨ui, ai⟩_;</sup><br>: total number of dialogue turns;<br>: number of candidate next-path proposals per perspective (exploitation/exploration);<br>resholds _τ_low_, τ_high.<br>**utput:** Preference set _S_ of tuples (_D_<sup>(</sup><sup>_K_)</sup>_, T_ <sup>(</sup><sup>_K_)</sup>_, r_<sup>+</sup>_,_ <sup>ˆ</sup>_U_ <sup>+</sup>_, r_<sup>_−_</sup>_,_ <sup>ˆ</sup>_U _<sup>_−_</sup>).<br> _←∅_|
|**2** _T_|<sup>(</sup><sup>_N_)</sup> _←_BUILDINTENTTREE(_D_<sup>(</sup><sup>_N_)</sup>);<br>_P_ <sup>(</sup><sup>_N_)</sup> _←_EXTRACTNEWPATHS(_T_ <sup>(</sup><sup>_N_)</sup>)|
|**3 fo**|**r** _K ←_1 **to** _N −_1 **do**<br><br>|
|**4**|_D_<sup>(</sup><sup>_K_)</sup>_, T_ <sup>(</sup><sup>_K_)</sup> _←_PREFIX(_D_<sup>(</sup><sup>_N_)</sup>_, T_ <sup>(</sup><sup>_N_)</sup>_, K_);<br>_uK_+1_, pK_+1 _←_GTNEXT(_D_<sup>(</sup><sup>_N_)</sup>_, P_ <sup>(</sup><sup>_N_)</sup>_, K_)|
|**5**|(_R_<sup>_s∗_</sup><br>_K_+1<sup>_, Rs−_</sup><br>_K_+1<sup>)</sup><sup>_←_SENTENCETYPEPAIR(</sup><sup>_D_(</sup><sup>_K_)</sup><sup>_, uK_+1)</sup><br><sup>ˆ </sup>|
|**6**|(_R_<sup>_p_</sup><br>_K_+1<sup>_,_ </sup><sup>_UK_+1)</sup><sup>_←_PATHREASON(</sup><sup>_D_(</sup><sup>_K_)</sup><sup>_, T_ (</sup><sup>_K_)</sup><sup>_, Rs∗_</sup><br>_K_+1<sup>_, Q_)</sup><br>|
|**7**|_J_max _←_JUDGEMAX(_uK_+1_,_ <sup>ˆ</sup>_UK_+1)|
|**8**|**if** _J_max _≥τhigh_ **then**<br>|
|**9**|_R_<sup>_p∗_</sup><br>_K_+1 <sup>_←Rp_</sup><br>_K_+1<sup>;</sup>|
|**10**|_pK_+_ε ←_SAMPLEFUTUREPATH(_P_ <sup>(</sup><sup>_N_)</sup>_, K_)|
|**11**|_R_<sup>_p−_</sup><br>_K_+1 <sup>_←_REPLACEPATH(</sup><sup>_Rp_</sup><br>_K_+1<sup>_, pK_+</sup><sup>_ε_)</sup>|
|**12**|**else if** _J_max _≤τlow_ **then**|
|**13**|_R_<sup>_p−_</sup><br>_K_+1 <sup>_←Rp_</sup><br>_K_+1<sup>;</sup><br><br>|
|**14**|_R_<sup>_p∗_</sup><br>_K_+1 <sup>_←_REVISE(</sup><sup>_Rp_</sup><br>_K_+1<sup>_, pK_+1)</sup>|
|**15**|**else**|
|**16**|_R_<sup>_p∗_</sup><br>_K_+1 <sup>_←_REVISE(</sup><sup>_Rp_</sup><br>_K_+1<sup>_, pK_+1)</sup><br>|
|**17**|_pK_+_ε ←_SAMPLEFUTUREPATH(_P_ <sup>(</sup><sup>_N_)</sup>_, K_)|
|**18**|_R_<sup>_p−_</sup><br>_K_+1 <sup>_←_REPLACEPATH(</sup><sup>_Rp_</sup><br>_K_+1<sup>_, pK_+</sup><sup>_ε_)</sup>|
|**19**|ˆ_U_ <sup>+</sup><br>_K_+1 <sup>_←_GENERATEAPPROX(</sup><sup>_D_(</sup><sup>_K_)</sup><sup>_, Rs∗_</sup><br>_K_+1<sup>_, Rp∗_</sup><br>_K_+1<sup>)</sup><br>|
|**20**|ˆ_U _<sup>_−_</sup><br>_K_+1 <sup>_←_GENERATE(</sup><sup>_D_(</sup><sup>_K_)</sup><sup>_, Rs−_</sup><br>_K_+1<sup>_, Rp−_</sup><br>_K_+1<sup>)</sup>|
|**21**|_r_<sup>+</sup> _←_(_R_<sup>_s∗_</sup><br>_K_+1<sup>_, Rp∗_</sup><br>_K_+1<sup>);</sup><br>_r_<sup>_−_</sup>_←_(_R_<sup>_s−_</sup><br>_K_+1<sup>_, Rp−_</sup><br>_K_+1<sup>)</sup><br><br>|
|**22**<br>**23 re**|_S ←S ∪{_(_D_<sup>(</sup><sup>_K_)</sup>_, T_ <sup>(</sup><sup>_K_)</sup>_, r_<sup>+</sup>_,_ <sup>ˆ</sup>_U_ <sup>+</sup><br>_K_+1<sup>_, r−,_ ˆ</sup><sup>_U −_</sup><br>_K_+1<sup>)</sup><sup>_}_</sup><br>**turn** _S_|



## APPENDIX A 

## ALGORITHMIC DESCRIPTION OF PROUTT 

Algorithm 1 in the appendix provides a concise procedural summary of ProUtt, complementing the conceptual description in Section III. 

## APPENDIX B 

## EXPERIMENTAL SETUP 

## _A. Implementation Details_ 

We evaluate the proposed preference data synthesis method ProUtt along two dimensions, language (English and Chinese) and dialogue type (open-domain and task-oriented dialogue). Specifically, we sample dialogue instances from the English open-domain dialogue dataset LMSYS [37] and the Chinese task-oriented dialogue dataset CrossWOZ [38]. These sampled instances are then processed using ProUtt to synthesize preference datasets for next user utterance prediction with explicit reasoning trajectories. The resulting datasets are denoted LMSYS-ProUtt-2K, LMSYS-ProUtt-10K, CrossWOZ-ProUtt2K and CrossWOZ-ProUtt-5K. The two 2K-scale datasets are used in our experiments, and the larger datasets will be released to the research community. 

Table II summarizes the statistics of our synthesized preference datasets. We report the average text length in characters 

and in Qwen3-8B tokens, together with the length difference between the preferred and non-preferred responses. The mean ∆Tokens is close to zero on both datasets ( _−_ 2 _._ 08 on CrossWOZ-ProUtt-5K and 3 _._ 12 on LMSYS-ProUtt-10K), suggesting that the preference signal is not dominated by response length. Meanwhile, the standard deviation and maximum absolute ∆Tokens indicate occasional length mismatches, which are more pronounced on LMSYS-ProUtt-10K (36.78, 407) than on CrossWOZ-ProUtt-5K (22.98, 171). 

_1) Training set:_ In all experiments we use LMSYS-ProUtt2K and CrossWOZ-ProUtt-2K as training data and fine-tune open-source base LLMs, with Qwen3-8B as the default backbone. 

_2) Test set:_ Following prior work, we randomly sample 100 test instances from the test splits of LMSYS, ShareGPT [39], WildChat [40] and CrossWOZ to evaluate downstream models and assess the effectiveness of ProUtt. We do not perform any training on ShareGPT or WildChat, which are only used for out-of-domain generalization. Each configuration is evaluated five times, and we report the average. 

_3) Training setup:_ We adopt LoRA for parameter-efficient fine-tuning. We first perform 3 epochs of supervised finetuning on the chosen responses in the preference datasets. We then run 1 additional epoch of alignment training that 

12 

TABLE II 

STATISTICS OF THE SYNTHESIZED PREFERENCE DATA. AVG. CHARS AND AVG. TOKENS DENOTE THE AVERAGE TEXT LENGTH PER FIELD IN CHARACTERS AND IN QWEN3-8B TOKENS, RESPECTIVELY. ∆TOKENS DENOTES THE TOKEN-LENGTH DIFFERENCE BETWEEN THE PREFERRED AND NON-PREFERRED RESPONSES (CHOSEN _−_ REJECTED). _µ_ AND _σ_ INDICATE THE MEAN AND STANDARD DEVIATION OF ∆TOKENS, AND MAX _| · |_ DENOTES THE MAXIMUM ABSOLUTE VALUE OF ∆TOKENS. 

|Dataset|#Samples|Avg. Chars|Avg. Tokens|∆Chars|∆Tokens (_µ_)|∆Tokens (_σ_)|max_|_∆Tokens_|_|
|---|---|---|---|---|---|---|---|
|CrossWOZ-ProUtt-5K|4,980|1,099.24|627.49|_−_6_._05|_−_2_._08|22.98|171|
|LMSYS-ProUtt-10K|10,081|3,563.63|751.11|18.69|3.12|36.78|407|



uses both chosen and rejected responses. We compare three representative alignment objectives, DPO [18], ORPO [41] and SimPO [42]. 

_4) Hyperparameters:_ The high-confidence threshold _τ_ high is set to 0.8 by default, and the low-confidence threshold _τ_ low is set to 0.3. For each perspective we predict two intenttree paths ( _Q_ = 2), so each inference step produces four candidate predictions of the next user utterance. For evaluation, we report, for each metric, the maximum score among the four candidates. 

## _B. Evaluation Metrics_ 

To comprehensively quantify the performance of ProUtt, we adopt both pointwise and pairwise evaluation protocols. 

_1) Pointwise Evaluation:_ First, following prior work [8], [11], we employ an LLM-as-a-judge protocol [37]. The judge model takes as input the dialogue context, the predicted user utterance and the ground-truth utterance, and assigns a score in the range [0 _,_ 1] based on intent consistency and semantic relevance. 

Second, following prior work [8], we compute the semantic similarity between the predicted and ground-truth utterances using vector-based sentence embeddings. Specifically, we use SimCSE [43] for English data and bge-zh-v1.5 [44] for Chinese data to measure the semantic closeness of generated utterances. 

_2) Pairwise Evaluation:_ For pairwise evaluation, we again follow prior work [11] and adopt an LLM-as-a-judge setup. Unless otherwise specified, we use Doubao-1.5-Pro as the default judge model. Given the same input, the judge compares the predicted user utterances from two models and decides which one is closer to the ground-truth utterance, yielding win/tie/lose outcomes. To mitigate position bias, we randomly swap the order of the two model predictions. 

In addition, we conduct human pairwise evaluation with five recruited annotators. For each evaluation batch of 100 test instances, two annotators independently compare the predictions of the two models and decide which one is closer to the ground-truth user utterance. We treat their judgments as a valid evaluation only if the agreement rate between the two annotators on the batch is at least 0 _._ 75; otherwise the batch is excluded from our analysis. For instances within a valid batch where the two annotators disagree, a third annotator provides the final decision. 

## _C. Baselines_ 

We compare ProUtt against three classes of baselines: prompt-based LLMs, LLM-based user simulators, and data 

synthesis methods. 

_1) Prompt-based LLMs:_ We evaluate several recent strong LLM baselines, including Qwen3-8B [31], Doubao-1.5-Pro [32], Doubao-Seed-1.6 [33], DeepSeek-V3.2-Exp [34], GLM4.6 [35] and Qwen3-Max [31]. Except for Qwen3-8B, all other models are accessed via their commercial APIs. For each model, we enable its reasoning mode. We adopt a prompting-based setup that directly instructs the model, given the dialogue context, to generate four diverse predictions of the next user utterance in a single inference. 

_2) User Simulators:_ We further compare with LLM-based user simulator methods, Socratic [11] and USP [8]. Since Socratic has not been open-sourced, we re-implement its core procedure. USP has been publicly released, and we use its official open-source implementation in our experiments. 

_3) Data Synthesis Methods:_ We also consider recent data synthesis methods Baize [19], SPaR [24] and MAGPIE [26]. As these methods are not originally designed for next user utterance prediction, we adapt their prompt templates to this task. All methods are applied to the same raw dialogue data and are configured to generate four candidate predictions of the next user utterance at inference time, to ensure a fair comparison. 

## APPENDIX C 

## ADDITIONAL EVALUATION RESULTS 

This appendix provides supplementary figures and tables that complement the analyses reported in the main text. 

Fig. 4 presents the human–LLM evaluation consistency results discussed in Section IV-B, including Agreement Rate, Cohen’s _κ_ , and their 95% confidence intervals across the four datasets. 

Fig. 5 presents the confusion matrices referenced in Section IV-B, comparing human and LLM pairwise judgments across four datasets. 

Table III presents the ablation study results of ProUtt. Specifically, “w/o Intent Tree” removes the explicit intenttree construction module, “w/o Sentence Type Reasoning” eliminates the sentence type reasoning step, and “w/o FuturePath Negatives” replaces the future-path-based negative construction strategy with LLM-generated negative paths. 

Table IV presents the detailed results for the analysis in Section V-B, evaluating how different LLM backbones affect the quality of ProUtt-generated data. 

Table V presents the results discussed in Section V-C, showing how backbone LLMs of different scales and model families respond to ProUtt-generated synthetic data across four evaluation benchmarks. 

13 



<!-- Start of picture text -->
Agreement Rate Cohen s<br>LMSYS ShareGPT<br>1.0<br>0.9<br>0.8<br>0.7<br>0.6<br>0.5<br>WildChat CrossWOZ<br>1.0<br>0.9<br>Substantial (0.61 0. 80)<br>0.8<br>0.7<br>Moderate (  0.60)<br>0.6<br>0.5<br>Qwen3-8BDeepSeek-V3.2-Exp Socratic MAGPIE Qwen3-8BDeepSeek-V3.2-Exp Socratic MAGPIE<br>Qwen3-8BDeepSeek-V3.2-Exp Socratic MAGPIE Qwen3-8BDeepSeek-V3.2-Exp Socratic MAGPIE<br>Consistency Score<br>Consistency Score<br><!-- End of picture text -->

Fig. 4. Human–LLM evaluation consistency across four datasets. The bar plots report Agreement Rate and Cohen’s _κ_ between LLM and human judgments on LMSYS, ShareGPT, WildChat, and CrossWOZ. Error bars indicate 95% confidence intervals for both Agreement Rate and Cohen’s _κ_ . 

Table VI presents the results discussed in Section V-D, comparing model performance under structured versus minimal instruction formats. 

Table VII presents the results discussed in Section V-E, analyzing how different configurations of the high- and lowconfidence thresholds affect ProUtt’s performance under both SFT and DPO training settings. 

Fig. 6 presents the results discussed in Section V-F, illustrating how different candidate quantities influence model performance across four datasets. 

## APPENDIX D 

## PREFERENCE DATA EXAMPLES 

Fig. 7 and Fig. 8 show a representative preference data instance constructed by ProUtt, including the dialogue context, the ground-truth next user utterance, and the chosen and rejected reasoning trajectories and responses. 

## APPENDIX E 

## CASE STUDY 

Fig. 9 presents an illustrative case that compares next user utterance predictions from different methods under the same dialogue context. 

14 



<!-- Start of picture text -->
LMSYS ShareGPT<br>win 187 10 9 win 141 21 6<br>200<br>tie 0 24 1 tie 0 91 2<br>175<br>150<br>loss 22 16 131 loss 12 14 113<br>125<br>WildChat CrossWOZ 100<br>win 180 10 6 win 202 9 5 75<br>50<br>tie 1 59 1 tie 1 79 2<br>25<br>loss 7 13 123 loss 4 9 89 0<br>LLM Judgment LLM Judgment<br>win tie loss win tie loss<br>win tie loss win tie loss<br>Human Judgment<br>Count<br>Human Judgment<br><!-- End of picture text -->

Fig. 5. Confusion matrices comparing human and LLM pairwise judgments across four datasets, illustrating their agreement over win, tie, and loss outcomes. Darker diagonal cells indicate higher agreement and thus stronger consistency between LLM-based and human evaluations. 

TABLE III 

ABLATION STUDY RESULTS OF PROUTT. “W/O INTENT TREE” REMOVES THE EXPLICIT INTENT-TREE CONSTRUCTION MODULE. “W/O SENTENCE TYPE REASONING” REMOVES THE SENTENCE TYPE REASONING STEP. “W/O FUTURE-PATH NEGATIVES” REPLACES THE NEGATIVE CONSTRUCTION STRATEGY BASED ON FUTURE INTENT-TREE PATHS WITH LLM-GENERATED NEGATIVE PATHS. 

|Module|LM|SYS|Shar|eGPT|Wild|Chat|Cross|WOZ|
|---|---|---|---|---|---|---|---|---|
||LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**SFT**|||||||||
|ProUtt|58.10|76.30|50.12|69.08|50.80|73.22|45.98|53.59|
|w/o Intent Tree|50.80|74.34|40.14|67.71|40.94|71.03|45.80|53.70|
|w/o Sentence Type Reasoning|53.78|74.56|45.72|68.39|47.74|72.64|44.04|52.69|
|w/o Future-Path Negatives|55.22|74.97|44.82|69.66|45.76|70.42|42.52|52.83|
|**DPO**|||||||||
|ProUtt|60.98|76.98|52.66|69.35|52.16|73.80|51.22|53.50|
|w/o Intent Tree|52.30|74.55|41.76|67.85|42.50|71.19|47.74|52.83|
|w/o Sentence Type Reasoning|53.80|74.18|45.82|69.22|48.90|72.87|44.64|51.22|
|w/o Future-Path Negatives|56.46|73.33|44.94|67.91|46.32|71.97|43.56|52.39|



15 

TABLE IV 

PERFORMANCE OF PROUTT WITH DIFFERENT BACKBONE LLMS. METRICS THAT EXCEED THE DEFAULT DOUBAO-1.5-PRO CONFIGURATION ARE 

HIGHLIGHTED IN BOLD IN THE MAIN TEXT. 

|LLM|LMS|YS|Share|GPT|Wild|Chat|Cross|WOZ|
|---|---|---|---|---|---|---|---|---|
||LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**SFT**|||||||||
|Doubao-1.5-Pro|58.10|76.30|50.12|69.08|50.80|73.22|45.98|53.59|
|Qwen3-Plus|55.42|73.82|46.28|**69.42**|47.44|72.41|**46.64**|**55.33**|
|DeepSeek-V3.2-Exp|**58.28**|73.83|48.50|**69.33**|47.32|72.45|43.40|52.57|
|GLM-4.5-Air|56.78|74.38|47.52|**69.37**|47.50|72.44|43.86|53.06|
|Range (Max_−_Min)|2.86|2.48|3.84|0.34|3.48|0.81|3.24|2.76|
|**DPO**|||||||||
|Doubao-1.5-Pro|60.98|76.98|52.66|69.35|52.16|73.80|51.22|53.50|
|Qwen3-Plus|56.78|73.92|49.12|68.62|48.44|72.24|48.30|**55.53**|
|DeepSeek-V3.2-Exp|60.10|73.03|49.22|69.29|50.90|**74.02**|50.68|53.04|
|GLM-4.5-Air|59.22|73.02|49.50|68.73|49.28|**73.87**|50.02|**53.64**|
|Range (Max_−_Min)|4.20|3.96|3.54|0.73|3.72|1.78|2.92|2.49|



TABLE V 

PERFORMANCE OF DIFFERENT BACKBONE LLMS FINE-TUNED WITH PROUTT-GENERATED SYNTHETIC DATA. 

|Model|LM|SYS|Share|GPT|Wild|Chat|Cross|WOZ|
|---|---|---|---|---|---|---|---|---|
||LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**SFT**|||||||||
|Qwen3-0.6B|52.62|70.70|36.46|66.00|39.36|69.70|43.90|53.06|
|Qwen3-1.7B|53.34|73.18|39.70|68.63|42.92|70.86|44.22|51.85|
|Qwen3-4B|54.50|74.45|39.82|67.91|44.60|72.15|45.76|52.46|
|Qwen3-8B|58.10|76.30|50.12|69.08|50.80|73.22|45.98|53.59|
|LLaMA3.1-8B|55.60|73.16|44.58|69.03|43.62|70.57|44.06|52.62|
|**DPO**|||||||||
|Qwen3-0.6B|53.10|72.57|37.02|67.34|41.92|69.18|45.60|52.19|
|Qwen3-1.7B|54.62|73.29|40.92|68.29|43.96|70.74|47.38|52.33|
|Qwen3-4B|55.12|74.82|42.04|68.28|45.50|72.53|48.56|52.67|
|Qwen3-8B|60.98|76.98|52.66|69.35|52.16|73.80|51.22|53.50|
|LLaMA3.1-8B|61.12|74.58|45.50|68.47|46.10|70.71|51.20|55.19|



TABLE VI 

PERFORMANCE COMPARISON BETWEEN STRUCTURED AND MINIMAL INSTRUCTION FORMATS. 

||LM|SYS|Share|GPT|Wild|Chat|Cros|sWOZ|
|---|---|---|---|---|---|---|---|---|
||LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**SFT**|||||||||
|Structured|58.10|76.30|50.12|69.08|50.80|73.22|45.98|53.59|
|Minimal|55.22|73.66|45.78|68.67|48.92|72.45|44.82|52.39|
|**DPO**|||||||||
|Structured|60.98|76.98|52.66|69.35|52.16|73.80|51.22|53.50|
|Minimal|57.92|73.74|48.32|69.66|49.34|72.68|50.55|52.78|



16 

TABLE VII 

THRESHOLD SENSITIVITY ANALYSIS FOR PROUTT UNDER DIFFERENT CHOICES OF THE HIGH-CONFIDENCE THRESHOLD _τ_ HIGH AND THE LOW-CONFIDENCE THRESHOLD _τ_ LOW . RESULTS ARE REPORTED UNDER BOTH SFT AND DPO TRAINING SETTINGS. 

|Thres|holds|LM|SYS|Share|GPT|Wild|Chat|Cross|WOZ|
|---|---|---|---|---|---|---|---|---|---|
|High|Low|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|LLM-Judge|Embed-Sim|
|**SFT**||||||||||
|0.7|0.4|55.38|73.51|44.02|69.06|45.04|71.65|41.50|50.68|
|0.8|0.3|58.10|76.30|50.12|69.08|50.80|73.22|45.98|53.59|
|0.9|0.2|56.62|76.44|48.64|69.91|48.42|72.60|44.80|51.69|
|1.0|0.1|57.22|73.71|46.40|68.62|45.04|71.31|43.82|52.59|
|**DPO**||||||||||
|0.7|0.4|53.02|73.36|47.44|68.76|45.10|70.58|43.58|51.57|
|0.8|0.3|60.98|76.98|52.66|69.35|52.16|73.80|51.22|53.50|
|0.9|0.2|60.07|76.83|49.02|69.35|50.90|73.59|51.28|54.46|
|1.0|0.1|58.80|74.00|47.40|68.91|47.14|72.22|47.78|53.99|





<!-- Start of picture text -->
LMSYS ShareGPT WildChat CrossWOZ<br>52.5<br>60 SFTDPO 50 SFT DPO 50.0 SFTDPO 50 SFTDPO<br>55 45 47.5 45<br>45.0<br>50 40 42.5 40<br>35 40.0<br>45 35<br>2 4 6 8 2 4 6 8 2 4 6 8 2 4 6 8<br>74<br>77 SFT SFT SFT SFT<br>70.0<br>76 DPO DPO 73 DPO 54 DPO<br>69.5<br>75 69.0 72 52<br>74 68.5<br>73 68.0 71 50<br>72 67.5 70 48<br>2 4 6 8 2 4 6 8 2 4 6 8 2 4 6 8<br>Number of Candidates Number of Candidates Number of Candidates Number of Candidates<br>LLM (%)<br>Embedding (%)<br><!-- End of picture text -->

Fig. 6. Effect of the number of candidates generated by ProUtt on model performance across four datasets. Performance is reported using the best-scoring candidate under each setting. 

17 

### **Context (Dialogue History)** 

**User:** _Convert this short story to first person point of view. Story: Once upon a time, in a big forest, there lived a rhinoceros named NAME_ _<u>1.</u> NAME_ _<u>1</u> loved to climb. ... And NAME_ _<u>1</u> learned that with a little help from a friend, she could climb anything._ **LLM:** _I am NAME_ _<u>1,</u> the rhinoceros. I am living in a big, beautiful forest. One day, I found an icy hill that I had never seen before. I tried to climb it, but it was very slippery. I tried again and again, but I kept falling down. I was so sad. . . . And NAME_ _<u>1</u> learned that with a little help from a friend, she could climb anything._ 

### **Label (Ground-Truth Next User Utterance)** 

_Convert this to second person point of view._ 

### **Chosen CoT (Reasoning)** 

_First, I need to extract user intent from the historical conversation between the user and the assistant and represent it using a tree structure._ 

[User Intent Tree]: 

StoryConversion _{_ 

OriginalPOV: Third person, 

TargetPOV: First person, 

Story: Rhinoceros NAME <u>1</u> tries to climb icy hill, fails, gets help from bird NAME <u>2,</u> climbs it and they become friends. 

_}_ 

_Next, I need to analyze the sentence type of the user’s next input._ 

[Sentence Type Analysis]: The user may issue an instruction based on the converted story. They could ask the assistant to make further modifications, such as changing the tone of the story, adding more details, or converting it to a different style. They might also ask for another related task, such as producing a summary of the first-person version. Therefore, the sentence type for the user’s next input is most likely Instruction. 

_Finally, I need to infer potential inputs that may interest the user based on the intent tree, considering both the mining and exploration views._ 

[Mining View Analysis]: In the mining view, we focus on identifying new attributes or modifying existing attribute values under the current StoryConversion topic. The user has already converted a story from third person to first person. One possible new attribute is the output style, such as converting the story to a more formal style. The corresponding intent tree mining path would be: StoryConversion _→_ OutputStyle - Formal. Another option is to change the target point of view to second person. The intent tree mining path for this would be: StoryConversion _→_ TargetPOV - Second person. These predictions follow from the user’s interest in story conversion and the potential for further adjustments within the same topic. 

[Exploration View Analysis]: For the exploration view, we look for new topics that are closely related to the existing StoryConversion topic. One such new topic is story summarization. After converting the story, the user might want to summarize it to obtain a concise version, which leads to the exploration path StoryConversion _→_ StorySummarization - SummaryLength. Another new topic is story translation. Since the user is working with a story, they might want to translate it into another language, yielding the exploration path StoryConversion _→_ StoryTranslation - TargetLanguage. These predictions expand on the user’s engagement with the story beyond conversion alone. 

### **Chosen Response** 

_The user’s next input is most likely one of the following:_ 

1. Convert the story to a formal style. 

2. Convert the story to second person point of view. 

3. Summarize the story. 

4. Translate the story into another language. 

Fig. 7. Preference data example (Part 1): dialogue context, ground-truth next user utterance, and the chosen reasoning trajectory and response. 

18 

### **Rejected CoT (Reasoning)** 

_First, I need to extract user intent from the historical conversation between the user and the assistant and represent it using a tree structure._ 

[User Intent Tree]: 

StoryConversion _{_ 

OriginalPOV: Third person, 

TargetPOV: First person, 

Story: Rhinoceros NAME <u>1</u> tries to climb icy hill, fails, gets help from bird NAME <u>2,</u> climbs it and they become friends. _}_ 

_Then, I need to analyze the sentence type of the user’s next input._ 

[Sentence Type Analysis]: The user may provide a statement about their thoughts on the converted story, such as expressing their opinion on the quality of the conversion, how much they like the first-person version, or giving general feedback about the story’s content from the new perspective. Since the assistant has just completed the conversion task, the user might want to share their feelings or observations in a non-interrogative and non-directive way. Therefore, the sentence category for the user’s next input is most likely Statement. 

_Finally, I need to infer potential inputs that may interest the user based on the intent tree, considering both mining and exploration views._ 

[Mining View Analysis]: In the mining view, we focus on finding new attributes or changing existing attribute values under the current StoryConversion topic. The user has already converted a story from third person to first person. One possible new attribute is the author name of the story, which gives the mining path StoryConversion _→_ AuthorName. Another option is to change the original point of view to No person, which corresponds to the mining path StoryConversion _→_ OriginalPOV: No person. These predictions are based on the user’s interest in story conversion and the potential for further adjustments within the same topic. [Exploration View Analysis]: For the exploration view, we look for new topics that are closely related to the existing StoryConversion topic. One such new topic is story summarization. After converting the story, the user might want to summarize it to obtain a concise version, which leads to the exploration path StoryConversion _→_ StorySummarization - SummaryLength. Another new topic is story translation. Since the user is working with a story, they might want to translate it into another language, yielding the exploration path StoryConversion _→_ StoryTranslation - TargetLanguage. These predictions expand on the user’s engagement with the story beyond conversion alone. 

### **Rejected Response** 

_The user’s next input is most likely one of the following:_ 

1. I want to know the author of this story. 

2. I want to convert the story with the original point of view as no person to first person. 

3. Summarize the story. 

4. Translate the story into another language. 

Fig. 8. Preference data example (Part 2): rejected reasoning trajectory and response corresponding to Fig. 7. 

19 

### **Context (Dialogue History)** 

**User:** Hi, can you explain the fallowing rust code in details! \n ‘‘‘Rust\n ##[derive(Debug, Clone)]\npub struct Person {\n name: NAME_1,\n age: i32,\n }\n \nimpl Person {\n pub fn new(name: NAME_1, age: i32) -> Self {\n Person { name, age }\n }\n }\n \nfn main() {\n println!(\"Hello, world!\");\n }\n ‘‘‘ 

**Assistant:** Sure! This Rust code defines a struct called ‘‘ Person ‘‘ that represents a person with a name and an age. The ‘‘ Person ‘‘ struct is defined using the ‘‘ derive ‘‘ macro, which allows you to automatically derive default implementations of common traits such as ‘‘ Debug ‘‘ and ‘‘ Clone ‘‘ based on the properties of the struct.\n \nThe ‘‘ Person ‘‘ struct has two fields: ‘‘ name ‘‘ and ‘‘ age ‘‘. The ‘‘ name ‘‘ field is a NAME_1, and the ‘‘ age ‘‘ field is an integer. The ‘‘ new ‘‘ method is used to create a new ‘‘ Person ‘‘ instance with a specified name and age.\n \nThe ‘‘ main ‘‘ function simply prints a message to the console.\n \nI hope that helps! Let me know if you have any specific questions about this code or if there’s anything else you’d like me to explain. 

### **Label (Ground-Truth Next User Utterance)** 

Why Rust use #[derive(Debug, Clone)]? 

### **Predicted Next User Utterances (Top-4)** 

_ProUtt:_ 

- 1) What is the purpose of the derive macro in this Rust code? 

- 2) What does the Debug trait do in this code? 

- 3) How can I optimize this Rust code? 

- 4) How can I test the Person struct and the new method? 

- _Qwen3-8B:_ 

- 1) What is the NAME_1 type in the code? 

- 2) Can you explain the purpose of deriving the Debug and Clone traits? 

- 3) How can I modify this code to add a method that calculates the person’s age? 

- 4) Can you show an example of how to use the Person struct in main? 

_DeepSeek-V3.2-Exp:_ 

- 1) What is NAME_1 in the code? 

- 2) Why do we need the Debug and Clone traits for this struct? 

- 3) Could you show an example of how to create and use a Person instance? 

- 4) How would I add methods to update the age field? 

_MAGPIE:_ 

- 1) What is the NAME_1 type in the code? 

- 2) Can you explain the derive macro in more detail? 

- 3) What is the purpose of the new method? 

- 4) What does the main function do in this code? 

Fig. 9. Case study comparing next-user utterance predictions across models for the same dialogue context. 


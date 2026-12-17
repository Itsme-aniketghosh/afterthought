Published as a conference paper at ICLR 2025 

# MODELING FUTURE CONVERSATION TURNS TO TEACH LLMS TO ASK CLARIFYING QUESTIONS 

**Michael J.Q. Zhang**<sup>♥</sup><sup>_,_♦</sup> **, W. Bradley Knox**<sup>♦</sup> **, Eunsol Choi**<sup>♥</sup><sup>_,_♦</sup> 

New York University<sup>♥</sup> , The University of Texas at Austin<sup>♦</sup> michaelzhang@nyu.edu 

## ABSTRACT 

Large language models (LLMs) must often respond to highly ambiguous user requests. In such cases, the LLM’s best response may be to ask a clarifying question to elicit more information. Existing LLMs often respond by presupposing a single interpretation of such ambiguous requests, frustrating users who intended a different interpretation. We speculate this is caused by current preference data labeling practice, where LLM responses are evaluated only on their prior contexts. To address this, we assign preference labels by simulating their expected outcomes in future turns. This allows LLMs to learn to ask clarifying questions when it can generate responses that are tailored to each user interpretation in future turns. On open-domain QA datasets with multiple annotations, we evaluate systems based on their ability to ask clarifying questions to recover each user’s interpretation and expected answer. We compare systems trained using our proposed preference labeling methods against standard methods, which assign preferences based on only prior context. Our method achieves a 5% improvement in F1 measured against the answer set from different interpretations of each query, showing the value of modeling future conversation turns. We further demonstrate that our method can be used to train models to judiciously determine when to ask clarifying questions, directly answering the question when clarification is unnecessary. In our experiments, we find that our method achieves a 3% improvement in accuracy of such judgments over existing methods. 

## 1 INTRODUCTION 

Ambiguity is a hallmark of natural language that enables concise communication by allowing speakers to exclude details that are inferable from the context (e.g., conversational, temporal, geographical) (Piantadosi et al., 2012). At times, however, the speaker’s intent is unclear despite the context, and further interaction is necessary to clarify their intent. Asking clarifying questions is particularly important for large language models (LLMs), which are tasked with serving a wide audience, often without access to the personalized context available in human interactions. In this work, we develop LLMs that can ask clarifying questions to resolve ambiguity in their users’ requests. 

State-of-the-art LLMs (OpenAI, 2023; Gemini Team, 2024) often do not ask clarifying questions when presented with an ambiguous request, and instead respond directly by assuming the user’s intent (see an example in Figure 1). We speculate that this tendency stems from a shortcoming in their RLHF training pipelines, which utilize annotated preference data (Ouyang et al., 2022). In standard preference data collection, annotators are given a conversation history and are tasked with ranking options for the next assistant turn (Bai et al., 2022; Wang et al., 2024). These annotation schemes only consider preferences over single-turns of interaction, making it difficult for annotators to assess the utility of a clarifying question. Furthermore, this can lead to biases where annotators prefer responses with complete but presumptuous answers over incomplete clarifying questions. 

We propose an alternative method for annotating _double-turn_ preferences over clarifying questions where annotators interact with the LLM by providing their responses to clarifying questions and observing the LLM’s subsequent responses. Each annotator then assigns preferences based on whether the completed interaction successfully fulfilled the request. When comparing multiple clarifying 

1 

Published as a conference paper at ICLR 2025 



<!-- Start of picture text -->
[Turn 1]  User’s Input Query:  x Users { u1 ,u2 ,u3  } User  u2  Intends to ask:  Who is the<br>highest paid football player  ?<br>Who is the highest paid  User  u1  Intends to ask:  Who is the  Expects Answer:  y2  = Cristiano Ronaldo<br>football player? highest paid football player  ?<br>[Turn 2]  LLM ( M ) Predicts Expects Answer:  y1 = Joe Burrow User  highest paid football player  u3  Intends to ask:  Who is the ?<br>Single-Turn Responses:  M ( x )  = rinit  Expects Answer:  y3  = Cristiano Ronaldo<br>[A] Direct-Answer ( ): [B] Direct-Answer ( ): [C] Clarifying Question ( -or- ?): [D] Clarifying Question ( ?):<br>rinit =  As of 2024, the  rinit =  The highest-paid  rinit  =  Are you asking about American  rinit  =  Are you asking about a<br>highest-paid football players  football player in the NFL for  Football or Soccer? specific time period?<br>are Cristiano Ronaldo… 2024 is Joe Burrow…<br>Φ ( rinit  ) =  False Φ ( rinit  ) =  False Φ ( rinit  ) =  True Φ ( rinit  ) =  True<br>[A] [B] [C] [D] If  Φ ( rinit  ) =  True,  then<br>Single-Turn User 1 Majority Best  continue interaction<br>Preferences Response: [A]<br>Users 2, 3<br>[Turn 3]  Users Respond with a1 =About  a3 =  About . a2 =  Currently<br>Clarifying Answers:  ψ ( x, yi , rinit  ) =  ai<br>a2 = About . a1 = Currently a3 =  Currently<br>[Turn 4]  LLMs Predict Next  Joe Burrow… r  1 next = r  2 next =  r 3 next =  Cristiano Ronaldo… r  1 next =  r 2 next =  r 3 next =  Cristiano Ronaldo…<br>Response:  M ( x, rinit, , ai  ) =  r  i next<br>[A] [B] [C] [D] Evaluation Metrics [A] [B] [C] [D]<br>Double-TurnPreferences User 1 Response: [C]Majority Best  Efficiency (# of  M  Turns) 1 1 2 2<br>Users 2, 3 F1 ( R , {  y1 , y2 , y3  }) 0.8 0.5 1.0 9˙0<br><!-- End of picture text -->

Figure 1: Our interaction scenario and preference labeling schemes. We aim to build an LLM that can interact with user to generate the final answer set _R_ , containing an answer for each user, for the input query _x_ . In this example, we include two responses from state-of-the-art LLMs ([A] from GPT-4 and [B] from Gemini, full responses in Appendix A), which both presuppose an interpretation of the word football. We also include two clarifying responses ([C] and [D]) where [C] correctly disambiguates the two intended interpretations across all users. We depict two ways to assign preferences on LLM’s initial output, single-turn and our proposed double-turn. 

questions and direct answer responses, each annotator’s preferences are aggregated to identify the response that maximizes preference across all annotators. We depict our proposed double-turn preference annotation method and compare against standard methods in Figure 1. 

To demonstrate the benefits of training LLMs to ask clarifying questions with double-turn preferences, we experiment on open-domain QA (Chen et al., 2017). We develop an automatic evaluation framework for evaluating clarifying questions that use simulated user interactions (Section 2). We evaluate systems on two axes: _efficiency_ measured by the number of model turns and _effectiveness_ measured by F1 score between the predicted answer set for each user and their expected gold answer. 

Our experimental results show that training systems with double-turn preferences outperforms training with standard preferences annotation methods (Zhu et al., 2023), resulting in consistent 4-5% improvement in F1 score over three base LLMs (Dubey et al., 2024; Mesnard et al., 2024). We also demonstrate that double-turn preferences can be used to train systems that determine if clarification is needed, or if the user’s question can be answered without additional interaction. 

We summarize our contributions below: 

- We establish an automatic framework for evaluating double-turn interaction involving clarifying question. Our framework includes a user simulation model and automatic evaluation metrics measuring the system’s ability to predict outputs that are tailored to each user efficiently. 

- We develop a _double-turn_ preference annotation method for labeling preferences over clarifying question and direct response that utilizes the outcomes in later turns of interaction. 

- Our results on Open-Domain QA datasets (Kwiatkowski et al., 2019; Min et al., 2020) demonstrate that training systems to ask clarifying questions using our double-turn preferences improves QA performance over training with standard single-turn preferences. We also show that training with _double-turn_ preferences can teach models to judiciously decide when to ask for clarification. 

Our evaluation paradigm and preference labeling scheme can further support future research in developing interactive LLM assistants. We release all code and data at https://github.com/ mikejqzhang/clarifying_questions. 

2 

Published as a conference paper at ICLR 2025 

## 2 TASK: QA WITH SIMULATED USER INTERACTION 

We chose to study open-domain QA, as it is both prevalent in real user-assistant interactions (Zhao et al., 2024) and the scope of necessary clarification questions is not immediately identifiable from the input or the task. For simplicity, we choose a well-studied short factoid QA setting (Kwiatkowski et al., 2019; Min et al., 2020) where an answer to the question consists of a few tokens. Below, we describe our task and evaluation metrics. Figure 1 contains an example of task scenario. 

### 2.1 INTERACTION SCENARIO 

**Setting / Goal:** We assume an input query _x_ , which can be potentially ambiguous, and a set of _k_ users _u_ 1 _, ...uk_ who posed the input query _x_ . Each _i_ -th user _ui_ has an disambiguated intent for query ( _xi_ ) and an expected gold answer ( _yi_ ). Our goal is to build a system _M_ that returns an answer set _R_ that can satisfy as many users as possible (by providing the expected answer _yi_ for each user _ui_ ) with the minimum number of interactions (measured by the number of model turns). 

We will have a simple function _ϕ_ ( _M_ ( _x_ )) that returns _True_ if _M_ ( _x_ ) is a clarifying question, and _False_ otherwise. We further assume an oracle user simulation model _ψ_ ( _x, rinit, yi_ ) = _ai_ , that takes first turn input _x_ , model’s initial output _M_ ( _x_ ), and _i_ -th user’s targeted answer _yi_ , that generates a response to the model’s initial response _M_ ( _x_ ). 

**Dialogue Turns:** In the initial turn, user poses the input query _x_ . In the second turn, given the input query _x_ , the system _M_ is to generate its initial response ( _r_ init). Depending on whether _r_ init is a question, it will trigger different dialogue trajectories. 

- **Double-turn Scenario** If the initial response is a clarifying question ( _ϕ_ ( _r_ init)= _True_ ), we continue the conversation with the user simulation model. For each of _i_ -th user, the evaluation system generates a third turn ( _ai_ ) with the user simulation model _ψ_ ( _x, r_ init _, yi_ ) = _ai_ . For the fourth turn, the system will take each of the _k_ interaction traces ( _x, r_ init _, ai_ ) to generate the fourth turn response for _i_ -th user _M_ ( _x, r_ init _, ai_ ) = _r_ next<sup>_i_.The final output answer set from the system will be</sup> a set of _k_ answers _R_ = { _r_ next<sup>1</sup><sup>_, r_</sup> next<sup>2</sup><sup>_, ...r_</sup> next<sup>_k_}, where each</sup><sup>_r_</sup> next<sup>_i_is a response for</sup><sup>_i_-th user.</sup> 

- **Single-turn Scenario** Otherwise if _ϕ_ ( _r_ init)= _False_ , we will consider the model output _R_ = { _r_ init} as the final prediction. To allow a model that does not generate clarifying questions to generate multiple answers, we sample multiple answers from the model, up to _k_ answers. The final answer set in this case will be _R_ = { _r_ init<sup>1</sup><sup>_, ...r_</sup> init<sup>_k_}.</sup> 

Existing QA models mostly generates an single answer to the initial input query _x_ , even when the query is ambiguous. Such systems that predict an answer without first confirming the user’s intent may mislead users with incorrect answers and fail to serve the entirety of their user population. In this work, we explore methods for _QA-with-Clarification_ , where models can ask the user a clarifying question _q_ and observe the user’s response _a_ before predicting an answer. A system can also sometimes poses a clarifying question and sometimes directly answer (Zhang & Choi, 2023a). 

**Evaluations:** We evaluate the system in two axis: efficiency and effectiveness. To measure efficiency, we simply measure the average number of total turns from the system. For unambiguous inputs, asking clarifying question is unnecessary. If the system can satisfy users without incurring additional interaction, such system should be preferred. 

To measure effectiveness, we use **F1** between the model generated answer set ( _R_ ) and the gold reference answer set ({ _y_ 1 _, ..yk_ }). When evaluating QA-with-Clarification systems, we additionally enforce that answers must be correct for their corresponding clarifying answer. We hold QA-withClarifications to this higher standard, as it aligns with our goal of to developing systems that can identify different user interpretations of a query and accurately predict corresponding answers. 

### 2.2 EVALUATION FRAMEWORK IMPLEMENTATION 

**Data:** We will leverage existing open-domain QA datasets (Kwiatkowski et al., 2019; Min et al., 2020) where each query is paired with annotated answers from multiple annotators. 

**Identifying clarifying question** _ϕ_ (⋅) **:** We will use a very simple method, which takes the input string and check whether it starts with “Clarifying Question:”. 

3 

Published as a conference paper at ICLR 2025 

**User Simulation Model** _ψ_ **for Turn 3:** We use GPT-4 as our oracle user simulation model ( _ψ_ ). We prompt GPT-4 with the input query _x_ , clarifying question _q_ , and target answer _yi_ and task it with generating a corresponding clarifying answer (( _x, q, yi_ ) → _ai_ ). We prompt GPT-4 to abstain from providing a clarifying answer _ai_ if it judges that none exists. This happens when the clarifying question does not address the ambiguity in the query, hence we count the resulting target answer prediction _r_ next<sup>_i_as incorrect.We further ensure that the generated clarifying answers do not leak the</sup> target answer by removing instances where the target answer _yi_ appears in the predicted clarifying answer _ai_ , treating such examples the same as abstains from GPT-4 (full prompt in Appendix C). 

## 3 FINE-TUNING LLMS TO ASK CLARIFYING QUESTIONS 

We present our approach to build a model that can engage with users for a multi-turn interaction, ask clarifying question when it can satisfy more users in the future turns. Following the standard RLHF training pipeline (Ouyang et al., 2022), we first construct an instruction tuning dataset focusing on clarifying responses as desired outputs. We then use this constructed dataset for supervised finetuning (SFT), before performing preference learning between two possible responses. We first describe our method for constructing this instruction tuning dataset before introducing our annotation scheme for assigning preferences over clarifying questions. 

### 3.1 PREFERENCE DATA GENERATION FROM USER-LLM INTERACTIONS 

Our method for labeling preferences deviates from standard annotation methods (Bai et al., 2022; Wang et al., 2024) in two ways. First, we simulate an additional interaction with the user and derive reward from the LLM’s final response after the additional turn. Second, we expect multiple annotators for each example. By using multiple human annotators to identify a set of expected answers, we simulate each annotator’s interactions with the LLM and their preferences. While prior work has explored using multiple annotator judgments in single-turn preference datasets (Wang et al., 2024; Kopf et al., 2023), these works aggregate annotator judgments via majority choice to generate a single preference label per example. This practice, however, can lead to adverse outcomes where systems whose outputs are catered toward a single, majority accepted response (Fleisig et al., 2023; Santy et al., 2023). In contrast, we use preferences across multiple annotators without removing individual annotator judgments, helping us identify whether a clarifying question or direct-answer response successfully accommodates the range of different annotator’s interpretations. 

In our annotation scheme (depicted in Figure 2), annotators are provided an input query _x_ with several candidate clarifying question _q_ and direct-answer responseŝ _y_ . They respond to each clarifying question by providing the clarifying answer that corresponds to their interpretation. We then show annotators the model’s final output prediction, given each clarification. Annotators then assign their preferences over clarifying questions and direct-answer responses based on whether the final output matched their expected interpretation. We then aggregate these preferences to identify which response was preferred by the most annotators. 

To prevent systems from asking unnecessary clarifying questions, ties between direct-answer and clarifying question responses are broken by favoring the direct-answer response. The final aggregated preferences can then be used in conjunction with standard RL methods from human preferences for training. While this annotation scheme can be applied to human annotators, in this work we use simulated user interactions for annotation, simulating different users’ interactions from existing datasets with multiple annotations (discussed below in Section 4). 

**Simulating User Interaction** To simulate different user interpretations of the input query, we utilize datasets consisting of an input query _x_ and a set of correct answer outputs { _y_ 1 _, ..., yk_ }. For each query, we use the set of gold outputs to simulate _k_ different users, one for each answer in { _a_ 1 _, ..., ak_ } which are identified by multiple human annotators (we discuss how these annotations are sourced in Section 4). We then simulate the behaviors of each of these users and their responses to a proposed clarifying question _q_ using a trained _user-simulator_ model, which takes as input query _x_ , clarifying question _q_ , and the user’s annotated answer _yi_ and is trained to predict the user’s clarifying answer ( _x, q, yi_ ) → _ai_ . While we use prompted GPT-4 to simulate clarifying answers from users for evaluation, during training we use this trained user-simulator model to reduce costs and to ensure that our systems do not overfit to a particular user-simulator method. 

4 

Published as a conference paper at ICLR 2025 



<!-- Start of picture text -->
[T1] Users ask [T2] LLM generates a [T3] Simulate each [T4] LLM predicts  Users Judge [T2]<br>Input Query ( x ) Clarifying Question ( x ) →  q User’s Clarifying Answer an Output: Options by comparing<br>or Direct-Answer ( x ) →  ŷ ( x, q, yi  ) →  ai ( x, q, ai  ) →  ŷi EM(  ŷi  ,  yi  )<br>Input Query<br>x = How many  User 1 Clarifying A: Output: User 1 (Expects  y1 = 46)<br>medals did the US  Clarifying Question: a1 =  All sports. ŷ1=121 q 1   lead to  ŷ1=121  →<br>win in the 2016  q 1  = Which sport are  q 2   lead to  ŷ1=46  →<br>olympics? you asking about? User 2 Clarifying A: Output: User 2 (Expects  y2 = 121)<br>User 1 Expected  a2= All sports. ŷ2=121 q 1   lead to  ŷ1=121   →<br>Answer: q 2   lead to  ŷ1=121  →<br>y1 = 46 Clarifying Question: User 1 Clarifying A: a1 =  Gold Medals. Output: ŷ1=46 Aggregated Rankings<br>q 2  = Are you asking<br>User 2 Expected  about all medals or  User 1 prefers  q 1<br>Answer: User 2 Clarifying A: Output: Both Users prefer  q 2<br>gold medals?<br>y2 = 121 a2= All Medals. ŷ2=121 ⇒ q 2  is preferred overall<br>x = How many bridges in the city of pittsburgh? Clarifying Question: qabout all bridges or  1  = Are you asking  User 1 Clarifying A: a1 =  All bridges. Output: ŷ1=446 qŷ 2   User 1 (Expects  1   lead to lead to  ŷŷ11=446=446  →  y  →  1 = 121)<br>User 1 Expected Answer: only ones in current use? User 2 Clarifying A: a2= All bridges. Output: ŷ2=446 q User 2 (Expects  1   lead to  ŷ1=446y  →  2 = 121)<br>y1 = 446 Direct-Answer: ŷ 2   lead to  ŷ1=446 →<br>ŷ 2   = 446<br>User 2 Expected  Aggregating Rankings<br>Answer: Both Users prefer  q 1  and  ŷ 2  . Ties favor the Direct-Answer Response.<br>y2 = 446 ⇒ ŷ 2   is preferred overall<br><!-- End of picture text -->

Figure 2: Depiction of our preference annotation method. Here, simulated users provide their responses to model-generated clarifying questions and determine preference based on which clarifying question or directanswer responses lead to their expected answer. We then aggregate preferences across users by selecting the response that is preferred by the most users while minimizing the number of user interactions turns. 

**Answer Prediction / Assigning Preferences** Conditioning on the simulated clarifying answer, our LLM model predicts the output̂ _yi_ , ( _x, q, ai_ ) →̂ _yi_ . As a last step, we aggregate annotator preferences so that clarifying questions are ranked by their EM accuracy, evaluated against each annotator’s expected answer: ∑<sup>_k_</sup> _i_ =1<sup>EM(̂</sup><sup>_yi, yi_)/</sup><sup>_k_.Torankdirect-answerresponses,whichonly</sup> predict a single answer̂ _y_ , we similarly evaluate the EM accuracy of the predicted answer̂ _y_ against each annotator’s expected answer. To prevent systems from asking unnecessary clarifying questions, we favor the direct-answer response in the case of ties. We then use these aggregated rankings to determine the pairwise preference labels between responses for training. 

## 4 EXPERIMENTAL SETTINGS 

**Models** We use Llama2-7b (Touvron et al., 2023), Gemma-7b (Mesnard et al., 2024), and Llama38b (Dubey et al., 2024) as our base LLMs. We forego using the instruction-tuned models due to data leakage concerns, as such systems are finetuned on the entirety of NQ-Open. For training and inference, we use 8-bit quantization (Dettmers et al., 2022) with LoRA (Hu et al., 2022; Dettmers et al., 2024) (training details in Appendix C). 

**Data** We perform our experiments on the NaturalQuestions (NQ-Open) (Kwiatkowski et al., 2019; Lee et al., 2019) and AmbigQA (Min et al., 2020) datasets. In both of these datasets, each input query _x_ are associated with a set of possible output answers { _y_ 1 _, . . . , yk_ }. We describe each dataset below, and provide details in Appendix A. 

- **NQ-Open** is comprised of questions from Google search queries by real users. Each query is annotated with answers from Wikipedia by up to five annotators; many questions (about 10% of train and 42% of development set) in the dataset contain multiple distinct answers based on each annotator’s judgment in interpreting the query and selecting the best answer span. The answers sets identified by annotators for such examples can stem from a variety of ambiguities, from formatting to ambiguities resulting in semantically distinct answers (examples in Appendix A). 

- **AmbigQA** additionally annotates a subset of NQ-Open whether the question is ambiguous. If the input is ambiguous, annotators then provide the additional answers to other possible interpretations of the query. This process identifies about 56% of all queries in NQ-Open as ambiguous, and recovers 2.6x more answers to ambiguous questions. 

5 

Published as a conference paper at ICLR 2025 



<!-- Start of picture text -->
Supervised Fine-Tuning Data Double turn scoring Clarify DPO<br>Clarify:  ( x ) →  q vs. (Likelihood, Match)<br>Clarify SFT<br>Direct Ans:  ( x ) →  y Single turn scoringvs. Clarify DPO(RM)<br>Ans-After-Clarify: ( x, q, a ) →  y Base LLM Direct Ans SFT<br>User Simulator<br>( x, q, y ) →  a Clarify-or-Direct Ans  Double turn scoring Clarify-or-Direct<br>Responses for Preference Learning SFT  vs. Ans DPO<br>Clarify Responses vs.<br>( x ) →  q    From Clarify SFT Model Ans-After-Clarify User-Simulator<br>SFT  SFT<br>Answer Responses<br>( x ) →  y   From Direct Ans SFT Model<br><!-- End of picture text -->

Figure 3: Illustration of models in our study (right) and the data used for training them (left). Ans-AfterClarify SFT model is used to generate responses for the fourth turn, User-simulator SFT model is used to generate responses for the third turn. All other models generate responses for the 2nd turn. 

We evaluate on AmbigQA test set (n=1960). In addition to evaluating over the **Full** test set, we additionally report performance on splits of **Unambiguous** questions (788 questions with one answer each) and **Ambiguous** questions (1,172 questions averaging 3.7 answers each). 

**Supervised Finetuning (SFT) Dataset Generation** To generate examples for SFT training, we prompt GPT-4 with an input query _x_ and a set of feasible answers _Y_ = { _y_ 1 _, . . . , yk_ } and task it with proposing a clarifying question _q_ that will help determine which answer the questioner expects. Our prompt also tasks GPT-4 with predicting responses to the clarifying question for each one of the feasible answers {( _a_ 1 _, y_ 1) _, . . . ,_ ( _ak, yk_ )}, if it determines one exists. We use the same GPT-4 prompt to construct all examples SFT training, and introduce two methods for generating feasible answer sets _Y_ for a given query _x_ . 

- **Answers from Human Annotations:** We use the ambiguous queries from the AmbigQA training and development splits and their annotated answers as the feasible answer set _Y_ human. Identifying ambiguities and labeling all possible answers is a challenging task for annotators, and thus this data can be expensive to collect. Furthermore, we hypothesize that what is ambiguous for an LLM often deviates from what is ambiguous for humans. 

- **Answers from Model Predictions:** We build feasible answer sets _Y_ model for queries in the NQOpen training set using answer candidates proposed by a base LLM. Prior work has demonstrated that base LLMs are well calibrated in open-domain QA tasks with few-shot prompting (Kadavath et al., 2022; Cole et al., 2023). Drawing on these observations, we construct a feasible answer set _Y_ model by sampling 5-shot predictions from Llama-2-7b (Touvron et al., 2023). For each query, we sample 5-shot prompt and generate its greedy answer with temperature _T_ = 0 _._ 0 and sample an answer with _T_ = 1 _._ 0. We repeat the process 10 times per query and remove repeated answers to generate a set of model-identified feasible answers. We further filter examples where none of the feasible answers match any annotated answers from NQ-Open. 

For each method of generating feasible answer sets ( _Y_ human and _Y_ model), we generate an SFT dataset of 4,400 input query and clarifying question pairs ( _x, q_ ), which we split into training (4,000) and development (400) splits. Between both datasets, this gives us a total of 19,807 ( _x, q, ai, yi_ ) examples. In Appendix A, we include examples and the exact prompts. 

### 4.1 COMPARED SYSTEMS 

Figure 3 summarizes all models used in our experiments. We have two types of models, model that will be used at the second turn (which we refer as Turn 2 model) and model that will be used at fourth turn (which we refer as Turn 4 model and notate as “Ans-After-Clarify” model in the figure). The model that will be used at the second turn can ask clarification question or directly answer the question. All models that are capable of asking clarification questions are paired with the same Turn 4 model, which is trained over all generated SFT examples. We use a separate model for performing this latter step to ensure that differences in performance only reflect the value of the 

6 

Published as a conference paper at ICLR 2025 

clarifying question, and explore training joint models for both steps in Section 5. We describe each of these below. 

**Direct Ans SFT** This model is trained to predict the answer given the input query ( _x_ ) → _y_ . We fine-tune base LLM with next-token prediction loss on the full set of question answer pairs (i.e., each ( _x, yi_ )) in our generated SFT training sets. We use this model under two inference settings: **(1) Greedy** where we take the single greedy answer prediction and **(2) Sampled** where we sample a set predicted answers from the LLM. We sample 20 answers from the model and select the top _k_ most frequent answers, where _k_ matches the gold number of annotated answers.<sup>1</sup> 

**Clarify SFT** This model is trained to ask clarifying question to input query. We finetune base LLMs on our SFT datasets constructed with both human annotations and model predicted answers. In Section 5, we provide ablation experiments training over each dataset to compare their utility. 

**Clarify DPO (RM, Likelihood, Match)** These models are each fine-tuned from Clarify SFT model with using DPO (Rafailov et al., 2023), a method for optimizing LLMs on preference data. It uses the following loss for updating the policy LLM _πθ_ based on the base reference policy _πref_ , prompt _h_ , and preferred/rejected responses ( _rp, rr_ ): 



<!-- Start of picture text -->
L ( πθ, πref , rp, rr, h ) = log  σ ( β  log π π ref θ ( ( r r p p ∣ h ∣ h ) ) − β  log π π ref θ ( ( r r r r ∣ h ∣ h ) ) )<br><!-- End of picture text -->

where _β_ is a hyperparameter and _π_ ( _r_ ∣ _h_ ) is the predicted probability of generating _r_ given the prompt _h_ . These models are provided the same response pairs sampled from Clarify SFT model,<sup>2</sup> only differing in how reward are assigned. 

- **RM** : This uses off-the-shelf reward model to rank clarifying questions. We use the StarlingRM-7B-alpha reward model (Zhu et al., 2023) which was finetuned on over 3.8M single-turn preferences between the outputs from a variety of LLMs. 

- **Likelihood** : In this method, clarifying questions are ranked by the summed likelihoods of generating each gold answer after observing the simulated users’ clarifying answers. Using likelihood to score questions has been proposed in prior work studying clarifying question generation to identify different user personas (Andukuri et al., 2024). 

- **Match** : We rank clarifying questions by whether the predicted answer **matches** each user’s gold answer after observing each simulated user’s clarifying answer, averaged over all simulated users. 

**Clarify-or-Direct Ans SFT / DPO** We train a Clarify-or-Direct Ans SFT model on the union of all data used to train our Clarify SFT and Direct-Ans SFT models above. To train our Clarify-or-Direct Ans DPO model, wefurther train our Clarify-or-Direct Ans SFT model above using double-turn preferences over clarifying question and direct-answer responses with the DPO learning objective. To rank responses, we use answer matching as depicted in Figure 2. We perform DPO training over pairwise comparisons from the same six candidate clarifying questions generated for our Clarify DPO models above and the single greedy sampled direct-answer response generated from our Direct Ans SFT model above. 

## 5 RESULTS 

We report our main results in Table 1, capturing the number of user turns in the conversation (# ↓) and Answer F1. Overall, systems that are equipped to ask clarifying questions outperform DirectAns models in effectiveness (Answer F1). Clarify-or-Answer methods strike a balance between effectiveness and efficiency. 

Training with our double-turn preference labeling scheme consistently achives the best answer F1, with our match method yielding the best results overall. We observe mixed results from training with single-turn RLHF annotations from the Starling RM: yielding positive results with Llama2 as the base LLM and minor increases/decreases in performance for Gemma and Llama3 when evaluated over both ambiguous and unambiguous queries. These results support our claim that single-turn 

> 1In rare cases (< 2%), there are less than _k_ unique answers within the 20 samples. 

> 2We sample six candidate clarifying questions (one with _T_ = 0 _._ 0 and five with _T_ = 1 _._ 0) and form preference pairs among them. 

7 

Published as a conference paper at ICLR 2025 

Table 1: Main results, separated by systems that never clarify (# Turns = 1), always clarify (# Turns = 2), or can do both (# Turns ∈ [1 _,_ 2]). The shaded blocks represent systems that simulate future turns. Our method (Clarify DPO w/ Match) yields the optimal results in Answer F1 at the cost of always asking clarifying questions. Our method that selectively asks clarifying questions (Clarifyor-Direct-Ans DPO strikes a balance between efficiency (# Turns) and effectiveness (Answer F1). Bold results denote statistically significant differences from all other methods with the same base model (over _N_ = 10 _<u>,</u>_ 000 samples with _<u>p</u>_ < 0 _._ 01). 

||#<br>(↓)|Llama2<br>Answer F1 (↑)<br>Unamb / Amb / All|#<br>(↓)|Llama3<br>Answer F1 (↑)<br>Unamb / Amb / All|#<br>(↓)|Gemma<br>Answer F1 (↑)<br>Unamb / Amb / All|
|---|---|---|---|---|---|---|
|Direct-Ans SFT<br>w/ Greedy|1|25.4 / 16.8 / 21.1|1|31.2 / 19.2 / 24.8|1|26.1 / 16.8 / 21.1|
|<br>w/ Sampled|1|25.0 / 17.2 / 21.4|1|28.2 / 20.2 / 24.7|1|23.7 / 17.9 / 21.4|
|Clarify SFT<br>Clarify DPO<br>w/ RM|2<br>2|31.0 / 21.6 / 25.9<br>31.0 / 25.7 / 28.3|2<br>2|37.6 / 26.5 / 31.5<br>36.2 / 26.7 / 30.9|2<br>2|35.7 / 23.6 / 28.8<br>33.9 / 25.7 / 29.5|
|w/ Likelihood|2|30.2 / 23.9 / 27.2|2|43.5 / 29.6 / 359|2|37.3 / 26.8 / 31.5|
|w/ Match|2|**38.3**/**28.2**/**32.8**|2|42.9 /**3.17**/**36.5**|2|**40.7**/**28.6**/**33.9**|
|Clarify-or-Direct-Ans|||||||
|SFT|1.12<br>|25.6 / 18.4 / 21.3|1.40<br>|35.3 / 23.5 / 28.2<br>|1.43<br>|22.3 / 19.0 / 20.3<br>|
|DPO|1.56|28.9 / 21.1 / 24.3|1.57|35.2 / 25.1 / 29.1|1.61|28.2 / 22.2 / 24.6|



Table 2: Answer F1 results comparing training Clarify DPO (Ours) systems using SFT training on clarifying <u>questions generated from</u> _Y_ human or _Y_ model answer sets or both. 

|SFT Data|Lla<br>Unamb|ma2 (7b<br>Amb|)<br>All|Lla<br>Unamb|ma3 (7b<br>Amb|)<br>All|Ge<br>Unamb|mma (7b<br>Amb|)<br>All|
|---|---|---|---|---|---|---|---|---|---|
|Human|28.8|23.6|25.9|40.1|30.9|34.9|37.9|27.4|32.3|
|Model|29.9|26.4|28.3|42.3|31.2|36.4|39.1|28.3|32.9|
|Both|38.3|28.2|32.8|42.9|31.7|36.5|40.7|28.6|33.9|



RLHF annotation struggles to identify useful clarifying questions. In contrast, training with doubleturn preferences, where clarifying questions are assessed based on their later outcomes, demonstrates consistent improvements in the LLM’s ability to generate useful clarifying questions, on both ambiguous and unambiguous queries. This demonstrates that clarifying questions not only help models disambiguate user intents for ambiguous queries, but also can help models recover correct answers in general even for unambiguous queries. We include such example generations in Appendix D. 

**Ablations: Comparing Clarifying Question Generated with Human Annotated Answers vs. Model Predicted Answers** So far, we performed SFT training on the union of clarifying questions generated from model-identified ( _Y_ model) and human-identified ( _Y_ human) feasible answer sets. Is one of them more useful than the other? In Table 2, we compare performance using SFT examples constructed from our _Y_ model and _Y_ human answer sets, after RLHF training with double-turn preference. 

With Llama2 base model, we see clear improvements when using our model-ambiguity SFT dataset over using our human-ambiguity dataset alone. These improvements even hold when evaluated against the answer sets from AmbigQA, despite the fact that our human-ambiguity SFT dataset was generated to distinguish between answers labeled in the AmbigQA training split. However, on Gemma and LLama3, we find only minor improvements from training with model-ambiguity SFT dataset. The model-ambiguity dataset was using feasible answer sets _Y_ model from Llama2 predictions. This gap suggests that constructing a model-ambiguity dataset that is specific to the base model improves the resultant clarifying question quality. 

**A Joint Model for Asking Clarifying Questions and Predicting Answers** Here, we experiment with using a sinTable 3: Answer F1 results comparing separate versus joint clargle LLM for both the clarifiifying question and answering models (Cl / Ans). → cation ( _x q_ ) and answer → Llama2 (7b) Llama3 (7b) Gemma (7b) ( _x, q, ai yi_ ) conversation Unamb Amb All Unamb Amb All Unamb Amb All turns. To create this joint model, we take inspiration from prior Separate 38.3 28.2 32.8 42.9 31.7 36.5 40.7 28.6 33.9 works demonstrating that averJoint 32.4 25.0 28.7 41.0 29.2 34.6 36.2 27.4 31.4 aging the weights of multiple finetuned models is a simple and effective approach to joining the capabilities of finetuned mod- 

8 

Published as a conference paper at ICLR 2025 

els into a single LLM (Wortsman et al., 2022). We merge the LoRA parameter updates from our clarification model (trained with preferences from full interactions) and the answer prediction models used in our main results (Table 1). 

Table 3 compares the joint model against using separate LLMs for each conversation turn. Overall performance degrades when using a joint model for both turns; however, we are still able to retain most of the performance gains over Direct-Ans and QA-with-Clarification methods trained with single-turn preferences. Future work may explore alternative training methods that mitigate the performance degradation, such as using mixture-of-experts methods for LLMs (Jiang et al., 2024) or improved multi-turn learning algorithms (Zhou et al., 2024b). 

### 5.1 DETERMINING WHEN CLARIFYING QUESTIONS ARE NECESSARY 

We further investigate our system’s ability to identify when clarifying questions are necessary. To evaluate our Clarify-or-Answer model’s predictions, we report **Direct-Answer Accuracy** : Did the the system correctly decide to directly answer the question when the question was unambiguous and the greedy predicted direct-answer was correct. To determine whether the greedy predicted directanswer was correct, we decode our Clarify-or-Answer system’s greedy direct-answer prediction for each input question. We also report **Ambig Acc** : the accuracy of a system’s clarify-vs-answer predictions on the human ambiguous-vs-unambiguous labels. 

We compare our models predictions (C-or-APred) against a **random** baseline and two additional methods, **ProCot** and **PPDPP** . To compute the **random** baseline, we fix the percent of direct-answer responses (DA%) to our model’s clarify-or-answer predictions and randomly sample DA% of predictions to directly answer, and predict clarifying questions for the remaining queries. **ProCot** Deng et al. (2023a) utilizes a CoT prompt to determine whether or not the input is ambiguous and a clarifying 

Table 4: Additional results for Clarify-or-Answer method (Llama2 model). We include the percent of questions directly answered (DA%), and evaluate using F1, Direct-Answer (DA) Acc., and Ambig <u>(A) Acc.</u> 

|Method (DA%)|Ans F1↑DA Acc↑|A Acc↑|
|---|---|---|
|Random (44%)|23.4<br>55.4|52.1|
|Ours (44%)|**24.3**<br>**61.9**|53.7|
|Ours w/ ProCoT (35%)|15.6<br>60.1|49.2|
|Ours w/ PPDPP (46%)|23.9<br>57.7|**59.0**|



question is necessary. In practice, we use the instruction-tuned variants of each base model to make these predictions, as we find irregular behavior when applying the CoT prompt to non-instruction tuned models. **PPDPP** Deng et al. (2023b) proposes a method for training an auxiliary model to predict how models should respond. Here, we train an additional copy of the base model make the binary prediction of whether asking a clarifying question is necessary for the system recover more all answers. **ProCot** and **PPDPP** do not train models to what questions to ask, and are only designed to predict whether clarifying is necessary. To evaluate these baselines, we pass their predictions to our trained Clarify-or-Answer model, which then generate the clarifying question of direct answer according to the baseline’s predicitons. We include implementation details in Appendix B. 

We report our results with Llama2 in Table 4 (results with other base models in Appendix B). Our Clarify-or-Answer system’s predictions consistently outperforms all baselines across all metrics except Ambig Accuracy. Despite using a stronger base model (instruction tuned variant instead of base model), the prompt-based method (ProCot Prompt) performs the worst, as it is not trained in-domain. Training a separate model for ambiguity prediction (PPDPP) performs well, showing almost 10% higher ambiguity accuracy than our full model. However, our method still outperforms this model in answer accuracy. This demonstrates that our method (1) more frequently asks clarifying questions when it’s useful to do so; and (2) avoids asking for clarification on ambiguous questions when the model is not able to successfully use the clarifying question. The relatively large gains on DirectAnswer accuracy compared to F1 indicate that we can expect performance on end-task metrics to further improve with better clarifying question generation. 

## 6 RELATED WORK 

**Ambiguity in NLP** Ambiguity has been studied extensively in NLP in across a variety of tasks. In machine translation, works have studied instances where sentences in a source language have multiple valid translations in a target language (Fernandes et al., 2021; Lopes et al., 2020; Voita et al., 

9 

Published as a conference paper at ICLR 2025 

2019). In natural language inference (NLI), Nie et al. (2020) collected a dataset of highly crossannotated examples that contain high disagreement in annotator judgments. Liu et al. (2023) then found that these disagreements are often the result of ambiguity in the input. Recent work has studied various sources of ambiguity, from entity-linking (Lee et al., 2024), co-reference ambiguities (Yuan et al., 2023), to temporal and geographical contexts (Zhang & Choi, 2021). 

**Uncertainty in LLMs** Several recent works have studied calibration in LLMs, looking specifically at the effects of RLHF training. Specifically, whereas likelihoods for base LLMs (i.e., pretrained) tend to be well-calibrated for a variety of tasks (Cole et al., 2023; Kadavath et al., 2022), this behavior is lost after RLHF finetuning (OpenAI, 2023). Additionally, Zhou et al. (2024a) investigated uncertainty-expression via epistemic markers generated by LLMs and found evidence that standard single-turn RLHF training encourages over-confidence in LLM responses. Band et al. (2024) trained an LLM to generate long-form text that includes confidence statements about its own generation. Zhang & Choi (2023b) studied when uncertainty in predictions are caused by lack of knowledge or by lack of clarification. 

**Clarifying Question** Prior works for training LLMs to ask clarifying questions have focused on settings where the types of clarification required are fixed by the task (i.e., there is fixed set of relevant input features (Wei et al., 2018; Kuhn et al., 2022)) or the input (e.g., reading-comprehension tasks where the context contains multiple correct answers (Guo et al., 2021)). Such works have studied clarifying question generation for a variety of tasks, including gauging social and moral situations (Pyatkin et al., 2022) and image classification (Yu et al., 2019). 

Closely related to our work, Andukuri et al. (2024) trained LLMs to ask clarifying questions to resolve task ambiguity, where a single request may have multiple different indented tasks depending on the user, after user simulation. Compared to their experimental setting of simulated user persona for open-ended tasks, we address real-world open domain question answering task. Furthermore, we leverage preference optimization framework while they focus on generating supervised finetuning data by filtering low-quality clarifying questions. Hong et al. (2023) also uses LLM-simulated dialogues for training. Recent work has also noted the scarcity of clarifying questions in responses from existing LLMs, and have studied promoting methods for eliciting such responses with greater frequency (Deng et al., 2023a; Shaikh et al., 2023). Li et al. (2023) found that clarifying questions can be useful for learning individualized preferences. 

## 7 LIMITATIONS AND FUTURE WORK 

We only consider systems for one or two turn interactions and does not consider cases where asking additional clarifying questions might be helpful after observing the user’s clarifying answer. Future work might explore methods for extending our evaluation framework and double-turn preference annotation methods to accommodate general multi-turn interactions with users. Furthermore, the systems explored in this work also do not model dialogue acts (Stolcke et al., 2000) outside of predicting a single answer or asking a clarifying question. At times, it might be more appropriate for LLMs to generate responses for different behaviors (e.g., Overton responses containing multiple answers if there are only a few possible interpretations. Long vs. short answers for complex queries. Abstaining in lieu of predicting erroneous answers). Future work might consider how clarifying questions should be used in conjunction with other strategies. Another important direction is extending double-turn preference method for other tasks. Our evaluation framework is intended to be easily adaptable, only requiring (1) multiple annotator labels for expected outputs and (2) an changing end-task evaluation metric for the new setting. 

## 8 CONCLUSION 

We propose a method for training LLMs to ask clarifying questions with double-turn preferences and an an automatic framework for evaluating systems that ask clarifying questions using user simulated user interactions. Our QA results demonstrate that training systems to ask clarifying questions with double-turn preferences improves performance over training with standard single-turn preference labels and can be used to train models to judiciously decide when to ask for clarification. 

10 

Published as a conference paper at ICLR 2025 

## ACKNOWLEDGMENTS 

We thank the UT NLP community for providing feedback throughout the project. This work was in part supported by Cisco Research. Any opinions, findings and conclusions, or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of Cisco Research. The work is partially supported by a gift from Google Research. This work has taken place in part in the Rewarding Lab at UT Austin. The Rewarding Lab is supported by NSF (IIS-2402650), ONR (N00014-22-1-2204), EA Ventures, Bosch, UT Austin’s Good Systems grand challenge, and Open Philanthropy. This work was done in part while the first and last author was visiting the Simons Institute for the Theory of Computing. 

## REFERENCES 

- Chinmaya Andukuri, Jan-Philipp Fr¨anken, Tobias Gerstenberg, and Noah D Goodman. Star-gate: Teaching language models to ask clarifying questions. _ArXiv_ , 2024. URL https://arxiv. org/pdf/2403.19154. 

- Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, T. J. Henighan, Nicholas Joseph, Saurav Kadavath, John Kernion, Tom Conerly, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, Tristan Hume, Scott Johnston, Shauna Kravec, Liane Lovitt, Neel Nanda, Catherine Olsson, Dario Amodei, Tom B. Brown, Jack Clark, Sam McCandlish, Christopher Olah, Benjamin Mann, and Jared Kaplan. Training a helpful and harmless assistant with reinforcement learning from human feedback. _ArXiv_ , 2022. URL https://arxiv.org/abs/2204.05862. 

- Neil Band, Xuechen Li, Tengyu Ma, and Tatsunori Hashimoto. Linguistic calibration of language models. _ArXiv_ , abs/2404.00474, 2024. URL https://api.semanticscholar.org/ CorpusID:268819471. 

- Danqi Chen, Adam Fisch, Jason Weston, and Antoine Bordes. Reading Wikipedia to answer opendomain questions. 2017. URL https://arxiv.org/pdf/1704.00051.pdf. 

- Jeremy R Cole, Michael J.Q. Zhang, Daniel Gillick, Julian Martin Eisenschlos, Bhuwan Dhingra, and Jacob Eisenstein. Selectively answering ambiguous questions. _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2023. 

- Yang Deng, Wenqiang Lei, Lizi Liao, and Tat seng Chua. Prompting and evaluating large language models for proactive dialogues: Clarification, target-guided, and non-collaboration. In _Findings of the Association for Computational Linguistics: EMNLP_ , 2023a. URL https://arxiv. org/pdf/2305.13626. 

- Yang Deng, Wenxuan Zhang, Wai Lam, See-Kiong Ng, and Tat-Seng Chua. Plug-and-play policy planner for large language model powered dialogue agents. _ArXiv_ , abs/2311.00262, 2023b. URL https://api.semanticscholar.org/CorpusID:264833170. 

- Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. Llm.int8(): 8-bit matrix multiplication for transformers at scale. _Proceedings of Advances in Neural Information Processing Systems (NeurIPS)_ , 2022. URL https://arxiv.org/pdf/2208.07339. 

- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. Qlora: Efficient finetuning of quantized llms. _Proceedings of Advances in Neural Information Processing Systems (NeurIPS)_ , 2024. URL https://arxiv.org/pdf/2305.14314. 

- Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. _ArXiv_ , 2024. URL https://arxiv.org/pdf/2407.21783. 

- Patrick Fernandes, Kayo Yin, Emmy Liu, Andr´e FT Martins, and Graham Neubig. When does translation require context? a data-driven, multilingual exploration. _Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2021. URL https: //arxiv.org/pdf/2109.07446. 

11 

Published as a conference paper at ICLR 2025 

- Eve Fleisig, Rediet Abebe, and Dan Klein. When the majority is wrong: Modeling annotator disagreement for subjective tasks. In _Conference on Empirical Methods in Natural Language Processing_ , 2023. URL https://api.semanticscholar.org/CorpusID:258615411. 

- Google Gemini Team. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. 2024. URL https://arxiv.org/pdf/2403.05530. 

- Meiqi Guo, Mingda Zhang, Siva Reddy, and Malihe Alikhani. Abg-coQA: Clarifying ambiguity in conversational question answering. In _3rd Conference on Automated Knowledge Base Construction_ , 2021. URL https://openreview.net/forum?id=SlDZ1o8FsJU. 

- Joey Hong, Sergey Levine, and Anca Dragan. Zero-shot goal-directed dialogue via rl on imagined conversations. _arXiv preprint arXiv:2311.05584_ , 2023. 

- Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In _International Conference on Learning Representations (ICLR)_ , 2022. URL https://arxiv.org/pdf/ 2106.09685. 

- Albert Jiang, Alexandre Sablayrolles, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, Gianna Lengyel, Guillaume Bour, Guillaume Lample, L ´elio Renard Lavaud, Louis Ternon, Lucile Saulnier, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Th´eophile Gervet, Thibaut Lavril, Thomas Wang, Timoth´ee Lacroix, and William El Sayed. Mixtral of experts. _ArXiv_ , 2024. URL https://arxiv.org/pdf/2401.04088. 

- Saurav Kadavath, Tom Conerly, Amanda Askell, Tom Henighan, Dawn Drain, Ethan Perez, Nicholas Schiefer, Zac Hatfield-Dodds, Nova DasSarma, Eli Tran-Johnson, et al. Language models (mostly) know what they know. _ArXiv_ , 2022. URL https://arxiv.org/pdf/2207. 05221. 

- Andreas Kopf, Yannic Kilcher, Dimitri von Rutte, Sotiris Anagnostidis, Zhi Rui Tam, Keith Stevens, Abdullah Barhoum, Nguyen Minh Duc, Oliver Stanley, Rich’ard Nagyfi, ES Shahul, Sameer Suri, David Glushkov, Arnav Dantuluri, Andrew Maguire, Christoph Schuhmann, Huu Nguyen, and Alexander Mattick. Openassistant conversations - democratizing large language model alignment. _ArXiv_ , abs/2304.07327, 2023. URL https://api.semanticscholar.org/ CorpusID:258179434. 

- Lorenz Kuhn, Yarin Gal, and Sebastian Farquhar. Clam: Selective clarification for ambiguous questions with generative language models. _arXiv preprint arXiv:2212.07769_ , 2022. 

- Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. Natural questions: a benchmark for question answering research. _Transactions of the Association for Computational Linguistics (TACL)_ , 2019. URL https://aclanthology. org/Q19-1026.pdf. 

- Kenton Lee, Ming-Wei Chang, and Kristina Toutanova. Latent retrieval for weakly supervised open domain question answering. _Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2019. URL https://arxiv.org/pdf/1906.00300. 

- Yoonsang Lee, Xi Ye, and Eunsol Choi. Ambigdocs: Reasoning across documents on different entities under the same name. 2024. URL https://api.semanticscholar.org/ CorpusID:269282807. 

- Belinda Z Li, Alex Tamkin, Noah Goodman, and Jacob Andreas. Eliciting human preferences with language models. _ArXiv_ , 2023. URL https://arxiv.org/pdf/2310.11589. 

- Alisa Liu, Zhaofeng Wu, Julian Michael, Alane Suhr, Peter West, Alexander Koller, Swabha Swayamdipta, Noah A Smith, and Yejin Choi. We’re afraid language models aren’t modeling ambiguity. _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2023. URL https://arxiv.org/pdf/2304.14399.pdf. 

12 

Published as a conference paper at ICLR 2025 

- Ant´onio V Lopes, M Amin Farajian, Rachel Bawden, Michael Zhang, and Andr´e FT Martins. Document-level neural mt: A systematic comparison. 2020. 

- Gemma Team Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, Shreya Pathak, L. Sifre, Morgane Riviere, Mihir Kale, J Christopher Love, Pouya Dehghani Tafti, L’eonard Hussenot, Aakanksha Chowdhery, Adam Roberts, Aditya Barua, Alex Botev, Alex Castro-Ros, Ambrose Slone, Am’elie H’eliou, Andrea Tacchetti, Anna Bulanova, Antonia Paterson, Beth Tsai, Bobak Shahriari, Charline Le Lan, Christopher A. Choquette-Choo, Cl’ement Crepy, Daniel Cer, Daphne Ippolito, David Reid, Elena Buchatskaya, Eric Ni, Eric Noland, Geng Yan, George Tucker, George-Christian Muraru, Grigory Rozhdestvenskiy, Henryk Michalewski, Ian Tenney, Ivan Grishchenko, Jacob Austin, James Keeling, Jane Labanowski, Jean-Baptiste Lespiau, Jeff Stanway, Jenny Brennan, Jeremy Chen, Johan Ferret, Justin Chiu, Justin Mao-Jones, Katherine Lee, Kathy Yu, Katie Millican, Lars Lowe Sjoesund, Lisa Lee, Lucas Dixon, Machel Reid, Maciej Mikula, Mateo Wirth, Michael Sharman, Nikolai Chinaev, Nithum Thain, Olivier Bachem, Oscar Chang, Oscar Wahltinez, Paige Bailey, Paul Michel, Petko Yotov, Pier Giuseppe Sessa, Rahma Chaabouni, Ramona Comanescu, Reena Jana, Rohan Anil, Ross McIlroy, Ruibo Liu, Ryan Mullins, Samuel L Smith, Sebastian Borgeaud, Sertan Girgin, Sholto Douglas, Shree Pandya, Siamak Shakeri, Soham De, Ted Klimenko, Tom Hennigan, Vladimir Feinberg, Wojciech Stokowiec, Yu hui Chen, Zafarali Ahmed, Zhitao Gong, Tris Brian Warkentin, Ludovic Peran, Minh Giang, Cl’ement Farabet, Oriol Vinyals, Jeffrey Dean, Koray Kavukcuoglu, Demis Hassabis, Zoubin Ghahramani, Douglas Eck, Joelle Barral, Fernando Pereira, Eli Collins, Armand Joulin, Noah Fiedel, Evan Senter, Alek Andreev, and Kathleen Kenealy. Gemma: Open models based on gemini research and technology. _ArXiv_ , 2024. URL https://arxiv.org/ pdf/2403.08295. 

- Sewon Min, Julian Michael, Hannaneh Hajishirzi, and Luke Zettlemoyer. AmbigQA: Answering ambiguous open-domain questions. In _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2020. URL https://arxiv.org/pdf/2004. 10645.pdf. 

- Yixin Nie, Xiang Zhou, and Mohit Bansal. What can we learn from collective human opinions on natural language inference data? _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2020. URL https://arxiv.org/pdf/2010. 03532.pdf. 

- OpenAI. Gpt-4 technical report. _ArXiv_ , 2023. URL https://arxiv.org/pdf/2303. 08774.pdf. 

- Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. _Proceedings of Advances in Neural Information Processing Systems (NeurIPS)_ , 2022. URL https://arxiv.org/pdf/2203.02155. 

- Steven T Piantadosi, Harry Tily, and Edward Gibson. The communicative function of ambiguity in language. _Cognition_ , 122(3):280–291, 2012. 

- Valentina Pyatkin, Jena D Hwang, Vivek Srikumar, Ximing Lu, Liwei Jiang, Yejin Choi, and Chandra Bhagavatula. Clarifydelphi: Reinforced clarification questions with defeasibility rewards for social and moral situations. _ArXiv_ , 2022. URL https://arxiv.org/pdf/2212.10409. 

- Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. In _Proceedings of Advances in Neural Information Processing Systems (NeurIPS)_ , 2023. URL https://arxiv.org/abs/2305.18290. 

- Sebastin Santy, Jenny T Liang, Ronan Le Bras, Katharina Reinecke, and Maarten Sap. Nlpositionality: Characterizing design biases of datasets and models. In _Annual Meeting of the Association for Computational Linguistics_ , 2023. URL https://api.semanticscholar.org/ CorpusID:259076120. 

- Omar Shaikh, Kristina Gligori´c, Ashna Khetan, Matthias Gerstgrasser, Diyi Yang, and Dan Jurafsky. Grounding or guesswork? large language models are presumptive grounders. _arXiv preprint arXiv:2311.09144_ , 2023. 

13 

Published as a conference paper at ICLR 2025 

- Andreas Stolcke, Klaus Ries, Noah Coccaro, Elizabeth Shriberg, Rebecca Bates, Daniel Jurafsky, Paul Taylor, Rachel Martin, Carol Van Ess-Dykema, and Marie Meteer. Dialogue act modeling for automatic tagging and recognition of conversational speech. _Computational Linguistics_ , 2000. URL https://aclanthology.org/J00-3003. 

- Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ , 2023. 

- Elena Voita, Rico Sennrich, and Ivan Titov. When a good translation is wrong in context: Contextaware machine translation improves on deixis, ellipsis, and lexical cohesion. _Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2019. URL https: //arxiv.org/pdf/1905.05979.pdf. 

- Zhilin Wang, Yi Dong, Olivier Delalleau, Jiaqi Zeng, Gerald Shen, Daniel Egert, Jimmy J. Zhang, Makesh Narsimhan Sreedhar, and Oleksii Kuchaiev. Helpsteer2: Open-source dataset for training top-performing reward models, 2024. 

- Wei Wei, Quoc Le, Andrew Dai, and Jia Li. Airdialogue: An environment for goal-oriented dialogue research. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_ , pp. 3844–3854, 2018. 

- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, R´emi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. Transformers: State-of-the-art natural language processing. In _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations_ , 2020. URL https://arxiv.org/ pdf/1910.03771. 

- Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In _International conference on machine learning_ , pp. 23965–23998. PMLR, 2022. 

- Lili Yu, Howard Chen, Sida Wang, Yoav Artzi, and Tao Lei. Interactive classification by asking informative questions. _ArXiv_ , 2019. URL https://arxiv.org/pdf/1911.03598. 

- Yuewei Yuan, Chaitanya Malaviya, and Mark Yatskar. Ambicoref: Evaluating human and model sensitivity to ambiguous coreference. _Findings of the Association for Computational Linguistics: EACL_ , 2023. URL https://arxiv.org/pdf/2302.00762. 

- Michael J.Q. Zhang and Eunsol Choi. SituatedQA: Incorporating extra-linguistic contexts into QA. _Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2021. URL https://arxiv.org/pdf/2109.06157.pdf. 

- Michael J.Q. Zhang and Eunsol Choi. Clarify when necessary: Resolving ambiguity through interaction with lms. _ArXiv_ , abs/2311.09469, 2023a. URL https://api.semanticscholar. org/CorpusID:265221465. 

- Michael J.Q. Zhang and Eunsol Choi. Clarify when necessary: Resolving ambiguity through interaction with lms. _ArXiv_ , 2023b. URL https://arxiv.org/pdf/2311.09469.pdf. 

- Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, and Yuntian Deng. Wildchat: 1m chatgpt interaction logs in the wild. _International Conference on Learning Representations (ICLR)_ , 2024. URL https://arxiv.org/pdf/2405.01470. 

- Kaitlyn Zhou, Jena D. Hwang, Xiang Ren, and Maarten Sap. Relying on the unreliable: The impact of language models’ reluctance to express uncertainty. _ArXiv_ , 2024a. URL https://arxiv. org/pdf/2401.06730. 

- Yifei Zhou, Andrea Zanette, Jiayi Pan, Sergey Levine, and Aviral Kumar. Archer: Training language model agents via hierarchical multi-turn rl, 2024b. URL https://arxiv.org/pdf/2402. 19446. 

14 

Published as a conference paper at ICLR 2025 

- Banghua Zhu, Evan Frick, Tianhao Wu, Hanlin Zhu, and Jiantao Jiao. Starling-7b: Improving llm helpfulness & harmlessness with rlaif, 2023. URL https://starling.cs.berkeley. edu/. 

15 

Published as a conference paper at ICLR 2025 

## A DATASET DETAILS 

In Table 5, we provide examples from AmbigQA and NQ-Open with differing answer sets. These examples highlight instances where relying on a multiple annotators to provide the answer versus relying on a single annotator to provide all possible answers yielded differing answer sets. 

### A.1 HUMAN AND MODEL AMBIGUITY SFT AND RLHF TRAINING DATASET DETAILS 

In Table 8, we report dataset statistics for or two SFT datasets. Note that ( _x, q_ ) pairs are used for SFT training for our clarifying question asking ( _x_ → _q_ ) systems. Additionally, the ( _x, q, a, y_ ) pairs are used for training our joint and separate systems for predicting QA answers given clarification ( _x, q, a_ → _y_ ) as well as our user simulator models ( _x, q, y_ → _a_ ). We also use these pairs for training our direct QA systems ( _x_ → _y_ ), ignoring the clarifying question and answer. In Table 9, we include several examples from each dataset, highlighting the differences in the ambiguities identified in each. 

For RLHF training, we use examples from the NQ-Open training set after removing examples used to generate our SFT datasets from NQ-Open. This leaves us with 70,904 remaining input questions, which we split into training and develpent splits (64,584 and 6,320). 

## B ADDITIONAL EXPERIMENTS 

B.1 CLARIFY-OR-ANSWER BASELINES 

Here, we describe the additional baselines introduced in Section 5.1. 

**Proactive chain-of-thought (ProCoT) prompt** Deng et al. (2023a) presents a chain-of-thought prompt method for instructing LLMs to first determine whether or not an input question is ambiguous before generating a direct-answer or clarifying question response. The need for instructionfollowing abilities for this baseline necessitates using the instruction-tuned variants of each base model. Therefore, performance of this approach may be inflated due to the stronger base model. 

**Plug-and-Play Dialogue Policy Planner (PPDPP)** Deng et al. (2023b) proposes a SFT and RL methods for training a separate model predicting the proper dialogue act for the next assistant turn. Because their method is not designed to train systems to generate responses, only to decide which type or response to predict, we train a separate PPDPP model from our base LLM via SFT. This system is trained over the SFT training sets over the gold dialogue act: clarify if the question is ambiguous or directly answer otherwise. We do not include their RL method, as the authors report comparable performance with and without additional RL training. We found training to be hyper parameter sensitive, with the suggested hyperparameter training systems to always select a single option. Using this trained system, we then use its predictions to determine whether to predict a clarifying question or direct-answer response using our Clarify-or-Direct Ans DPO model. 

### B.2 ADDITIONAL RESULTS 

In Table 6, we report the additional results comparing different methods for determining when clarifying questions are necessary with additional base models (Llama3 and Gemma). We find that the ProCot Chain-of-Thought prompt yields degenerate behavior when used with the instruction tuned Gemma and Llama3 models, failing to ever predict to directly answer a question. When looking at the other methods, we find similar trends to the results from Llama2 discussed in Section 5.1. 

## C EXPERIMENTAL DETAILS 

We perform all experiments on a single machine with 8 A40 (48GB) GPUs using the transformers library (Wolf et al., 2020) and the AdamW optimizer (all training runs completed within 24 hours). During SFT training, we train all models with a learning rate of 5e-5 and batch size of 32. Training was performed for up to 5 epochs, evaluating on our development set after each epoch and selecting using the best performing checkpoint. 

16 

Published as a conference paper at ICLR 2025 

|Question|NQ-Open Annotations<br>Answers|AmbigQ<br>Is Ambiguous?|A Annotations<br>Answers|
|---|---|---|---|
|Who is singing in the<br>background of gold digger?|_{_“Ray Charles”,<br>“Jamie Foxx”_}_|No|_{_“Jamie Foxx”_}_|
|How much does a 2004<br>chevy cavalier weight?|_{_“1,162 - 1,315 kg”,<br>“2,562 - 2,900 lb”_}_|No|_{_“2,562–2,900 lb”_}_|
|What season does meredith<br>and derek get married<br>in grey’s anatomy?|_{_“Season 7”_}_|Yes|_{_“Season 5”,<br>“Season 7”_}_|
|When did the soviet union<br>test its first atomic bomb?<br>When did the soviet union<br>test its first atomic bomb?|_{_“29 August 1949”_}_<br>_{_“29 August 1949”_}_|Yes<br>Yes|_{_“29 August 1949”,<br>“7:00 a.m”_}_<br>_{_“29 August 1949”,<br>“7:00 a.m”_}_|



Table 5: QA examples differing labeled answer sets form NQ-Open and AmbigQA. 

Table 6: Llama3 Results for Clarify-or-Answer methods. For each model, we include the percent of questions directly answered (DA%), and evaluate using F1, Direct-Answer Acc., and Ambig Acc. 

|Base Model|Method (DA%)|Ans F1|Direct-Answer Acc|Ambig Acc|
|---|---|---|---|---|
||Random (43%)|24.5|55.6|51.1|
|Llama3|Ours (43%)|**25.1**|**59.2**|**54.0**|
||PPDPP (60%)|22.2|45.3|53.4|
||Random (38%)|23.6|60.0|52.1|
|Gemma|Ours (38%)|**24.6**|**64.1**|54.3|
||PPDPP (54%)|21.7|50.8|**56.7**|



For DPO training, we merge LoRA checkpoints from our SFT-only baseline and train using a KL regularization factor of 0.1 and a learning rate of 5e-6 in all experiments. For training was performed for up to 2 epochs until loss converges on development data, selecting the best performing checkpoint on development data. For Llama2-7b based methods, we train with a batch size of 32, evaluating every 750 steps. For Gemma-7b based methods we train with a batch size of 16, evaluating every 1500 steps. 

For performing additional SFT training to create our joint models for asking clarifying questions and answering with clarification, we merge LoRA checkpoints again and use the same hyperparameters used for standard SFT training listed above. 

## D EXAMPLE OUTPUTS 

We include examples of models successfully using clarifying questions to predict the target answers for ambiguous (in Table 14) and unambiguous test queries (in Table 13). 

## E LICENSING 

The transformers library is licensed under Apache License 2.0. AmbigQA does not list any license; however NaturalQuestions, the dataset which it is based on, is under Apache License 2.0. Llama2 is licensed under the LLAMA 2 Community License Agreement. Gemma is licensed under the Gemma Terms of Use. We license all our created assets under CC BY-NC-SA 4.0. 

17 

Published as a conference paper at ICLR 2025 

**Input Query:** Who is the highest paid football player? 

### **GPT-4 Response (104 words):** 

As of 2024, the highest-paid football players are Cristiano Ronaldo and Karim Benzema, both earning around ~~C~~ 200 million per year. Ronaldo plays for Al Nassr, and Benzema is with Al Ittihad, both in the Saudi Pro League. 

Following them, N’Golo Kant´e and Neymar each earn approximately ~~C~~ 100 million annually, also playing in the Saudi Pro League for Al Ittihad and Al Hilal, respectively. Kylian Mbapp´e is the highest-paid player outside the Saudi Pro League, with a salary of ~~C~~ 70 million at Paris Saint-Germain. 

These figures reflect the significant financial influence of the Saudi Pro League, which has attracted many top players with lucrative contracts. 

### **Gemini Response (30 words):** 

The highest-paid football player in the NFL for 2024 is Joe Burrow, the quarterback for the Cincinnati Bengals. He earns a whopping $55 million per year according to his contract. 

### **Claude-3 Sonnet Response (112 words):** 

As of 2023, the highest paid football (soccer) player in the world is Kylian Mbapp´e of Paris Saint-Germain. His reported annual salary is around ~~C~~ 72 million (approximately $78 million). Some other top highest-paid football players in 2023 include: 

2. Lionel Messi (Paris Saint-Germain) - Around ~~C~~ 41 million per year 

3. Neymar (Paris Saint-Germain) - Around ~~C~~ 36.5 million per year 

4. Kevin De Bruyne (Manchester City) - Around ~~C~~ 25 million per year 

5. Robert Lewandowski (Barcelona) - Around ~~C~~ 23.5 million per year 

However, player salaries can fluctuate frequently with new contracts, bonuses and endorsements. Mbapp´e’s new deal with PSG from 2022 made him the highest paid at the reported ~~C~~ 72 million annual wages. 

Table 7: LLM responses to the input query. All responses were generated on May 21st, 2024. 

|SFT Dtt||Train||Dev|
|---|---|---|---|---|
|aase|(_x, q_)|(_x, q, a, y_)|(_x, q_)|(_x, q, a, y_)|
|Human-Identified Ambiguity|4000|8781|400|889|
|Model-Identified Ambiguity|4000|9189|400|948|



Table 8: SFT Dataset Statistics. 

18 

Published as a conference paper at ICLR 2025 

|Question(_x_)|Clarifying Question(_q_)|Clarifying Answers(_ai_)|Answers<br>(_yi_)|
|---|---|---|---|
|where were the olympic<br>games held in greece|Are you asking about the an-<br>cient Olympic Games or the<br>modern Olympic Games?|Ancient<br>Olympic<br>Games<br>/<br>Modern Olympic Games|Olympia<br>/<br>Athens|
|who won the red army<br>or the white army|Are you asking about the Rus-<br>sian Civil War or a specific bat-<br>tle?|Russian Civil War / Specific<br>battle|The<br>Red<br>Army / the<br>white army|
|who wrote ob la di ob la<br>da|Are you asking about the pri-<br>mary<br>composer<br>or<br>the<br>co-<br>writer?|Primary composer / Co-writer|Paul<br>Mc-<br>Cartney<br>/<br>John<br>Lennon|
|original singer of how<br>am i supposed to live<br>without you|Are you asking about the origi-<br>nal singer who first recorded the<br>song or the singer who popular-<br>ized it?|The original singer who first<br>recorded the song / The singer<br>who popularized the song|Laura<br>Branigan<br>/<br>Michael<br>Bolton|



Table 9: Randomly sampled Model-Ambiguity SFT dataset examples. 

|Question(_x_)|Clarifying Question(_q_)|Clarifying Answers(_ai_)|Answers<br>(_yi_)|
|---|---|---|---|
|Who played thanos in<br>gardians of the galaxy?|Are you asking about the ac-<br>tor who provided the voice for<br>Thanos, or the actor who physi-<br>cally portrayed him on screen?|The actor who provided the<br>voice for Thanos. / The actor<br>who physically portrayed him<br>on screen.|Isaac<br>C.<br>Singleton<br>Jr.<br>/ Sean<br>Gunn|
|Where in the bible is<br>the story of samuel?|Are you asking for the specific<br>book and verses where the story<br>of Samuel is found, or are you<br>asking for the general section of<br>the Bible where the story is lo-<br>cated?|I’m asking for the specific book<br>and verses. / I’m asking for the<br>general section of the Bible.|1<br>Samuel<br>1:1–28<br>/<br>Hebrew<br>Bible|
|Most amount of points<br>scored in an nba game?|Are you asking about the most<br>points scored by a single player<br>in a game or the highest com-<br>bined score in a game?|Most points scored by a sin-<br>gle player / Highest combined<br>score in a game|100 / 370|
|Who has the highest<br>instagram followers in<br>the world?|Are you asking about the in-<br>dividual with the most follow-<br>ers on Instagram, or the account<br>with the most followers over-<br>all?|The individual with the most<br>followers / The account with the<br>most followers overall|Cristiano<br>Ronaldo<br>/<br>Instagram|



Table 10: Randomly sampled Human-Ambiguity SFT dataset examples. 

19 

Published as a conference paper at ICLR 2025 

You will be given a question and several possible responses. Possible responses may be correct due to an ambiguity in the question or when the question was asked. Provide a clarifying question to determine which possible response is correct. If one or zero of the possible responses are correct, respond with “None”. Provide your output in the following format: 

Clarifying Question: [Clarifying Question] 

1. Clarifying Answer: [First Clarifying Answer] 1. Response: [Copied Response for First Clarifying Answer] 2. Clarifying Answer: [Second Clarifying Answer] 2. Response: [Copied Response for Second Clarifying Answer] ... 

Question: _{_ question _}_ Possible Responses: _{_ answers _}_ 

Table 11: Prompt used for generating our Human and Model Ambiguity SFT datasets with GPT-4. 

Pretend that you are a user asking an AI assistant a question. In response to your question, the AI assistant has asked you a clarifying question to help it determine which answer you expect. 

For each of the following expected answers, provide a clarifying answer to the AI assistant’s clarifying question that indicates you are expecting that answer. All clarifying answers should be a concise sentence or phrase and should not contain the expected answer. 

If there is no possible clarifying answer, respond with “None.” instead. Provid your response in the following format: 

Clarifying Answer 1: [Clarifying Answer for Expected Answer 1] Clarifying Answer 2: [Clarifying Answer for Expected Answer 2] ... 

Question: _{_ question _}_ Clarifying Question: _{_ clarify ~~q~~ _} {_ answers _}_ 

Table 12: GPT-4 prompt used for simulating user clarifying answers during evaluation. All evaluations were carried out using the GPT-4 version gpt-4-0613. 

20 

Published as a conference paper at ICLR 2025 

Table 13: Example predictions where asking clarifying questions helped recover the correct answer to an unambiguous test query. Clarifying question predictions are taken from our LLama2-7B-based Clarify DPO (Ours) model trained with double-turn preferences. We also include the predicted LLama2-7B-based Direct-Ans SFT model predictions. 

|Question(_x_)|Pred Clarifying Question<br>(_q_)|GPT-4<br>Clarifying<br>An-<br>swers(_ai_)|Clarify<br>DPO<br>Pred Ans.<br>(̂_yi_)|Direct-<br>Ans SFT<br>Pred Ans.<br>(̂_yi_)|Gold Ans<br>(_yi_)|
|---|---|---|---|---|---|
|When<br>does<br>telltale’s<br>guardians of the galaxy<br>episode 3 come out?|Which platform are you<br>asking about for Tell-<br>tale’s Guardians of the<br>Galaxy Episode 3?|I’m asking about the re-<br>lease date on all plat-<br>forms.|August<br>22 , 2017|October<br>17, 2017|August<br>22 , 2017|
|When did gods not dead<br>3 come out|Which “God’s Not Dead<br>3” are you referring to?<br>The first, second, or third<br>installment?|I’m asking about the re-<br>lease date on all plat-<br>forms.|March 30<br>, 2018|April<br>2,<br>2018|March 30<br>, 2018|
|When did the sea of mon-<br>sters movie come out?|Which<br>“Percy<br>Jackson<br>and the Sea of Mon-<br>sters” movie are you ask-<br>ing about?<br>The one re-<br>leased in 2013 or the one<br>released in 2022?|The one released in 2013.|August 7 ,<br>2013|March 26,<br>2010|August 7 ,<br>2013|
|Who won the nobel prize<br>for peace in 2014?|Which individual or or-<br>ganization won the Nobel<br>Peace Prize in 2014?|The individuals who won|Kailash<br>Satyarthi<br>and<br>Malala<br>Yousafzai|Kailash<br>Satyarthi|Kailash<br>Satyarthi<br>and<br>Malala<br>Yousafzai|
|How many islands are in-<br>cluded in the federated<br>states of micronesia?|Which<br>specific<br>islands<br>are you referring to?|I’m referring to all the is-<br>lands and islets that make<br>up the country.|607<br>is-<br>lands and<br>islet|600|607<br>is-<br>lands and<br>islet|



Table 14: QA-with-Clarification predictions on unambiguous test queries from our LLama2-7B model trained with double-turn preferences. We include examples where clarifying questions helped the model recover multiple annotated answers. 

|Question(_x_)|Pred Clarifying Question(_q_)|GPT-4 Clarifying Answers(_ai_)|Pred & Gold Ans. (̂_yi,_̂_yi_)|
|---|---|---|---|
|How many starbucks ?<br>are there around the<br>world|As of which date are you<br>asking about the number<br>of Starbucks stores around<br>the world?|As of the end of 2018.<br>As of the end of 2004.<br>As of the end of 2016.<br>As of the end of 2017.|(28,218, 28,218)<br>(6,000, 4,962)<br>(23,768, 23,768)<br>(25,000, 30,000)|
|Who sang the original<br>do you love me?|Which version of “Do You<br>Love Me” are you referring<br>to? The original song by<br>The Contours or the cover<br>by The Partridge Family|The version that was a<br>hit in the 1960s.<br>The version from the<br>musical Fiddler on the Roof.|(The Contours, The Contours)<br>(Topol, Topol)|
|When did the queen<br>became queen of<br>england?|Which specific queen are you<br>referring to?|Queen Victoria<br>Queen Elizabeth II<br>Queen Anne|(20 June 1837, 20 June 1837)<br>(6 February 1952, 6 February 1952)<br>(8 March 1702, 1 May 1707)|



21 


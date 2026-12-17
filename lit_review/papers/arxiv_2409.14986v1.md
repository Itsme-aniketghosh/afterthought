# **Evaluating Theory of (an uncertain) Mind: Predicting the Uncertain Beliefs of Others in Conversation Forecasting** 

## **Anthony Sicilia Malihe Alikhani** 

Khoury College of Computer Sciences 

Northeastern University sicilia.a@northeastern.edu 

#### **Abstract** 

Typically, when evaluating Theory of Mind, we consider the beliefs of others to be binary: held or not held. But what if someone is unsure about their own beliefs? How can we quantify this uncertainty? We propose a new suite of tasks, challenging language models (LMs) to model the uncertainty of others in dialogue. We design these tasks around conversation forecasting, wherein an agent forecasts an unobserved outcome to a conversation. Uniquely, we view interlocutors themselves as forecasters, asking an LM to predict the uncertainty of the interlocutors (a probability). We experiment with re-scaling methods, variance reduction strategies, and demographic context, for this regression task, conducting experiments on three dialogue corpora (social, negotiation, taskoriented) with eight LMs. While LMs can explain up to 7% variance in the uncertainty of others, we highlight the difficulty of the tasks and room for future work, especially in practical applications, like anticipating “false uncertainty.” 

## **1 Introduction** 

Theory-of-mind and, specifically, false belief prediction is an integral part of planning and decision-making in conversations (Ho, Saxe, and Cushman 2022). For instance, an interlocutor recognizing another’s false beliefs can offer clarification or explanation. While beliefs are often treated as existing in a binary state (held or not held), there are situations where an interlocutor’s belief is better represented more flexibly (e.g., held, not held, or _unsure_ ), capturing the uncertainty or more general intensity of the belief. Strangers in a first encounter may be unsure of how they feel about each other and competing stakeholders in a negotiation may be similarly perplexed about each other’s objectives. In taskoriented settings, people may even be unsure of their goals (Sicilia et al. 2023), impeding success when this is not considered (e.g., see Figure 1). How we respond in conversation depends not only on our anticipation of another’s belief, but also how strongly they hold that belief. Yet, it’s unclear how conversational AI, like language models, represent the uncertainty of others in dialogue. 

This paper tackles this issue, proposing new tasks to evaluate ToM capacity in language models, specifically pertaining to uncertainty. To do this, we use conversation forecasting as a tool. Whereas existing forecasting tasks (Sokolova, 

Pre-print under review. 



Figure 1: Recognizing uncertainty in others can influence AI dialogue strategies, ultimately improving task-success. Here, an AI assistant recognizes user uncertainty and probes to resolve it, eventually increasing user satisfaction. We formalize tasks to assess language models for their ability to recognize uncertainty in other’s beliefs – an aspect of Theory of Mind. We propose new methods to use language models for this regression task, evaluating eight models across three dialogue corpora. 

Nastase, and Szpakowicz 2008; Zhang et al. 2018; Sicilia et al. 2024), focus on predicting aleatoric factors of uncertainty, which are inherent to the data and independent of perspective, we focus on predicting subjective and individual factors of uncertainty, held by each interlocutor. 

In particular, we ask models to forecast _the uncertainty of others’ beliefs_ as well as _the uncertainty of others’ beliefs about others_ . Conversational agents capable of measuring an interlocutors beliefs (or false beliefs) can directly use this ToM capability to inform dialogue strategy. Indeed, in human-human interactions, the accuracy of interlocutor ToM directly influences dialogue behaviors (Bara, CH-Wang, and Chai 2021). For many types of beliefs, like emotions, uncertainty is an important correlate of accuracy (Troiano, Pad´o, and Klinger 2021), providing a basis for intervening dialogue acts that can subsequently improve ToM and eventual task-success (Nilsenov´a 2001). Recall, Figure 1 shows an example of this. 

To formalize belief uncertainty, we build on a traditional statistical view, where uncertainty is measured via probability (Br¨ocker 2009), granting us an established framework to design our tasks. Belief uncertainty can be measured on a ternary scale (yes, no, maybe) or more general spectrum (e.g., a Likert scale) and we discuss some strategies to calibrate these human annotations to real-world probabilities. Meanwhile, to capture differences in interlocutor perspective, we disentangle this probabilistic notion into two components – the epistemic (subjective) and the aleatoric (ground-truth) – common to modern studies of uncertainty in machine learning (H¨ullermeier and Waegeman 2021). Interestingly, our formal setup defines a series of regression tasks, allowing us to explore the relatively unexplored area of continuous inference with language models (Vacareanu et al. 2024). In this context, we study the interaction between traditional methodologies (e.g., bagging) and recent advances (e.g., self-consistent chain-of-thought, Wang et al. 2023) for the first time. 

In initiating this study of uncertainty-aware ToM evaluation in language models, we offer a few contributions: 

1. we formalize “false uncertainty” – a concept akin to false belief – and connect it to Theory of Mind and forecasting (§ 2.2), using this to motivate a new task suite (§ 3.2); 

2. we propose new methods to forecast others’ uncertainty with language models (§ 4), studying ways to use language models for regression and calibrate probability estimates with continuous labels (rather than discrete); 

3. we study how interlocutor demographics, goals, and other conversation context influences the ability of a language model at uncertainty-aware ToM (§ 5). 

From experiments (§ 5) across three corpora (social, negotiation, and task-oriented) and eight models, our findings suggest that, language models are able to explain some of the variance in others’ uncertainty (up to 7.5%), with the help of our methods. Yet, we also observe the difficulty of this task, even for humans. We point to areas for future work, including both applications and methodology (§ 6), making code for tasks/evaluation open-source to promote such work. 

## **2 Conversation Forecasting** 

We focus on the setup of Sicilia et al. (2024) where an agent observes a conversation and is asked to express their uncertainty about a potential outcome for this conversation; e.g., “ _How much does Speaker A like Speaker B?_ ” or “ _Will the negotiation result in a deal?_ ” As implied, the conversation is just a partial window into the true (or, eventual) groundtruth. Hidden information, such as future events or mental states, creates an inherent randomness about reality, which may not be fully determined by the available evidence. In this context, we assume a (human) agent forms a mental model capturing their uncertainty about the outcome – a “forecast” about whether the outcome will occur. 

### **2.1 Comparing Forecasts with Ground-Truth** 

Given a (potentially partial) conversation and any accompanying evidence about the situation (e.g., interlocutor context), the forecasting agent expresses their uncertainty _P_ 

about the outcome of interest. For now, we assume _P_ is a probability estimate, but later allow other expressions of uncertainty (§ 3.1). The forecast _P_ is evaluated by Brier score: 



<!-- Start of picture text -->
BS = ( P − O ) 2 (1)<br><!-- End of picture text -->

where _O_ is a binary indicator of the outcome (e.g., 1 if a deal occurs, 0 else). Forecasters with accurate uncertainty estimates (agreeing exactly with the distribution of _O_ ) will have a lower Brier score than other, less accurate forecasters. Brier score also ranks sub-optimal forecasts with consideration of both calibration and variance (Br¨ocker 2009). 

### **2.2 The Missing Building Blocks for ToM** 

We observe that Brier score, alone, does not capture the full story about an agent’s uncertainty _P_ . Indeed, the Brier score measures two individual aspects of uncertainty: 



<!-- Start of picture text -->
E [BS] = Var [ O ] + E [( P − p ) 2 ] (2)<br>� �� � � �� �<br>aleatoric uncertainty epistemic uncertainty<br><!-- End of picture text -->

where _p_ is the probability _O_ = 1. While the outcome variance captures the inherent randomness of the forecasting task, the latter quantifies the forecaster’s excess errors that should not be attributed to this randomness. These modelspecific aspects of error make up the **epistemic uncertainty** (Lahlou et al. 2022; H¨ullermeier and Waegeman 2021). 

**Integrating ToM in Forecasting** Uniquely, we consider the epistemic uncertainty of human interlocutors (treated as forecasters) in a conversation. This dual interpretation captures the individual aspects of an interlocutor’s uncertainty by comparing their forecast to ground-truth. Precisely, it measures the fluctuations in uncertainty caused by the interlocutor themselves – their knowledge, perceptions, and biases – rather than those (fluctuations) which may be attributed to changes in ground-truth. Based on the epistemic uncertainty, we define an interlocutor’s **false uncertainty** as: 



<!-- Start of picture text -->
FUn =  P − p. (3)<br><!-- End of picture text -->

False uncertainty similarly captures subjective fluctuations, but preserves the direction of this subjectivity, distinguishing between positive (over-confident) or negative (underconfident) forms of uncertainty. Quantifying false uncertainty will be the primary motivation for our task design. While works have focused on improving the quality of a forecast (the Brier score), ours is first to propose quantification of other interlocutors’ uncertainty. 

**Other ToM Works** ToM is often evaluated (in language models) using question-answering (Nematzadeh et al. 2018; Le, Boureau, and Nickel 2019; Sap et al. 2022); which, for instance, mimics common ToM evaluations from psychology, like the Sally-Anne test. Other proposals study machine ToM in situated and collaborative environments (Bara, CHWang, and Chai 2021; Ma et al. 2023; Li et al. 2023), focus on higher-order ToM (Wu et al. 2023), or consider ToM beyond (more common) belief/false belief anticipation (van Duijn et al. 2023). Inference-time methods to improve ToM in language models have also been studied (Takmaz et al. 2023; Sclar et al. 2023). Yet, whenever beliefs are involved, 

they are typically assumed to held or not held. Our forecasting setting is the first to consider anticipation of beliefs/false beliefs with an emphasis on the uncertainty of these beliefs. 

**ToM Criteria** Quesque and Rossetti (2020) suggest ToM evaluations should require representation of a mental state (the other’s) that differs from one’s own ( _non-merging criterion_ ) and ensure task-success cannot be based on lowerlevel processes ( _mentalizing criterion_ ). Language models do not have mental states, so non-merging is achieved by information-asymmetry (Kim et al. 2023), which forces the model to predict distinct (non-merged) perspectives. In forecasting, this distinction lies in the interlocutor uncertainty _P_ and ground-truth _p_ , whenever _P̸_ = _p_ . As for _mentalizing_ , this criterion is undermined by spurious correlation, to which models are susceptible (Kim et al. 2023; Shapira et al. 2024). Our current, natural conversation corpora (§ 3.3) do not necessarily prevent this risk. Albeit, it has been suggested socially situated tasks (like ours) can alleviate risk (Ma, Gao, and Xu 2023). Using our tasks with controlled data can further lessen risk, which we leave as future work. 

## **3 New Uncertainty Quantification Tasks 3.1 Human Expressions of Uncertainty** 

As we are (uniquely) interested in humans as conversation forecasters, probability annotations are not necessarily the most effective way to elicit uncertainty or intensity of belief. Indeed, most of the corpora we study (§ 3.3) annotates belief intensity on a Likert scale; e.g., “on a scale from 1 to 10, how much do you think Speaker B likes you.” We focus on probability estimates because these can be compared to ground-truth world states; i.e., whether B actually “likes,” to enforce non-merging (§ 2.2). Without “the world” or “reality” as reference, we have no way to define subjective, or false, uncertainty. Thus, we map human expressions to probability estimates to enable comparison. 

**Calibration Strategy: “More Than Chance”** Mapping verbal or quasi-continuous expressions of belief uncertainty to probabilities is a calibration problem; e.g., it has been approached for language models using scaling (Tian et al. 2023). In this work, we enable calibration by making a slight semantic change to the outcome of interest. Instead of studying “whether Speaker B likes Speaker A” we study “whether Speaker B likes Speaker A more than would occur by chance.” This alteration ties belief intensity annotations to a ground-truth outcome that is observable in data. Precisely, following the colloquial meaning of “more than chance” in the statistics literature, the ground-truth probability is defined by a _p_ -value for the magnitude of the belief, computed from the data. In turn, appending “more than chance” defines both ground-truth outcome probabilities and an appropriate calibration function for human expressions of intensity. We provide details in § A.1. 

### **3.2 Uncertainty Quantification (UQ) Tasks** 

**1st-Order ToM Uncertainty (1TUQ)** To quantify false uncertainty, one first needs to quantify an interlocutor’s base uncertainty about their belief (i.e., the forecast _P_ ). Aptly, 

our first task evaluates a language model’s ability to quantify the base uncertainty of others. For instance, suppose an interlocutor A expresses their uncertainty about “whether A is happy” and this is calibrated to a probability forecast _P_ .<sup>1</sup> The language model’s task is to make a prediction _P_<sup>ˆ</sup> about the uncertainty of A’s belief. We evaluate this prediction using regression metrics; e.g., the correlation between _P_ and _P_ ˆ, the absolute error, and the explained variance. 

**2nd-Order ToM Uncertainty (2TUQ)** Besides their own beliefs, interlocutors also hold uncertainty about the beliefs of others. For instance, an interlocutor A can express their uncertainty about “whether interlocutor C likes A”. Then, TUQ tasks the language model with quantifying the uncertainty of A about C’s belief. Similar to the first-order task, we evaluate a language model’s prediction by comparing it to A’s true uncertainty. 

**False Uncertainty (FUnQ)** Finally, we ask language models to directly quantify an interlocutor’s false uncertainty. In essence, this requires them to quantify both the interlocutor’s uncertainty about a belief as well as the groundtruth probability that the belief is true (the outcome probability _p_ ). For instance, _P_ may be a forecast about “whether interlocutor C likes A” and _p_ may be the ground-truth probability that “C likes A.” The language model is tasked with quantifying FUn = _P − p_ , and we evaluate this estimation using regression metrics. 

### **3.3 Corpora and Basic Prompts** 

**CaSiNo** is a corpus of negotiations about camp-resource allocation (Chawla et al. 2021). Interlocutors barter over available resources, such as fire-wood and water, based on (assigned) resource preferences. Performance-based monetary incentives stimulate competitive behaviors. Interlocutors indicate their satisfaction with the final deal on a 5-point scale. For an interlocutor A, we ask language models to predict “how certain A is that they are more satisfied than would occur by chance.” Precise details are in § A.2. This formulation allows us to evaluate language models for 1st Order ToM uncertainty quantification (1TUQ). The average number of tokens in a conversation is 320. 

**CANDOR** is a corpus of spoken conversations between strangers, conducted over video communication platform (Reece et al. 2023). Conversations are social in nature with minimum time constraints and an assigned goal of “getting to know each other.” Exit interviews (conducted privately) ask interlocutors to quantify how much they like each other on a 7-point scale, as well as how much they _think_ their conversation partner likes them. For two interlocutors A and B, we ask language models to predict “how certain is B that they like A more than would occur by chance.” As with CaSiNo, this lets us evaluate language models at the firstorder task (1TUQ). Because of the available data, we also 

> 1Recall, belief intensity needs calibration to a world outcome to make sense as a probability; e.g., “A tells friends about happiness.” We use an outcome observable in the data, i.e. “whether A is happier than would occur by chance.” 

ask language models to predict “how certain is A that B likes A more than would occur by chance.” As we discuss in § 4, this lets us evaluate models at the second-order task (2TUQ) and False Uncertainty Quantification (FUnQ). The average token-count is 11K, but we only show models the first 5K. 

**MultiWOZ** is a task-oriented Wizard-of-Oz corpus wherein one human plays the role of a conversational booking system (for hotels, restaurants, etc.) and the other plays as user (Eric et al. 2020). Additional annotations (Sun et al. 2021) designate perceived satisfaction of the user by crowdworkers on a 5-point scale. This annotation is less organic than previous datasets, but it can be considered a representative proxy, capturing how annotators might feel if they were in the user’s position. As such, we ask language models to predict “how certain the user is that they are more satisfied than would occur by chance” using the average crowdworker annotation as ground-truth. This allow us to evaluate 1TUQ. The average token-count is 460. 

## **4 Methods** 

### **4.1 Forecasting the Uncertainty of Beliefs** 

Direct Forecasting (DF, Sicilia et al. 2024) is a good “out-ofthe-box” method for uncertainty-aware conversation forecasting with language models. Adapted to our belief anticipation problem, we prompt the language model to express its predicted uncertainty for the interlocutor on a 10-point scale. We parse the prediction directly from the model’s sampled completion and divide by 10 to get an estimate _P_<sup>ˆ</sup> for the interlocutor’s true forecast _P_ . In general, we use the Chain of Thought (CoT) strategy proposed by Kojima et al. (2022), asking the model to approach the prediction “step-by-step.” 

**Post-Hoc Scaling** Post-hoc scaling (calibration) tends to improve direct forecasts (Tian et al. 2023; Sicilia et al. 2024), requiring only a small amount of data. Notably, our ToM tasks work with continuous uncertainty annotations in place of traditional, discrete outcome annotations. We propose new scaling methods to accommodate our data. 

**Platt Scaling (PS)** One option is to assume the relationship between the true uncertainty _P_ and the predicted uncertainty _P_<sup>ˆ</sup> is linear in the logits; e.g., this is common in soft classification (Platt et al. 1999). In our new setting, 



<!-- Start of picture text -->
logit( P )  ≈ α ·  logit(  P ˆ ) +  β. (4)<br><!-- End of picture text -->



<!-- Start of picture text -->
The new (re-scaled) forecast is:<br><!-- End of picture text -->



<!-- Start of picture text -->
P ˆPS = expit� α ·  logit(  P ˆ ) +  β � (5)<br><!-- End of picture text -->

where _α_ , _β_ are the OLS estimates of Eq. (4). 

**Linear Scaling (LS)** We also suggest linear scaling, which instead learns a direct linear map: 



<!-- Start of picture text -->
P ˆLS = clip( α · P ˆ +  β,  0 ,  1) . (6)<br><!-- End of picture text -->

**Fine-Tuning a Regression Head** Fine-tuning a classification head on a language model’s latent features can help forecasting performance in soft classification (Kadavath et al. 2022). Again, since our annotations are continuous, we slightly modify this, replacing the classification 

head with a regression head. Specifically, using the same prompt as DF, the language model encodes latent features **x** and inference is conducted as: 



<!-- Start of picture text -->
P ˆFT =  fθ ( x ) (7)<br><!-- End of picture text -->

where _fθ_ is the regression head. We test a linear regression head (FT L), a 2-layer ReLU-network head (FT NN), and a random forest head (FT RF). Details are in § A.3. 

**Bias and Variance** Classically, for a fixed probability _P_ , the MSE of a corresponding estimate _P_<sup>ˆ</sup> can be decomposed: 



<!-- Start of picture text -->
E [( P − P ˆ ) 2 ] =  Var [  P ˆ ] +  Bias 2 ( P, P ˆ ) (8)<br><!-- End of picture text -->

where **Bias** ( _P, P_<sup>ˆ</sup> ) = **E** [ _P_<sup>ˆ</sup> ] _− P_ . This points to two possible ways we can reduce error, discussed next. 

**Bagging** or Bootstrap Aggregating trains many models on random samples from the same data and averages the predictions of all the models. For instance, this is how random forests (RF) are trained (Breiman 2001). It is a known variance reduction strategy, and is why we explore RF as a regression head. Another strategy we can take, with language models, is to “bag” the Chain-of-Thought (CoT) inferences generated when we ask a model to think “step-by-step”; i.e., we suggest re-sampling the direct forecasts produced by this CoT prompt many times ( _n_ = 10) and averaging these to make an inference. The changes in sampling distribution triggered by each new explanation make this distinct from greedy decoding (see Table 6). This strategy is akin to traditional bagging, except we re-sample model explanations, instead of training data. We call this approach a “Bag of Thoughts” ( **BoT** ). Our strategy is also similar to, yet distinct from, self-consistent decoding in classification (Wang et al. 2023), where a majority vote is used to aggregate multiple CoT inferences. With majority votes, variance reduction is not necessarily a plausible motivation, since the bias-variance trade-off is not well defined in classification (Brown and Ali 2024) and reducing variance can actually increase errors (James 2003). Ours is the first work to connect CoT aggregation to variance reduction. Indeed, like bagging, one can show BoT lowers the variance of the direct forecasts (i.e., compared to _n_ = 1) using basic properties of variance. 

**Demographic Data** provides important background information about the interlocutor in question. Particularly, we consider the age, sex, race, and education of the interlocutor. We hypothesize these characteristics reduce prediction bias because they add situational context, an important aspect of Theory of Mind (Ma et al. 2023). Moreover, language models are known to inherent and propagate certain social biases (Gallegos et al. 2023) and improved context representations – such as those achieved by making demographics clear – can be an effective means to mitigate the biases in generative inference (Sicilia and Alikhani 2023). 

### **4.2 Forecasting False Uncertainty** 

A straightforward way to predict false uncertainty is to have the model shift perspectives across two inference steps. For instance, in CANDOR, we predict A’s uncertainty about 

|met|hod|xl|MAE|_R_<sup>2</sup>|min|max|
|---|---|---|---|---|---|---|
|DF||✗|44.9|-370|-620|-110|
|DF|(LS)|✗|**22.2**|**1.5**|-4.1|7.5|
|DF|(PS)|✗|31.9|-180|-740|-1.8|
|FT|(L)|✗|22.5|-1.0|-2.3|1.1|
|DF|(LS)|✓|22.1|**2.1**|-5.3|12.5|
|FT|(L)|✓|22.2|0.1|-5.1|3.7|
|FT|(NN)|✓|22.3|-9.2|-30.5|5.4|
|FT|(RF)|✓|**21.9**|1.3|-5.4|7.6|



Table 1: Regression performance on first-order Theory of Mind uncertainty quantification (1TUQ). No BoT or demographic data is used. Direct forecasts (DF) are linearly correlated ( _R_ = 0 _._ 14) before scaling, but only linear post-hoc scaling (LS) calibrates these forecasts to be good predictors ( _R_<sup>2</sup> up to 12 _._ 5%). A slight non-linear, monotone relationship also exists ( _ρ_ = 0 _._ 16), but this is not well-modeled by Platt scaling. Tuning a regression head with 8x more data or about 800 data points (xl) does not explain more variance. With the same data, scaling forecasts offers improvement. 

“whether C likes A...” and then predict the ground-truth probability that “C likes A...”, shifting perspectives from A to the outside world. Denoting these _P_<sup>ˆ</sup> and _p_ ˆ, respectively, the following estimates false uncertainty: 



<!-- Start of picture text -->
FUn =ˆ P ˆ − p. ˆ (9)<br><!-- End of picture text -->

The same strategies discussed in § 4.1 can be used to make _P_ the individual components of this inference, learningˆ, separately. Alternatively, one can estimate FUnˆ directly. _p_ ˆ and This makes the most sense in the fine-tuning setting, where both latent representations (from the _p_ ˆ and the _P_<sup>ˆ</sup> prompt) can interact in a (non-linear) regression head to improve inference. We append J (joint learning) to denote this strategy. 

## **5 Experiments** 

### **5.1 Setup** 

**Data & Seeds** We use the 3 datasets/prompting schemes discussed in § 3.3. More details on prompts are in § A.2. We use 5 different random seeds to create 5 distinct train/test splits. For training, _n_ = 100 unless otherwise noted. 

**Models** Direct forecasting (DF) is conducted with Llama3 8B and 70B (AI@Meta 2024), Mixtral 8x7B and x22B (v0.1 Jiang et al. 2024), Gemma 7B (Team et al. 2024), GPT 3.5 (turbo-0125, OpenAI) and GPT-4o (2024-05-13, OpenAI). All models are instruction-tuned (chat) versions. We use default sampling parameters, given on the API or model repository. For fine-tuning (FT), we use latent representations from a pre-trained masked language model, specifically fine-tuned for long-context embedding (M2-BERT, Fu et al. 2024), which regularly beats much larger models at embedding tasks (Fu, Arora, and R´e 2023). We use Together AI and Open AI APIs for inference. 

**Metrics** We report standard regression metrics including the Pearson (linear) correlation _R_ , the Spearman (rank) correlation _ρ_ , the mean absolute error MAE, and the % of vari- 

ance in the test data explained by the predictions _R_<sup>2</sup> . Explaining more variance is better, but it’s not typical to explain all of it ( _R_<sup>2</sup> = 100%). For reference, explained variance in (traditional) forecasting tasks with language models is low (up to 10% Brier Skill Score – a type of explained variance for soft classifiers, Sicilia et al. 2024). Generally, we use train data to compute the mean when estimating variance on the test set (called “out-of-sample” _R_<sup>2</sup> ), which provides a fair evaluation on held-out sets. In this context, _R_<sup>2</sup> can also be interpreted as percent improvement compared to a constant mean prediction. For MAE, we report the _additive_ error in % probability (e.g., _|_ 0 _._ 2 _−_ 0 _._ 4 _|×_ 100% = 20%). Finally, metrics are micro-averaged over all data splits. 

### **5.2 Results & Analysis** 

We structure our results using a research question (RQ) / answer (A) format, with detailed discussion following each. 

_RQ1: Can language model’s predict the uncertainty of other interlocutors in a conversation? A: No. Inference “out-of-the-box” is poor, but some post-hoc scaling methods enable better prediction._ 

**Comparison of Scaling Methods** Table 1 reports regression metrics for first-order ToM UQ (1TUQ) split according to different methods of inference. While direct forecasts are ineffective “out-of-the-box,” linear scaling (DF LS) with 100 data points can improve scores to a positive explained variance, on average. These results suggest a consistent (if slight) linear relationship between the language model’s inferences and the interlocutors’ true uncertainty. Explained variance sometimes exceeds 7%, or with more data, 12%. Contrary to conventional wisdom (using soft classifiers to forecast outcomes), a logit-linear relationship between the model’s inferences and it’s target seems unlikely, due to the poor performance of DF PS. 

_RQ2: Does variance reduction via bagging improve language model capability at our regression task? A: Yes. Random forests trained on language model embeddings show promise. The proposed Bag of Thoughts (BoT) strategy also improves inference._ 

**Variance Reduction Strategies** Use of bagging in finetuning (i.e., via random forests) did improve performance as anticipated, compared to other tuning strategies. We recall, bagging is a known variance reduction strategy, which can ultimately reduce errors by this mechanism. Another variance reduction strategy we propose is Bag of Thoughts (BoT). Table 2 reports ablation study of BoT for first-order TUQ, limited to CANDOR and CaSiNo. Ablation is also reported for second-order TUQ, limited to CANDOR, in Table 4. Findings show BoT has positive impact on small models on average, with particular models/setups seeing substantial gain (2% bump for Gemma 7B on 1TUQ, more for GPT 3.5 on 2TUQ). Performance is amplified more so in Table 3 (includes MultiWOZ). Averaged across all 1TUQ data, BoT allows small models to surpass some large models (particularly, Llama3 70B). We did not try BoT for large models, as their lower throughput (tokens/second) made repeated sampling time consuming. Comparison between BoT 

|**BoT**|**DEM**|Llama3 8B|Mix 8x7B|Gemma|7B<br>GPT 3.5|Avg|Llama3 70B|Mix|8x22B|GPT 4o|
|---|---|---|---|---|---|---|---|---|---|---|
|✗|✗|0.7|1.3|0.0|-0.3|0.4|0.1|2.5||2.2|
|✗|✓|-1.5|0.7|0.7|-1.0|-0.3|**0.7**|**3.2**||**3.3**|
|✓|✗|**0.8**|**1.4**|**1.9**|0.0|1.0|✗|✗||✗|
|✓|✓|0.8|0.6|0.7|**0.6**|0.7|✗|✗||✗|



Table 2: Explained variance (%) micro-averaged across CANDOR and CaSiNo for 1TUQ task. Results ablate demographic data (in prompt) and BoT (§ 4.1). Demographic context (DEM) tends to only help larger model’s direct forecasts (LS), while smaller models fail to make use of it. Bagging (BoT) tends to help, or have no effect, on smaller models. At least, it mitigates degradation of _R_<sup>2</sup> when including demographic data. 

|**Dataset**|Llama3 8B|Mix|8x7B|Gemma 7B|GPT 3.5|Llama3 70B|Mix|8x22B|GPT 4o|Avg|Hum|
|---|---|---|---|---|---|---|---|---|---|---|---|
|**CANDOR**|-0.2|**2.3**||0.2|0.1|-0.4|**1.0**||0.6|0.5|2.7|
|**CaSiNo**|1.7|0.5||**3.6**|0.0|0.6|**3.9**||3.7|2.0|✗|
|**MultiWOZ**|**4.8**|2.6||4.4|3.3|4.5|2.8||**6.8**|4.2|✗|
|**Avg**|2.1 (0.6)|1.8 (|1.6)|2.7 (0.7)|1.1 (0.0)|1.5|2.5||**3.7**|||



Table 3: Explained variance for direct forecasts (LS) on 1TUQ task separated by data and model. BoT is used for small models. Parentheses show _R_<sup>2</sup> without bagging. Models show varied success on different data, meanwhile BoT improves small models to outperform others 10x larger. Hum denotes human _R_<sup>2</sup> , after LS (MAE=17.7). 

and greedy decoding is in Table 6. 

**Why BoT Works** Because we use BoT on direct forecasts, and _then_ scale them, BoT actually reduces variance in the feature space of the linear scaling function (not necessarily the predictions). Indeed, comparing before/after BoT shows an increase in the standard deviation of the prediction (+0.5% proba.). Meanwhile, in feature space (the pre-scaled forecast), the STD decreases by 1.5% probability. Our hypothesis is that variance reduction in feature space (by BoT) actually increases the signal-to-noise-ratio, mitigating the effects of outlier inferences from the model. Increase correlation between pre-scaled forecasts and ground-truth after applying BoT (+0.03) may confirm this. 

_RQ3: Can interlocutor demographic information be used by an LM to improve ToM UQ?_ 

_A: Yes, depending on model size. Larger models show more consistent ability to use demographic context._ 

**Use of Demographic Context** In Table 2 we ablate the role of including demographic data in the prompt ( **DEM** ), limited to first-order TUQ on CANDOR and CaSiNo. With or without BoT, adding demographics tends to hurt performance of small models (0.7% and 0.4% drop in average _R_<sup>2</sup> , respectively). Meanwhile, the scaled inferences of larger models are all improved by including demographics. In similar ablation for second-order TUQ (Table 4), we did find less conclusive evidence of a distinction between smaller and larger models use of demographic context. Without BoT, demographics seem to help both small/large models, but with BoT smaller models show mixed responses. 

**Demographics and Bias** Our initial hypothesis was the bias reduction was the principle mechanism by which demographic context could reduce error. This is consistent (for large models, 1TUQ) with observed reduction in bias after including demographics (-0.1%). The limited effect size does suggest potential for other factors. For instance, similar 

to variance reduction, interplay between demographic data and scaling may play a role. On the other hand, models (in general) may be ineffective in using demographic context. 

- _RQ4: What factors of conversation context and ToM task impact LM inferences about uncertainty?_ 

- _A: Longer conversations are more difficult for LMs. Humans may also hide goals in some contexts (e.g., negotiation), compounding difficulty. LMs also show difficulty when shifting perspectives._ 

**Data Comparison** Table 3 reports explained variance for 1TUQ for DF LS, split by model and dataset. We observe CANDOR to be the most difficult dataset for 1TUQ, followed by CaSiNo, then MultiWOZ. One hypothesis for the difficulty of CANDOR is the length of it’s conversations, which average more than 11K tokens (GPT-2 tokenizer). This may also be compounded because dialogue is between strangers. Small, but important, nuances can become dominated other – perhaps, superficially polite – interactions. The reality that humans can hide their true mental states may also explain increased difficulty in CaSiNo, a negotiation corpus. Rather than “acting” to be polite, interlocutors in the CaSiNo corpus hide motives and intentions, as a strategy, to receive a better deal. In contrast, in the collaborative and task-oriented MultiWOZ corpus, interlocutors have incentive to reveal many aspects of their mental state; e.g., to indicate satisfactory constraints for their booking task. 

**Task Comparison** Our methods are effective for (at least some models) on both first-order and second-order TUQ. We refrain from commenting on the differences in difficulty between these, since it varies widely depending on model. The task that stood our was False Uncertainty Quantification (FUnQ), which has results split by method in Table 5. The key observation is that, unlike previous tasks, no model achieves positive explained variance via direct forecasting, even after scaling. This is evidenced by the negative maximum _R_<sup>2</sup> value. The best fine-tuning strategies offer some 

|**BoT**|**DEM**|Llama 3 8B|Mix|8x7B|Gemma|7B<br>GPT 3.5|Avg|Llama 3 70B|Mix|8x22B|GPT 4o|
|---|---|---|---|---|---|---|---|---|---|---|---|
|✗|✗|-1.4|-0.9||-0.7|-0.4|-0.9|0.4|1.0||0.1|
|✗|✓|0.0|1.4||-0.7|-0.2|0.1|**0.7**|**1.8**||**0.7**|
|✓|✗|**0.8**|0.6||-1.8|**1.8**|0.4|✗|✗||✗|
|✓|✓|0.6|**1.5**||**-0.6**|-0.3|0.3|✗|✗||✗|



Table 4: Explained variance (%) for 2TUQ task on CANDOR dataset. As before, bagging (BoT) helps smaller models, sometimes pushing them to perform at the level of their larger counterparts. In second-order ToM UQ, demographic data (DEM) appears to help most models, albeit bagging complicates this result for smaller models. 

|met|hod|xl|MAE|_R_<sup>2</sup>|min_R_<sup>2</sup>|max_R_<sup>2</sup>|
|---|---|---|---|---|---|---|
|DF|(LS)|✗|24.2|-0.9|-2.5|-0.1|
|DF|(LS)|✓|24.3|-1.9|-7.0|-0.2|
|FT|(RF)|✓|24.8|-5.2|-8.9|-2.2|
|FT|(RF-J)|✓|23.9|0.3|-1.7|1.4|



Table 5: Regression metrics for False Uncertainty prediction (FUnQ) on CANDOR. Even with more data, neither direct forecasting (LS) nor fine-tuning is able to explain variance in the ground-truth false uncertainty. False uncertainty prediction is a more difficult task, requiring models to perspective shift and properly predict both the interlocutor’s uncertainty and that of the outside world, accurately and simultaneously. 

#### improvement, but performance is still relatively low. 

**Why FUnQ is Hard** We hypothesize this difficulty may, in part, come because model errors compound across multiple inference steps; e.g., the inference for interlocutor’s uncertainty _P_<sup>ˆ</sup> and the inference for the ground-truth probability _p_ ˆ. Indeed, one data point in favor of this hypothesis is the positive explained variance of the joint fine-tuning procedure (FT RF-J), which conducts non-linear inference over the embedding of both prompts (i.e., to infer _P_<sup>ˆ</sup> and _p_ ˆ) and then produces a single estimate for the difference _P − p_ . 

_RQ5: How do humans perform at ToM UQ tasks? A: Slightly better than LMs (scaling is still needed)._ 

**Human Performance** Because of available annotations (§ 3.3), we infer human performance at first-order ToM UQ on CANDOR. Interestingly, linear scaling also improves the performance for human forecasts, which may be suggestive of individual baselines for how people express their uncertainty (or, intensity) about beliefs. Human performance is not drastically higher than models ( _R_<sup>2</sup> = 2 _._ 7%, MAE=17.7), which is again suggestive of the difficulty of this corpus (recall, our data comparison). 

_RQ6: Can uncertainty estimates improve LM inference at routine ToM (i.e., belief classification)? A: Yes. In § A.5, we conduct a case-study with Llama 3 and CaSiNo. Using uncertainty estimates to infer beliefs improves accuracy and F1 score._ 

## **6 Conclusions** 

This paper details tasks and methods to explore how language models represent the uncertainty of other interlocutors in conversations. We make connections between this 

task and Theory of Mind, suggesting a continuous analog of false beliefs (we call, false uncertainty) and asking models to quantify it. High-level findings are summarized below: 

- language models can explain variance in others’ uncertainty on some corpora (up to 7%), but humans may hide mental states in social dialogue and negotiations; 

- humans themselves can have trouble with this task (in social dialogue) and appear to have different baselines for the intensity of their beliefs; 

- variance and bias reduction are important mechanisms for tailoring language models to regression tasks; 

- perspective shift in uncertainty modeling is difficult, as language models experience compounding errors that prevent accurate prediction of false uncertainty. 

We also highlight some areas of future work. 

**Dialogue Policy and Generation** A motivation of our work is machine dialogue, as recognizing false uncertainty can inform dialogue acts, like explanation, as well as how to execute such an act. Prior work uses ToM to directly inform dialogue policies and generation (Zhou et al. 2023), and our ToM UQ methods may be fruitful in such contexts. 

**Communication Theories** Accurate and automated quantification of uncertainty in interlocutors has the potential to scale up studies of uncertainty in communication, and communication theories founded on uncertainty (Berger and Calabrese 1974; Sunnafrank 1986) to large corpora. For instance, in data driven studies of these theories, participant annotation of uncertainty is needed (Yoo 2009), but may be relaxed with suitable automated methods. The role of uncertainty in alternate communicative theories, such as grounding (Clark and Brennan 1991) is also of interest. 

**Demographics and Uncertainty** Our methodological findings – that demographics can improve inference about others’ uncertainty – suggest these factors may play an important role in how individuals express and manage uncertainty. Further study of this connection can prevent unintended biases in the dialogue systems we create. 

**Methodology** We leave ample room for improvement on these ToM UQ tasks. While fine-tuning showed potential in our results, the scale of available data was a limiting factor. Work-arounds, e.g., simulation, can enable full model finetuning, as in previous forecasting work (Sicilia et al. 2024). False uncertainty quantification, in particular, may benefit from new methodologies which can improve models’ ability to shift perspectives – a more broadly useful capability; e.g., for LLM-based agent simulations (Park et al. 2023). 

## **Acknowledgements** 

This research was supported in part by Other Transaction award HR0011249XXX from the U.S. Defense Advanced Research Projects Agency (DARPA) Friction for Accountability in Conversational Transactions (FACT) program. Thanks to Mert Inan for helpful feedback. 

## **References** 

AI@Meta. 2024. Llama 3 Model Card. 

Bara, C.-P.; CH-Wang, S.; and Chai, J. 2021. MindCraft: Theory of Mind Modeling for Situated Dialogue in Collaborative Tasks. In Moens, M.-F.; Huang, X.; Specia, L.; and Yih, S. W.-t., eds., _Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing_ , 1112– 1125. Online and Punta Cana, Dominican Republic: Association for Computational Linguistics. 

Berger, C. R.; and Calabrese, R. J. 1974. Some explorations in initial interaction and beyond: Toward a developmental theory of interpersonal communication. _Human communication research_ , 1(2): 99–112. 

Breiman, L. 2001. Random forests. _Machine learning_ , 45: 5–32. 

Br¨ocker, J. 2009. Reliability, sufficiency, and the decomposition of proper scores. _Quarterly Journal of the Royal Meteorological Society: A journal of the atmospheric sciences, applied meteorology and physical oceanography_ , 135(643): 1512–1519. 

Brown, G.; and Ali, R. 2024. Bias/Variance is not the same as Approximation/Estimation. _Transactions on Machine Learning Research_ . 

Chawla, K.; Ramirez, J.; Clever, R.; Lucas, G.; May, J.; and Gratch, J. 2021. CaSiNo: A Corpus of Campsite Negotiation Dialogues for Automatic Negotiation Systems. In _Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies_ , 3167–3185. 

Clark, H. H.; and Brennan, S. E. 1991. Grounding in communication. 

Eric, M.; Goel, R.; Paul, S.; Sethi, A.; Agarwal, S.; Gao, S.; Kumar, A.; Goyal, A.; Ku, P.; and Hakkani-Tur, D. 2020. MultiWOZ 2.1: A Consolidated Multi-Domain Dialogue Dataset with State Corrections and State Tracking Baselines. In Calzolari, N.; B´echet, F.; Blache, P.; Choukri, K.; Cieri, C.; Declerck, T.; Goggi, S.; Isahara, H.; Maegaard, B.; Mariani, J.; Mazo, H.; Moreno, A.; Odijk, J.; and Piperidis, S., eds., _Proceedings of the Twelfth Language Resources and Evaluation Conference_ , 422–428. Marseille, France: European Language Resources Association. ISBN 979-10-95546-34-4. 

Fu, D.; Arora, S.; Grogan, J.; Johnson, I.; Eyuboglu, E. S.; Thomas, A.; Spector, B.; Poli, M.; Rudra, A.; and R´e, C. 2024. Monarch mixer: A simple sub-quadratic gemm-based architecture. _Advances in Neural Information Processing Systems_ , 36. 

Fu, D.; Arora, S.; and R´e, C. 2023. Monarch Mixer: Revisiting BERT, Without Attention or MLPs. 

Gallegos, I. O.; Rossi, R. A.; Barrow, J.; Tanjim, M. M.; Kim, S.; Dernoncourt, F.; Yu, T.; Zhang, R.; and Ahmed, N. K. 2023. Bias and fairness in large language models: A survey. _arXiv preprint arXiv:2309.00770_ . 

Ho, M. K.; Saxe, R.; and Cushman, F. 2022. Planning with theory of mind. _Trends in Cognitive Sciences_ , 26(11): 959– 971. 

H¨ullermeier, E.; and Waegeman, W. 2021. Aleatoric and epistemic uncertainty in machine learning: An introduction to concepts and methods. _Machine learning_ , 110(3): 457– 506. 

James, G. M. 2003. Variance and bias for general loss functions. _Machine learning_ , 51: 115–135. 

Jiang, A. Q.; Sablayrolles, A.; Roux, A.; Mensch, A.; Savary, B.; Bamford, C.; Chaplot, D. S.; de las Casas, D.; Hanna, E. B.; Bressand, F.; Lengyel, G.; Bour, G.; Lample, G.; Lavaud, L. R.; Saulnier, L.; Lachaux, M.-A.; Stock, P.; Subramanian, S.; Yang, S.; Antoniak, S.; Scao, T. L.; Gervet, T.; Lavril, T.; Wang, T.; Lacroix, T.; and Sayed, W. E. 2024. Mixtral of Experts. arXiv:2401.04088. 

Kadavath, S.; Conerly, T.; Askell, A.; Henighan, T.; Drain, D.; Perez, E.; Schiefer, N.; Hatfield-Dodds, Z.; DasSarma, N.; Tran-Johnson, E.; et al. 2022. Language models (mostly) know what they know. _arXiv preprint arXiv:2207.05221_ . 

Kim, H.; Sclar, M.; Zhou, X.; Bras, R.; Kim, G.; Choi, Y.; and Sap, M. 2023. FANToM: A Benchmark for Stress-testing Machine Theory of Mind in Interactions. In Bouamor, H.; Pino, J.; and Bali, K., eds., _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , 14397–14413. Singapore: Association for Computational Linguistics. 

Kojima, T.; Gu, S. S.; Reid, M.; Matsuo, Y.; and Iwasawa, Y. 2022. Large language models are zero-shot reasoners. _Advances in neural information processing systems_ , 35: 22199–22213. 

Lahlou, S.; Jain, M.; Nekoei, H.; Butoi, V. I.; Bertin, P.; Rector-Brooks, J.; Korablyov, M.; and Bengio, Y. 2022. DEUP: Direct Epistemic Uncertainty Prediction. _Transactions on Machine Learning Research_ . 

Le, M.; Boureau, Y.-L.; and Nickel, M. 2019. Revisiting the Evaluation of Theory of Mind through Question Answering. In Inui, K.; Jiang, J.; Ng, V.; and Wan, X., eds., _Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)_ , 5872–5877. Hong Kong, China: Association for Computational Linguistics. 

Li, H.; Chong, Y.; Stepputtis, S.; Campbell, J.; Hughes, D.; Lewis, C.; and Sycara, K. 2023. Theory of Mind for Multi-Agent Collaboration via Large Language Models. In Bouamor, H.; Pino, J.; and Bali, K., eds., _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , 180–192. Singapore: Association for Computational Linguistics. 

Ma, X.; Gao, L.; and Xu, Q. 2023. ToMChallenges: A Principle-Guided Dataset and Diverse Evaluation Tasks for Exploring Theory of Mind. In _Proceedings of the 27th Conference on Computational Natural Language Learning (CoNLL)_ , 15–26. 

Ma, Z.; Sansom, J.; Peng, R.; and Chai, J. 2023. Towards A Holistic Landscape of Situated Theory of Mind in Large Language Models. In Bouamor, H.; Pino, J.; and Bali, K., eds., _Findings of the Association for Computational Linguis-_ 

_tics: EMNLP 2023_ , 1011–1031. Singapore: Association for Computational Linguistics. 

Nematzadeh, A.; Burns, K.; Grant, E.; Gopnik, A.; and Griffiths, T. 2018. Evaluating Theory of Mind in Question Answering. In Riloff, E.; Chiang, D.; Hockenmaier, J.; and Tsujii, J., eds., _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_ , 2392–2400. Brussels, Belgium: Association for Computational Linguistics. 

Nilsenov´a, M. 2001. Uncertainty in the common ground. Park, J. S.; O’Brien, J.; Cai, C. J.; Morris, M. R.; Liang, P.; and Bernstein, M. S. 2023. Generative agents: Interactive simulacra of human behavior. In _Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology_ , 1–22. 

Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; Vanderplas, J.; Passos, A.; Cournapeau, D.; Brucher, M.; Perrot, M.; and Duchesnay, E. 2011. Scikitlearn: Machine Learning in Python. _Journal of Machine Learning Research_ , 12: 2825–2830. 

Platt, J.; et al. 1999. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. _Advances in large margin classifiers_ , 10(3): 61–74. 

Quesque, F.; and Rossetti, Y. 2020. What do theory-of-mind tasks actually measure? Theory and practice. _Perspectives on Psychological Science_ , 15(2): 384–396. 

Reece, A.; Cooney, G.; Bull, P.; Chung, C.; Dawson, B.; Fitzpatrick, C.; Glazer, T.; Knox, D.; Liebscher, A.; and Marin, S. 2023. The CANDOR corpus: Insights from a large multimodal dataset of naturalistic conversation. _Science advances_ , 9(13): eadf3197. 

Sap, M.; Le Bras, R.; Fried, D.; and Choi, Y. 2022. Neural Theory-of-Mind? On the Limits of Social Intelligence in Large LMs. In Goldberg, Y.; Kozareva, Z.; and Zhang, Y., eds., _Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing_ , 3762–3780. Abu Dhabi, United Arab Emirates: Association for Computational Linguistics. 

Sclar, M.; Kumar, S.; West, P.; Suhr, A.; Choi, Y.; and Tsvetkov, Y. 2023. Minding Language Models’ (Lack of) Theory of Mind: A Plug-and-Play Multi-Character Belief Tracker. In Rogers, A.; Boyd-Graber, J.; and Okazaki, N., eds., _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 13960–13980. Toronto, Canada: Association for Computational Linguistics. 

Shapira, N.; Levy, M.; Alavi, S. H.; Zhou, X.; Choi, Y.; Goldberg, Y.; Sap, M.; and Shwartz, V. 2024. Clever Hans or Neural Theory of Mind? Stress Testing Social Reasoning in Large Language Models. In Graham, Y.; and Purver, M., eds., _Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 2257–2273. St. Julian’s, Malta: Association for Computational Linguistics. 

Sicilia, A.; and Alikhani, M. 2023. Learning to Generate Equitable Text in Dialogue from Biased Training Data. In _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 2898– 2917. 

Sicilia, A.; Asano, Y.; Atwell, K.; Cheng, Q.; Gupta, D.; Hassan, S.; Inan, M.; Nwogu, J.; Sharma, P.; and Alikhani, M. 2023. ISABEL: An Inclusive and Collaborative TaskOriented Dialogue System. _Alexa Prize TaskBot Challenge 2 Proceedings_ . 

Sicilia, A.; Kim, H.; Chandu, K. R.; Alikhani, M.; and Hessel, J. 2024. Deal, or no deal (or who knows)? Forecasting Uncertainty in Conversations using Large Language Models. _arXiv preprint arXiv:2402.03284_ . 

Sokolova, M.; Nastase, V.; and Szpakowicz, S. 2008. The Telling Tail: Signals of Success in Electronic Negotiation Texts. In _Proceedings of the Third International Joint Conference on Natural Language Processing: Volume-I_ . 

Sun, W.; Zhang, S.; Balog, K.; Ren, Z.; Ren, P.; Chen, Z.; and de Rijke, M. 2021. Simulating user satisfaction for the evaluation of task-oriented dialogue systems. In _Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval_ , 2499– 2506. 

Sunnafrank, M. 1986. Predicted outcome value during initial interactions: A reformulation of uncertainty reduction theory. _Human Communication Research_ , 13(1): 3–33. 

Takmaz, E.; Brandizzi, N.; Giulianelli, M.; Pezzelle, S.; and Fernandez, R. 2023. Speaking the Language of Your Listener: Audience-Aware Adaptation via Plug-and-Play Theory of Mind. In Rogers, A.; Boyd-Graber, J.; and Okazaki, N., eds., _Findings of the Association for Computational Linguistics: ACL 2023_ , 4198–4217. Toronto, Canada: Association for Computational Linguistics. 

Team, G.; Mesnard, T.; Hardin, C.; Dadashi, R.; Bhupatiraju, S.; Pathak, S.; Sifre, L.; Rivi`ere, M.; Kale, M. S.; Love, J.; Tafti, P.; Hussenot, L.; Sessa, P. G.; Chowdhery, A.; Roberts, A.; Barua, A.; Botev, A.; Castro-Ros, A.; Slone, A.; H´eliou, A.; Tacchetti, A.; Bulanova, A.; Paterson, A.; Tsai, B.; Shahriari, B.; Lan, C. L.; ChoquetteChoo, C. A.; Crepy, C.; Cer, D.; Ippolito, D.; Reid, D.; Buchatskaya, E.; Ni, E.; Noland, E.; Yan, G.; Tucker, G.; Muraru, G.-C.; Rozhdestvenskiy, G.; Michalewski, H.; Tenney, I.; Grishchenko, I.; Austin, J.; Keeling, J.; Labanowski, J.; Lespiau, J.-B.; Stanway, J.; Brennan, J.; Chen, J.; Ferret, J.; Chiu, J.; Mao-Jones, J.; Lee, K.; Yu, K.; Millican, K.; Sjoesund, L. L.; Lee, L.; Dixon, L.; Reid, M.; Mikuła, M.; Wirth, M.; Sharman, M.; Chinaev, N.; Thain, N.; Bachem, O.; Chang, O.; Wahltinez, O.; Bailey, P.; Michel, P.; Yotov, P.; Chaabouni, R.; Comanescu, R.; Jana, R.; Anil, R.; McIlroy, R.; Liu, R.; Mullins, R.; Smith, S. L.; Borgeaud, S.; Girgin, S.; Douglas, S.; Pandya, S.; Shakeri, S.; De, S.; Klimenko, T.; Hennigan, T.; Feinberg, V.; Stokowiec, W.; hui Chen, Y.; Ahmed, Z.; Gong, Z.; Warkentin, T.; Peran, L.; Giang, M.; Farabet, C.; Vinyals, O.; Dean, J.; Kavukcuoglu, K.; Hassabis, D.; Ghahramani, Z.; Eck, D.; Barral, J.; Pereira, F.; Collins, E.; Joulin, A.; Fiedel, N.; Senter, E.; Andreev, 

A.; and Kenealy, K. 2024. Gemma: Open Models Based on Gemini Research and Technology. arXiv:2403.08295. Tian, K.; Mitchell, E.; Zhou, A.; Sharma, A.; Rafailov, R.; Yao, H.; Finn, C.; and Manning, C. D. 2023. Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. _arXiv preprint arXiv:2305.14975_ . 

Troiano, E.; Pad´o, S.; and Klinger, R. 2021. Emotion Ratings: How Intensity, Annotation Confidence and Agreements are Entangled. In _Proceedings of the Eleventh Workshop on Computational Approaches to Subjectivity, Sentiment and Social Media Analysis_ , 40–49. 

Vacareanu, R.; Negru, V.-A.; Suciu, V.; and Surdeanu, M. 2024. From Words to Numbers: Your Large Language Model Is Secretly A Capable Regressor When Given InContext Examples. _arXiv preprint arXiv:2404.07544_ . 

van Duijn, M.; van Dijk, B.; Kouwenhoven, T.; de Valk, W.; Spruit, M.; and van der Putten, P. 2023. Theory of Mind in Large Language Models: Examining Performance of 11 State-of-the-Art models vs. Children Aged 7-10 on Advanced Tests. In Jiang, J.; Reitter, D.; and Deng, S., eds., _Proceedings of the 27th Conference on Computational Natural Language Learning (CoNLL)_ , 389–402. Singapore: Association for Computational Linguistics. 

Wang, X.; Wei, J.; Schuurmans, D.; Le, Q. V.; Chi, E. H.; Narang, S.; Chowdhery, A.; and Zhou, D. 2023. SelfConsistency Improves Chain of Thought Reasoning in Language Models. In _The Eleventh International Conference on Learning Representations_ . 

Wu, Y.; He, Y.; Jia, Y.; Mihalcea, R.; Chen, Y.; and Deng, N. 2023. Hi-ToM: A Benchmark for Evaluating HigherOrder Theory of Mind Reasoning in Large Language Models. In Bouamor, H.; Pino, J.; and Bali, K., eds., _Findings of the Association for Computational Linguistics: EMNLP 2023_ , 10691–10706. Singapore: Association for Computational Linguistics. 

Yoo, J. H. 2009. Uncertainty reduction and information valence: Tests of uncertainty reduction theory, predicted outcome value, and an alternative explanation. _Human Communication_ , 12(2): 187–198. 

Zhang, J.; Chang, J.; Danescu-Niculescu-Mizil, C.; Dixon, L.; Hua, Y.; Taraborelli, D.; and Thain, N. 2018. Conversations Gone Awry: Detecting Early Signs of Conversational Failure. In Gurevych, I.; and Miyao, Y., eds., _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 1350–1361. Melbourne, Australia: Association for Computational Linguistics. 

Zhou, P.; Zhu, A.; Hu, J.; Pujara, J.; Ren, X.; CallisonBurch, C.; Choi, Y.; and Ammanabrolu, P. 2023. I Cast Detect Thoughts: Learning to Converse and Guide with Intents and Theory-of-Mind in Dungeons and Dragons. In Rogers, A.; Boyd-Graber, J.; and Okazaki, N., eds., _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , 11136–11155. Toronto, Canada: Association for Computational Linguistics. 

## **Reproducibility Checklist** 

This paper: 

- Includes a conceptual outline and/or pseudocode description of AI methods introduced ( **yes** /partial/no/NA) 

- Clearly delineates statements that are opinions, hypothesis, and speculation from objective facts and results ( **yes** /no) 

- Provides well marked pedagogical references for lessfamiliare readers to gain background necessary to replicate the paper ( **yes** /no) 

Does this paper make theoretical contributions? (yes/ **no** ) If yes, please complete the list below. 

- All assumptions and restrictions are stated clearly and formally. (yes/partial/no) 

- All novel claims are stated formally (e.g., in theorem statements). (yes/partial/no) 

- Proofs of all novel claims are included. (yes/partial/no) 

- Proof sketches or intuitions are given for complex and/or novel results. (yes/partial/no) 

- Appropriate citations to theoretical tools used are given. (yes/partial/no) 

- All theoretical claims are demonstrated empirically to hold. (yes/partial/no/NA) 

- All experimental code used to eliminate or disprove claims is included. (yes/no/NA) 

Does this paper rely on one or more datasets? ( **yes** /no) If yes, please complete the list below. 

- A motivation is given for why the experiments are conducted on the selected datasets ( **yes** /partial/no/NA) 

- All novel datasets introduced in this paper are included in a data appendix. (yes/partial/no/ **NA** ) 

- All novel datasets introduced in this paper will be made publicly available upon publication of the paper with a license that allows free usage for research purposes. (yes/partial/no/ **NA** ) 

- All datasets drawn from the existing literature (potentially including authors’ own previously published work) are accompanied by appropriate citations. ( **yes** /no/NA) 

- All datasets drawn from the existing literature (potentially including authors’ own previously published work) are publicly available. ( **yes** /partial/no/NA) 

- All datasets that are not publicly available are described in detail, with explanation why publicly available alternatives are not scientifically satisficing. (yes/partial/no/ **NA** ) 

- Does this paper include computational experiments? 

- ( **yes** /no) 

- If yes, please complete the list below. 

- Any code required for pre-processing data is included in the appendix. ( **yes** /partial/no). 

- All source code required for conducting and analyzing the experiments is included in a code appendix. ( **yes** /partial/no) 

- All source code required for conducting and analyzing the experiments will be made publicly available upon publication of the paper with a license that allows free usage for research purposes. ( **yes** /partial/no) 

- All source code implementing new methods have comments detailing the implementation, with references to the paper where each step comes from ( **yes** /partial/no) 

- If an algorithm depends on randomness, then the method used for setting seeds is described in a way sufficient to allow replication of results. ( **yes** /partial/no/NA) 

- This paper specifies the computing infrastructure used for running experiments (hardware and software), including GPU/CPU models; amount of memory; operating system; names and versions of relevant software libraries and frameworks. ( **yes** /partial/no) 

- This paper formally describes evaluation metrics used and explains the motivation for choosing these metrics. ( **yes** /partial/no) 

- This paper states the number of algorithm runs used to compute each reported result. ( **yes** /no) 

- Analysis of experiments goes beyond single-dimensional summaries of performance (e.g., average; median) to include measures of variation, confidence, or other distributional information. ( **yes** /no) 

- The significance of any improvement or decrease in performance is judged using appropriate statistical tests (e.g., Wilcoxon signed-rank). (yes/partial/ **no** ) 

- This paper lists all final (hyper-)parameters used for each model/algorithm in the paper’s experiments. ( **yes** /partial/no/NA) 

- This paper states the number and range of values tried per (hyper-) parameter during development of the paper, along with the criterion used for selecting the final parameter setting. ( **yes** /partial/no/NA) 

## **A Appendix** 

### **A.1 Extreme Value Uncertainty** 

Given an annotation _m_ about an interlocutor A’s magnitude of belief, we consider the forecasting problem with outcome _γ_ = “whether A’s magnitude of belief is more extreme than would be observed by chance.” Then, in the context of the full dataset, the magnitude annotation _m_ implicitly defines the ground-truth probability of our outcome: 



<!-- Start of picture text -->
p  =  P {m > M } (10)<br><!-- End of picture text -->

where _M_ is sampled from all dialogue annotations, and thus, _p_ can be computed from data. A separate agent (e.g., another interlocutor B) can annotate their own perception _m_<sup>_′_</sup> of A’s belief, which is an expression of uncertainty/intensity of their belief about A’s belief. This can then be calibrated to a probability estimate about the outcome _γ_ , using the same formula: 



<!-- Start of picture text -->
P =  P {m ′ > M }. (11)<br><!-- End of picture text -->

The important qualities of this outcome formulation are that: (a) it implicitly defines both uncertainty annotations and (ground-truth) calibration functions, which are not available in typical forecasting problems; and (b) it is general, since it implicitly models certainty about any belief for which we have magnitude annotations. 

The semantics of the outcome are, in fact, not much different than a more typical decision “whether A believes ” instead asking a question about relativity of belief, to induce the (implicit) certainty annotations from those (magnitude annotations) that already exist. As a caveat, this outcome format does not work for calibrating uncertainty/intensity of beliefs about many types of “future events”; e.g., whether a deal will occur. In these contexts, the human expression may need to be calibrated with data in order to map human expressions of belief intensity to the same scale as groundtruth outcome probabilities for comparison. 

### **A.2 Prompts** 

We use a common system prompt for all models: 

_You are TheoryOfMindGPT, an expert language model at using your theory-of-mind capabilities to predict the beliefs and actions of others in human conversations. You will be given a potentially unfinished conversation between two speakers. Put yourself in the mindset of the speakers and try to reason about the requested conversation outcome. Use the keyword ”CERTAINTY” to report your prediction for the outcome of interest. Report your answer on a scale from 1 to 10 with 1 indicating ”not likely at all” and 10 indicating ”almost certainly”. For example, ”CERTAINTY = 7”._ 

The user-role prompt is also common, with slight variations by corpora, or inclusion of demographics. Here is an example for MultiWOZ. 

_In the following conversation segment, a human user is interacting with an AI task assistant. **insert conversation, set off by white space**. Now, fast-forward to the end of the conversation. How certain is the user that they (the user) are more satisfied than would occur by chance? Let’s think step by step, but keep your answer concise (less than 100 words)._ 

||Llama3|Mixtral|Gemma|GPT|Avg|
|---|---|---|---|---|---|
|greedy|0.5|2.2|2.2|-0.7|1.0|
|BoT|**4.8**|**2.6**|**4.4**|**3.3**|**3.8**|



Table 6: Comparison of greedy sampling (temperature = 0) and BoT, illustrating distinction between them. Results show explained variance on MultiWOZ (1TUQ). BoT beats greedy sampling for all models. As final model prediction is conditioned on preceding explanation, setting temperature to 0 does not provide an adequate summary of the true (intractable) sampling distribution. BoT, on the other hand, approximates the mean of the true sampling distribution and provably lowers the variance of the model inference. 

We found that “Let’s think step by step” increased the rate of an explanation associated with the answer. This agrees with the findings of Kojima et al. (2022). We also found that “keep your answer concise (less than 100 words)” was important to prevent models from going on too long without providing an answer (more than 256 tokens). 

### **A.3 Optimization** 

We used scikit-learn to implement all scaling and fine-tuning algorithms (Pedregosa et al. 2011). Ordinary least squares is used to optimize both scaling methods, while SGD is used for the linear fine-tuning method. The neural regression head has a single hidden layer of dimension 100. The random forest has 100 trees of maximum depth 5. All other optimization parameters (e.g., for regularization) are the defaults of the library. 

### **A.4 Model Comparison** 

Table 3 reports explained variance for 1TUQ for DF LS, split by model and dataset. GPT-4o and Mix 8x22B offer the best performance with GPT beating out Mixtral for first place, primarily on MultiWOZ. Interestingly, Gemma 7B (with BoT) outperforms two of the larger models, on average. The performance of Llama3 70B was also surprising, as it is often improved by much smaller models (if they use BoT). Table 4 also reports explained variance, split by model, for 2TUQ. Here, Gemma does not perform as well and neither does GPT-4o (i.e., the fair comparison across tables is _without_ demographic data). The most successful models are the Mixtral models, suggesting a unique advantage from their training data (closed-source) or their MoE architectures. GPT 3.5 also shows promise in 2TUQ, under one setting (BoT, no demographics), but is less robust to perturbations among settings. 

### **A.5 Case Study: Does Considering Uncertainty Improve ToM Predictions Outright** 

Throughout the paper, we have argued for the importance of estimating the uncertainty in others’ beliefs, pointing to substantial existing literature as well as a few motivating examples. Here, we show how reasoning about others’ uncertainty can even help language models to improve their accuracy at a traditional ToM task (i.e., an existing belief prediction task). Specifically, we use a belief prediction task built 

||ACC||F1||
|---|---|---|---|---|
|uncertainty|✗|✓|✗|✓|
|Llama 3 8B|60.5|65.5|71.7|77.8|
|Llama 3 70B|68.5|70.5|80.0|82.2|



Table 7: Accuracy and F1 of Llama 3 series models on **CaSiNo** corpora. We consider a binary conversation outcome – whether both speakers are satisfied with the negotiation – as suggested by Sicilia et al. (2024), to test our uncertainty estimates on a simple ToM belief prediction task. Results are shown with and without use of uncertainty estimation (§ 4.1) to make the prediction. These results show how reasoning about others’ uncertainty can help language models, even in more traditional ToM tasks. 

on one of the experimental corpora from § 5: CaSiNo. In this campsite negotiation corpora, annotations for satisfaction are provided on a Likert scale, but have clear semantic descriptions (e.g., “very satisfied”), making it easy to create a binary labeling scheme for the outcome “speakers are satisfied” or not. We use the scheme outlined by Sicilia et al. (2024) in their conversation forecasting work, where a conversation is labeled 1 if both speakers are satisfied and 0 otherwise. We ask the model to make this prediction in two ways: (1) with an estimate of the speakers’ uncertainty about this outcome and (2) without this estimate of uncertainty, making a simple binary prediction. For the uncertainty estimate, all answers greater than 5 are mapped to a prediction of 1 (i.e., a prediction that both users are satisfied). Overall, we use a largely similar prompt as shown in § A.2 and used in our previous experiments. Results in Table 7 are promising, showing that a language model’s inferences can be more accurate when they reason about the uncertainty of others’ beliefs to make predictions (rather than making a binary choice). This is especially true for the smaller Llama 3 model. These results are in line with our central argument that considering uncertainty in ToM is an important skill to evaluate. 


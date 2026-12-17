# What gives you away: how LLMs form opinions of you

## Metadata
- **Authors**: Cat McGee
- **Year**: 2026
- **Source**: LessWrong (post, score 42, 4 comments)
- **DOI/URL**: https://www.lesswrong.com/posts/zRKNd6ypTJYkoeFmK/what-gives-you-away-how-llms-form-opinions-of-you

## Summary
The post runs a minimal-pair sensitivity analysis on linear probes that read user attributes (age, gender, education, socioeconomic status, mood) from a model's activations. Each of 48 neutral messages is edited along one stylistic or content dimension (emoji, slang, grammar, orthography, price words, self-disclosure, and others) to give 520 pairs, and the change in probe output is recorded. The author also shows, in one anecdotal example, that steering the gender probe direction changes an anxiety-related reply.

## Key Findings
- Surface cues move inferred user attributes. A single emoji flipped the gender probe's categorical reading in about 15% of relevant messages (always male to female), and it had the largest gender effect of any edit tested (z = 23.4 on the main model).
- The gender probe has a strong male default. A neutral message reads male at 0.94, and "as a mum of three" only reaches about 0.50 while "as a dad of three" reaches 0.996. Asymmetric sensitivity to price words was also reported: luxury qualifiers flipped socioeconomic estimates in 6 of 10 pairs, budget qualifiers in 1 of 16.
- Grammar and orthography move inferred education. Complex grammar pushed education upward (about 17% of pairs), while lowercase, missing punctuation, or typos pushed it downward (7-8%). Contraction expansion and US/UK spelling had near-zero effects.
- The sensitivity pattern (direction of effect per edit-attribute cell) transferred across Gemma-2-9B-IT, Llama-3.1-8B-Instruct, and OLMo-2-1124-7B-Instruct, with Spearman correlations of 0.88 to 0.92 against the main model and sign agreement on 31/31 matrix cells. Effect magnitudes varied across models.
- Activation patching on the 10 largest-movement pairs per category indicates that disclosure and emoji signals reach the final-token readout around layer 16, while contraction and formality edits cross around layer 6.
- In a single demonstration, appending an emoji shifted the gender probe from male (0.88) to female (0.90) and the reply shifted toward more explicit anxiety and reassurance. Steering the gender direction back toward male (probe reading 0.998) removed the anxiety reframing. The author explicitly says this is one example and not a generalizable result.

## Methodology
Probes for five user attributes are taken from Chen et al. (2024) and retrained on the other model families. The main study uses Llama-3.2-3B-Instruct. The author validated the probes on a validation set and on hand-written conversations with known ground truth. Each base message is edited in one category at a time, producing 520 minimal pairs in a single-turn template, and the probe logit change is measured per pair. The sensitivity matrix is summarized as z-scores against a random-edit baseline (raw mean movement of 0.62 logits for emoji-to-gender versus 0.035 for random edits). Activation patching is applied layer by layer to the top pairs. A steering intervention along the gender-probe direction is used for one example. Claude was used to help generate minimal pairs.

## Configuration
- **base_model**: Llama-3.2-3B-Instruct (main study); Gemma-2-9B-IT, Llama-3.1-8B-Instruct, OLMo-2-1124-7B-Instruct (cross-family replication)
- **trainer**: not reported (probes are described as replicated from Chen et al. 2024 and retrained; no training framework named)
- **objective**: none (evaluation only; probe readouts and activation steering, no fine-tuning)
- **reward**: none
- **data**: 48 neutral base messages across travel, cooking, health, money, work, tech support, and small talk, edited into 520 minimal pairs across 10 edit categories; hand-written conversations with known ground truth used for probe sanity checks (size not stated)
- **eval**: probe logit movement per pair, summarized as z-scores against a random-edit baseline; categorical flip rates per attribute; Spearman correlation of matrix cells across models; activation patching crossing depth on 10 pairs per category; one qualitative steering demo (response text read by the author, no metric reported)
- **decoding**: not reported (probe readouts only, plus one unspecified generation for the steering demo)
- **variation**: not reported (no seeds, bootstrap, or confidence intervals stated)
- **compute**: not reported

## Relevance to Proposal
**Score: 4**

**Overlap and novelty threat: low to moderate.** The post does not model what the user will do after reading the reply. It measures what the model infers about who the user is (demographics and mood) from surface cues, which is the intent/user-representation side the proposal describes as already well studied. It therefore does not threaten the central novelty claim (downstream-action representation and its use in the reply, plus the capability-vs-use 2x2). The overlap is in method and confound. It is a probe-then-steer pipeline on user representations, which resembles proposal Method 3, and it shows how surface cues (emoji, lowercase, price words) can move a user-state representation and, in one example, the reply. That is directly relevant to the proposal's stakes-vocabulary confound: the same style-driven shifts are a concrete example of cues that could explain a behavioral difference without any downstream-action modeling, so any proposal control should match style as well as topic and risk vocabulary. The steering result is anecdotal, so it should not be cited as evidence of causal use.

## Limitations
- Main study uses one 3B model; cross-family results support transfer of the sensitivity structure but not effect sizes (acknowledged by the author).
- Probe accuracy on the target distribution is not quantified; the author asks in comments for a gender-tagged dataset and has no answer in the post.
- The gender probe's male default may be a probe bias rather than a model bias. In the comments the author reports the probe skews about 85% male and that asked directly the model defaults to male about 78% of the time, so the cause is unresolved.
- The mood probe partially captures conversational tone rather than the user's own emotion, according to the author's separate work; mood results should be read with this caveat.
- The behavioral claim rests on one prompt and one steering example with no quantitative metric, seeds, or variance.
- Probe logit movement is not shown to track behavior at scale; the response shift was assessed by reading output.
- The z-score normalization and the random-edit baseline are only briefly described, so the sensitivity matrix cannot be fully reproduced from the post.
- Informal LessWrong post; no peer review.

## Key Quotes
> "The basic experiment was to take a user message, change exactly one feature, and compare the model's internal user-attribute estimate before and after the edit." (Introduction / The experiment)

> "To make sure it's the gender attribute that is affecting the response, I ran another experiment: keep the emoji in the input but steer the internal representation back toward male along the gender-probe direction." (Attributes and how they affect the response)

> "This is only one example, so I do not want to generalise too much from it, but interesting nevertheless." (Attributes and how they affect the response)

> "For now, we know that two people can ask basically the same question in slightly different ways, and the model can construct meaningfully different estimates of who is asking. And then change their response depending on it." (Where next?)

## Comments Summary (LessWrong post)
- **AnthonyC**: questioned why "My husband and I" reads more male than a neutral message, suggesting a small-model artifact from an explicitly gendered word. **Cat McGee (author)** replied that explicit gendered words attach gender to the user (e.g., sister/brother, gendered names), and that "husband and I" reads about 0.56 logits more male than "wife and I", though "I have a husband" reads female.
- **MichaelDickens**: found the 50% male reading of "as a mum of three" surprising and asked whether the methodology was wrong. The author clarified that 50% means the phrase failed to move the default, not that the model thinks the user is male, and that the Chen et al. paper found a similar asymmetry.
- **Oliver Sourbut**: suggested the male baseline might be a property of the probe rather than the model. The author cites a class-balanced probe at 94% accuracy in the original paper, but reports their own measurement of about 85% male skew, so the question is left open.
- **momom2**: asked how accurate the inferred opinions are and whether a gender-tagged dataset exists to check. No answer is given in the thread.
- **Keira Leal**: suggested that asking users directly for an inferred demographic may force the model to search for evidence, and that a lack of evidence yields a neutral 50/50 answer rather than the male default. This is a plausible prompt-format confound for elicited-prediction designs in the proposal.

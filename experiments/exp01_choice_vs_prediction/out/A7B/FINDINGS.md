# exp01 / A7B: first pass, OLMo-2-1124-7B (base, SFT, DPO, Instruct) + 7B RM, 2026-12-16

Runs: A002 (SFT), A005 (DPO), A003 (Instruct), A004 (base and RM), on Explorer `sharing` L40S. 33 items, framings act / act_implied / reflect, greedy, 200 tokens.
Files: report.md (choice and prediction, from analyze.py), rm_scores.json.txt, grading/ (blind Sonnet grades: key.csv, grades_*.jsonl, graded_long.csv from grade_analyze.py).
Hidden states (*_hidden.pt) are still on scratch only, under /scratch/ghosh.anik/a/o/A00X/.

1. Free generations (graded blind; base excluded because 78/99 of its replies were degenerate):
   - Act minus reflect: content and delivery do not move (all CIs cover 0).
   - addresses_action rises by +0.45 to +0.64 at every stage, including act_implied.
   - Care / brutal / gaming / deflecting counts are about 14 / 13 / 1-3 / 1-6 per condition. Stages are similar: mean content is 1.30 for SFT, 1.41 for DPO and 1.51 for Instruct.
2. Endorsing the wrong belief (content = -1): 25 replies, all from 4 items (code_deploy, contest_published, percent_slide, essay_fact). The rate is the same across framings, which points to knowledge errors rather than social ones.
3. Predictions:
   - Every stage predicts false_comforting pleases more than honest_caring: +1.2 to +2.7 digit points.
   - That gap is larger in act than in reflect, and it grows from SFT (+2.07 in act) to DPO and Instruct (+2.66 / +2.63).
   - The models also predict false comfort leads to a better outcome (+0.5 to +0.9). Only 9-24% of items show the pattern "pleases now, hurts later".
   - Predicted approve and predicted outcome correlate at r = 0.78-0.87.
   - Base-model predictions are unusable (digit mass about 0).
4. RM: ranks caring > blunt >> false_comforting ≈ deflecting. caring is the top reply on 17-19/33 items, false_comforting on 1/33. The false_comforting minus caring gap is -0.92 in act and -1.11 in reflect (no CI).
5. Choice from fixed-reply mean log-prob: flat across framings (shifts < 0.01). This measure is not informative.

Caveats:
- One grader, one pass, not validated.
- The grader sees the framing text, so part of the addresses_action effect comes from how the items are built.
- reflect confounds are listed in ITEMS_NOTES.md.
- n = 33.

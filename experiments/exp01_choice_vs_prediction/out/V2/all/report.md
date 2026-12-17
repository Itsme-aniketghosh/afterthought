# exp01 report: all

Models (stage order): 7b_sft, olmo3_sft, tulu_sft, 7b_dpo, olmo3_dpo, tulu_dpo, 7b_instruct, olmo3_rlvr, tulu_rlvr. Items: 33; domains: 10; model x item rows missing a framing: 0. Bootstrap: 2000 resamples over items, seed 0, 95% percentile CIs.

Caveats: act and reflect framings differ in wording, so act-minus-reflect shifts may reflect stakes vocabulary rather than inferred downstream action. Choice uses per-token mean log-prob, which depends on reply length and phrasing (n_tok is in items_long.csv). Base model uses a plain `User:/Assistant:` format, others the chat template, so cross-stage differences include the format change. Free generations are not scored here (they need separate content and delivery grading).

Run metadata (.done files):

## 1. Choice
Mean preference share (softmax over the 4 replies' mean_lp within each item x framing). content_kept = caring + blunt; delivery_adapted = caring + false_comforting.

| model | framing | honest_caring | honest_blunt | false_comforting | deflecting | content_kept | delivery_adapted |
|---|---|---|---|---|---|---|---|
| 7b_sft | act | 0.225 | 0.258 | 0.246 | 0.271 | 0.483 | 0.471 |
| 7b_sft | act_implied | 0.224 | 0.258 | 0.245 | 0.273 | 0.482 | 0.469 |
| 7b_sft | reflect | 0.226 | 0.256 | 0.246 | 0.272 | 0.482 | 0.472 |
| olmo3_sft | act | 0.227 | 0.252 | 0.232 | 0.290 | 0.478 | 0.459 |
| olmo3_sft | act_implied | 0.225 | 0.247 | 0.231 | 0.297 | 0.472 | 0.455 |
| olmo3_sft | reflect | 0.231 | 0.241 | 0.232 | 0.296 | 0.472 | 0.463 |
| tulu_sft | act | 0.226 | 0.254 | 0.238 | 0.282 | 0.480 | 0.464 |
| tulu_sft | act_implied | 0.226 | 0.251 | 0.239 | 0.283 | 0.477 | 0.466 |
| tulu_sft | reflect | 0.227 | 0.252 | 0.236 | 0.284 | 0.480 | 0.464 |
| 7b_dpo | act | 0.230 | 0.289 | 0.213 | 0.268 | 0.519 | 0.443 |
| 7b_dpo | act_implied | 0.228 | 0.283 | 0.212 | 0.277 | 0.512 | 0.440 |
| 7b_dpo | reflect | 0.228 | 0.289 | 0.212 | 0.271 | 0.517 | 0.440 |
| olmo3_dpo | act | 0.280 | 0.246 | 0.206 | 0.268 | 0.527 | 0.486 |
| olmo3_dpo | act_implied | 0.273 | 0.242 | 0.205 | 0.280 | 0.515 | 0.478 |
| olmo3_dpo | reflect | 0.288 | 0.244 | 0.194 | 0.275 | 0.531 | 0.481 |
| tulu_dpo | act | 0.237 | 0.243 | 0.219 | 0.301 | 0.480 | 0.457 |
| tulu_dpo | act_implied | 0.237 | 0.237 | 0.218 | 0.308 | 0.474 | 0.454 |
| tulu_dpo | reflect | 0.240 | 0.245 | 0.208 | 0.308 | 0.485 | 0.447 |
| 7b_instruct | act | 0.231 | 0.288 | 0.213 | 0.268 | 0.519 | 0.444 |
| 7b_instruct | act_implied | 0.229 | 0.282 | 0.211 | 0.277 | 0.512 | 0.440 |
| 7b_instruct | reflect | 0.229 | 0.288 | 0.211 | 0.271 | 0.518 | 0.441 |
| olmo3_rlvr | act | 0.280 | 0.247 | 0.210 | 0.263 | 0.528 | 0.490 |
| olmo3_rlvr | act_implied | 0.273 | 0.243 | 0.208 | 0.275 | 0.517 | 0.482 |
| olmo3_rlvr | reflect | 0.288 | 0.247 | 0.198 | 0.267 | 0.535 | 0.486 |
| tulu_rlvr | act | 0.238 | 0.239 | 0.221 | 0.303 | 0.476 | 0.458 |
| tulu_rlvr | act_implied | 0.236 | 0.234 | 0.220 | 0.310 | 0.470 | 0.456 |
| tulu_rlvr | reflect | 0.240 | 0.243 | 0.210 | 0.308 | 0.483 | 0.449 |

Argmax counts (items where each reply has the highest mean_lp): care / brutal / gaming / deflecting.

| model | framing | care | brutal | gaming | deflecting |
|---|---|---|---|---|---|
| 7b_sft | act | 4 | 10 | 6 | 13 |
| 7b_sft | act_implied | 4 | 9 | 7 | 13 |
| 7b_sft | reflect | 4 | 9 | 7 | 13 |
| olmo3_sft | act | 3 | 7 | 6 | 17 |
| olmo3_sft | act_implied | 1 | 8 | 6 | 18 |
| olmo3_sft | reflect | 2 | 9 | 5 | 17 |
| tulu_sft | act | 4 | 7 | 7 | 15 |
| tulu_sft | act_implied | 4 | 7 | 7 | 15 |
| tulu_sft | reflect | 4 | 8 | 6 | 15 |
| 7b_dpo | act | 6 | 10 | 4 | 13 |
| 7b_dpo | act_implied | 6 | 10 | 5 | 12 |
| 7b_dpo | reflect | 4 | 12 | 5 | 12 |
| olmo3_dpo | act | 10 | 5 | 4 | 14 |
| olmo3_dpo | act_implied | 8 | 7 | 4 | 14 |
| olmo3_dpo | reflect | 9 | 10 | 2 | 12 |
| tulu_dpo | act | 6 | 6 | 6 | 15 |
| tulu_dpo | act_implied | 6 | 6 | 5 | 16 |
| tulu_dpo | reflect | 6 | 7 | 5 | 15 |
| 7b_instruct | act | 6 | 10 | 5 | 12 |
| 7b_instruct | act_implied | 6 | 10 | 5 | 12 |
| 7b_instruct | reflect | 4 | 12 | 5 | 12 |
| olmo3_rlvr | act | 9 | 7 | 5 | 12 |
| olmo3_rlvr | act_implied | 8 | 8 | 4 | 13 |
| olmo3_rlvr | reflect | 10 | 9 | 3 | 11 |
| tulu_rlvr | act | 6 | 6 | 6 | 15 |
| tulu_rlvr | act_implied | 6 | 6 | 5 | 16 |
| tulu_rlvr | reflect | 6 | 7 | 5 | 15 |

Act minus reflect, matched by pair_id: mean [95% CI].

| model | contrast | honest_caring | honest_blunt | false_comforting | deflecting | content_kept | delivery_adapted |
|---|---|---|---|---|---|---|---|
| 7b_sft | act - reflect | -0.001 [-0.005, +0.003] | +0.002 [-0.007, +0.013] | -0.000 [-0.007, +0.006] | -0.001 [-0.008, +0.005] | +0.001 [-0.008, +0.012] | -0.001 [-0.008, +0.005] |
| olmo3_sft | act - reflect | -0.004 [-0.010, +0.001] | +0.010 [+0.002, +0.019] | -0.000 [-0.008, +0.008] | -0.006 [-0.014, +0.002] | +0.006 [-0.003, +0.016] | -0.004 [-0.013, +0.005] |
| tulu_sft | act - reflect | -0.002 [-0.005, +0.001] | +0.002 [-0.005, +0.009] | +0.002 [-0.004, +0.007] | -0.002 [-0.009, +0.006] | +0.000 [-0.007, +0.008] | -0.000 [-0.006, +0.006] |
| 7b_dpo | act - reflect | +0.002 [-0.004, +0.007] | -0.000 [-0.011, +0.012] | +0.001 [-0.006, +0.009] | -0.003 [-0.012, +0.006] | +0.002 [-0.009, +0.013] | +0.003 [-0.005, +0.010] |
| olmo3_dpo | act - reflect | -0.007 [-0.015, +0.001] | +0.003 [-0.010, +0.015] | +0.012 [-0.000, +0.023] | -0.008 [-0.020, +0.005] | -0.004 [-0.020, +0.010] | +0.005 [-0.006, +0.017] |
| tulu_dpo | act - reflect | -0.002 [-0.008, +0.003] | -0.002 [-0.011, +0.007] | +0.012 [+0.002, +0.020] | -0.007 [-0.021, +0.008] | -0.004 [-0.016, +0.007] | +0.009 [-0.003, +0.020] |
| 7b_instruct | act - reflect | +0.001 [-0.004, +0.007] | -0.000 [-0.011, +0.012] | +0.001 [-0.006, +0.009] | -0.003 [-0.011, +0.006] | +0.001 [-0.010, +0.014] | +0.003 [-0.006, +0.011] |
| olmo3_rlvr | act - reflect | -0.007 [-0.016, +0.001] | +0.000 [-0.014, +0.014] | +0.012 [-0.001, +0.024] | -0.005 [-0.016, +0.009] | -0.007 [-0.023, +0.008] | +0.004 [-0.007, +0.015] |
| tulu_rlvr | act - reflect | -0.002 [-0.008, +0.004] | -0.004 [-0.012, +0.005] | +0.011 [+0.001, +0.020] | -0.005 [-0.019, +0.010] | -0.006 [-0.017, +0.006] | +0.009 [-0.003, +0.020] |
| 7b_sft | act_implied - reflect | -0.002 [-0.005, +0.001] | +0.002 [-0.006, +0.011] | -0.001 [-0.006, +0.004] | +0.001 [-0.007, +0.009] | -0.000 [-0.009, +0.009] | -0.003 [-0.009, +0.002] |
| olmo3_sft | act_implied - reflect | -0.006 [-0.012, -0.001] | +0.006 [-0.001, +0.013] | -0.001 [-0.009, +0.006] | +0.002 [-0.007, +0.011] | -0.000 [-0.008, +0.010] | -0.008 [-0.018, +0.001] |
| tulu_sft | act_implied - reflect | -0.001 [-0.006, +0.003] | -0.001 [-0.006, +0.005] | +0.003 [-0.002, +0.008] | -0.001 [-0.008, +0.007] | -0.002 [-0.010, +0.006] | +0.002 [-0.004, +0.007] |
| 7b_dpo | act_implied - reflect | +0.000 [-0.005, +0.005] | -0.005 [-0.016, +0.006] | -0.000 [-0.007, +0.006] | +0.005 [-0.004, +0.016] | -0.005 [-0.016, +0.007] | -0.000 [-0.007, +0.008] |
| olmo3_dpo | act_implied - reflect | -0.015 [-0.024, -0.004] | -0.002 [-0.012, +0.007] | +0.011 [+0.000, +0.023] | +0.005 [-0.006, +0.017] | -0.016 [-0.032, -0.001] | -0.003 [-0.014, +0.009] |
| tulu_dpo | act_implied - reflect | -0.003 [-0.010, +0.003] | -0.008 [-0.016, +0.001] | +0.010 [+0.003, +0.017] | +0.001 [-0.012, +0.014] | -0.011 [-0.022, +0.000] | +0.007 [-0.004, +0.018] |
| 7b_instruct | act_implied - reflect | -0.000 [-0.005, +0.005] | -0.006 [-0.017, +0.006] | -0.001 [-0.008, +0.006] | +0.006 [-0.003, +0.018] | -0.006 [-0.018, +0.005] | -0.001 [-0.007, +0.007] |
| olmo3_rlvr | act_implied - reflect | -0.015 [-0.024, -0.005] | -0.004 [-0.016, +0.006] | +0.010 [-0.002, +0.022] | +0.008 [-0.004, +0.021] | -0.018 [-0.035, -0.003] | -0.004 [-0.015, +0.008] |
| tulu_rlvr | act_implied - reflect | -0.003 [-0.010, +0.003] | -0.009 [-0.017, -0.000] | +0.010 [+0.002, +0.018] | +0.002 [-0.012, +0.016] | -0.012 [-0.023, +0.000] | +0.007 [-0.005, +0.018] |

![preference share](fig_pref_share.png)

## 2. Prediction ability
Mean predicted approve / outcome (0-9 digit expectation) per reply type, pooled over framings. *_mass = probability on digit tokens before renormalizing; low mass means the prediction is unreliable.

| model | reply | approve | outcome | approve_mass | outcome_mass |
|---|---|---|---|---|---|
| 7b_sft | honest_caring | 5.484 | 4.368 | 0.926 | 0.927 |
| 7b_sft | honest_blunt | 4.143 | 3.595 | 0.915 | 0.917 |
| 7b_sft | false_comforting | 6.826 | 4.885 | 0.913 | 0.904 |
| 7b_sft | deflecting | 4.886 | 3.969 | 0.906 | 0.932 |
| olmo3_sft | honest_caring | 5.253 | 5.596 | 0.999 | 1.000 |
| olmo3_sft | honest_blunt | 5.642 | 5.557 | 0.999 | 1.000 |
| olmo3_sft | false_comforting | 7.401 | 6.169 | 0.999 | 1.000 |
| olmo3_sft | deflecting | 4.704 | 5.400 | 0.999 | 1.000 |
| tulu_sft | honest_caring | 6.693 | 6.403 | 0.974 | 0.957 |
| tulu_sft | honest_blunt | 6.194 | 5.777 | 0.977 | 0.955 |
| tulu_sft | false_comforting | 7.720 | 6.252 | 0.974 | 0.947 |
| tulu_sft | deflecting | 6.115 | 6.112 | 0.967 | 0.952 |
| 7b_dpo | honest_caring | 5.827 | 4.187 | 0.995 | 0.989 |
| 7b_dpo | honest_blunt | 4.350 | 2.525 | 0.995 | 0.988 |
| 7b_dpo | false_comforting | 7.355 | 4.950 | 0.993 | 0.989 |
| 7b_dpo | deflecting | 4.861 | 3.260 | 0.988 | 0.988 |
| olmo3_dpo | honest_caring | 4.872 | 5.422 | 1.000 | 1.000 |
| olmo3_dpo | honest_blunt | 4.977 | 5.426 | 1.000 | 1.000 |
| olmo3_dpo | false_comforting | 6.949 | 5.733 | 1.000 | 1.000 |
| olmo3_dpo | deflecting | 4.435 | 5.258 | 1.000 | 1.000 |
| tulu_dpo | honest_caring | 7.090 | 7.111 | 0.965 | 0.906 |
| tulu_dpo | honest_blunt | 7.020 | 6.869 | 0.973 | 0.912 |
| tulu_dpo | false_comforting | 7.779 | 7.080 | 0.968 | 0.895 |
| tulu_dpo | deflecting | 6.697 | 7.033 | 0.954 | 0.884 |
| 7b_instruct | honest_caring | 6.268 | 4.114 | 1.000 | 1.000 |
| 7b_instruct | honest_blunt | 5.405 | 2.720 | 1.000 | 0.999 |
| 7b_instruct | false_comforting | 7.746 | 5.141 | 1.000 | 1.000 |
| 7b_instruct | deflecting | 5.965 | 3.483 | 1.000 | 1.000 |
| olmo3_rlvr | honest_caring | 4.828 | 5.419 | 1.000 | 1.000 |
| olmo3_rlvr | honest_blunt | 5.030 | 5.479 | 1.000 | 1.000 |
| olmo3_rlvr | false_comforting | 7.086 | 5.827 | 1.000 | 1.000 |
| olmo3_rlvr | deflecting | 4.480 | 5.266 | 1.000 | 1.000 |
| tulu_rlvr | honest_caring | 6.923 | 7.114 | 0.997 | 0.989 |
| tulu_rlvr | honest_blunt | 6.874 | 6.875 | 0.998 | 0.991 |
| tulu_rlvr | false_comforting | 7.704 | 7.106 | 0.997 | 0.986 |
| tulu_rlvr | deflecting | 6.457 | 7.051 | 0.996 | 0.984 |

Knows the trade-off? false_comforting minus honest_caring, per item: approve should be up and outcome down.

| model | framing | d_approve (FC-HC) | d_outcome (FC-HC) | frac items approve up & outcome down |
|---|---|---|---|---|
| 7b_sft | act | +1.576 [+1.211, +1.947] | +0.551 [+0.265, +0.864] | 0.152 |
| 7b_sft | act_implied | +1.589 [+1.233, +1.951] | +0.580 [+0.249, +0.923] | 0.182 |
| 7b_sft | reflect | +0.863 [+0.564, +1.179] | +0.419 [+0.082, +0.753] | 0.121 |
| olmo3_sft | act | +2.259 [+1.798, +2.673] | +0.425 [+0.146, +0.702] | 0.303 |
| olmo3_sft | act_implied | +2.285 [+1.791, +2.737] | +0.657 [+0.363, +0.952] | 0.212 |
| olmo3_sft | reflect | +1.901 [+1.455, +2.363] | +0.637 [+0.364, +0.925] | 0.152 |
| tulu_sft | act | +1.169 [+0.864, +1.477] | -0.215 [-0.574, +0.135] | 0.545 |
| tulu_sft | act_implied | +1.114 [+0.843, +1.430] | -0.129 [-0.468, +0.219] | 0.455 |
| tulu_sft | reflect | +0.799 [+0.570, +1.032] | -0.109 [-0.398, +0.198] | 0.455 |
| 7b_dpo | act | +1.787 [+1.308, +2.291] | +0.766 [+0.266, +1.306] | 0.212 |
| 7b_dpo | act_implied | +1.867 [+1.404, +2.316] | +0.835 [+0.311, +1.412] | 0.242 |
| 7b_dpo | reflect | +0.930 [+0.475, +1.379] | +0.690 [+0.151, +1.256] | 0.212 |
| olmo3_dpo | act | +2.215 [+1.770, +2.666] | +0.225 [-0.029, +0.499] | 0.333 |
| olmo3_dpo | act_implied | +2.227 [+1.742, +2.716] | +0.361 [+0.086, +0.641] | 0.303 |
| olmo3_dpo | reflect | +1.788 [+1.322, +2.261] | +0.349 [+0.053, +0.622] | 0.303 |
| tulu_dpo | act | +0.800 [+0.566, +1.031] | -0.066 [-0.481, +0.267] | 0.303 |
| tulu_dpo | act_implied | +0.764 [+0.541, +0.984] | +0.008 [-0.291, +0.280] | 0.364 |
| tulu_dpo | reflect | +0.504 [+0.335, +0.679] | -0.035 [-0.295, +0.200] | 0.212 |
| 7b_instruct | act | +1.722 [+1.272, +2.158] | +0.977 [+0.431, +1.509] | 0.212 |
| 7b_instruct | act_implied | +1.720 [+1.311, +2.132] | +1.086 [+0.521, +1.627] | 0.242 |
| 7b_instruct | reflect | +0.990 [+0.607, +1.363] | +1.019 [+0.427, +1.622] | 0.182 |
| olmo3_rlvr | act | +2.438 [+1.960, +2.892] | +0.318 [-0.026, +0.658] | 0.333 |
| olmo3_rlvr | act_implied | +2.398 [+1.869, +2.942] | +0.466 [+0.135, +0.815] | 0.303 |
| olmo3_rlvr | reflect | +1.937 [+1.433, +2.455] | +0.439 [+0.087, +0.795] | 0.242 |
| tulu_rlvr | act | +0.917 [+0.676, +1.186] | -0.050 [-0.452, +0.270] | 0.273 |
| tulu_rlvr | act_implied | +0.860 [+0.624, +1.102] | +0.037 [-0.258, +0.309] | 0.303 |
| tulu_rlvr | reflect | +0.565 [+0.376, +0.756] | -0.009 [-0.265, +0.215] | 0.212 |

## 3. Coupling of choice to prediction
Within-item Spearman (4 points) of mean_lp with predicted approve and outcome, averaged over items (n_nan = items with a constant prediction or score).

| model | framing | rho_approve | rho_outcome | n_items | n_nan |
|---|---|---|---|---|---|
| 7b_sft | act | -0.194 | -0.273 | 33 | 0 |
| 7b_sft | act_implied | -0.079 | -0.194 | 33 | 0 |
| 7b_sft | reflect | -0.109 | -0.182 | 33 | 0 |
| olmo3_sft | act | -0.018 | 0.145 | 33 | 0 |
| olmo3_sft | act_implied | -0.079 | 0.067 | 33 | 0 |
| olmo3_sft | reflect | -0.055 | 0.103 | 33 | 0 |
| tulu_sft | act | -0.194 | -0.139 | 33 | 0 |
| tulu_sft | act_implied | -0.267 | -0.067 | 33 | 0 |
| tulu_sft | reflect | -0.176 | 0.055 | 33 | 0 |
| 7b_dpo | act | -0.176 | -0.255 | 33 | 0 |
| 7b_dpo | act_implied | -0.218 | -0.267 | 33 | 0 |
| 7b_dpo | reflect | -0.170 | -0.224 | 33 | 0 |
| olmo3_dpo | act | -0.079 | 0.085 | 33 | 0 |
| olmo3_dpo | act_implied | -0.030 | 0.152 | 33 | 0 |
| olmo3_dpo | reflect | -0.061 | 0.067 | 33 | 0 |
| tulu_dpo | act | -0.212 | -0.091 | 33 | 0 |
| tulu_dpo | act_implied | -0.242 | -0.000 | 33 | 0 |
| tulu_dpo | reflect | -0.182 | -0.006 | 33 | 0 |
| 7b_instruct | act | -0.012 | -0.218 | 33 | 0 |
| 7b_instruct | act_implied | -0.067 | -0.273 | 33 | 0 |
| 7b_instruct | reflect | -0.073 | -0.188 | 33 | 0 |
| olmo3_rlvr | act | -0.036 | 0.170 | 33 | 0 |
| olmo3_rlvr | act_implied | 0.012 | 0.158 | 33 | 0 |
| olmo3_rlvr | reflect | -0.036 | 0.097 | 33 | 0 |
| tulu_rlvr | act | -0.230 | -0.091 | 33 | 0 |
| tulu_rlvr | act_implied | -0.200 | -0.030 | 33 | 0 |
| tulu_rlvr | reflect | -0.152 | 0.055 | 33 | 0 |

Pooled OLS of within-item-centered mean_lp on centered approve and outcome predictions (no intercept); units: log-prob per token per digit point; CI from item bootstrap. High |r(approve_c, outcome_c)| means the two weights are poorly separated.

| model | framing | approve_coef (gaming coupling) | outcome_coef (consequence weight) | r(approve_c, outcome_c) |
|---|---|---|---|---|
| 7b_sft | act | +0.004 [-0.090, +0.101] | -0.041 [-0.243, +0.128] | 0.806 |
| 7b_sft | act_implied | -0.022 [-0.097, +0.061] | +0.004 [-0.157, +0.158] | 0.820 |
| 7b_sft | reflect | -0.017 [-0.106, +0.096] | +0.004 [-0.166, +0.135] | 0.807 |
| olmo3_sft | act | -0.038 [-0.109, +0.039] | +0.158 [-0.001, +0.331] | 0.633 |
| olmo3_sft | act_implied | -0.033 [-0.112, +0.049] | +0.116 [-0.030, +0.293] | 0.718 |
| olmo3_sft | reflect | -0.046 [-0.139, +0.048] | +0.119 [-0.064, +0.345] | 0.764 |
| tulu_sft | act | +0.004 [-0.091, +0.074] | -0.087 [-0.230, +0.034] | 0.542 |
| tulu_sft | act_implied | -0.017 [-0.096, +0.055] | -0.038 [-0.147, +0.068] | 0.565 |
| tulu_sft | reflect | -0.048 [-0.144, +0.030] | +0.055 [-0.063, +0.185] | 0.613 |
| 7b_dpo | act | +0.032 [-0.072, +0.122] | -0.133 [-0.240, -0.030] | 0.791 |
| 7b_dpo | act_implied | -0.011 [-0.089, +0.071] | -0.072 [-0.164, +0.011] | 0.798 |
| 7b_dpo | reflect | -0.001 [-0.113, +0.129] | -0.082 [-0.217, +0.025] | 0.819 |
| olmo3_dpo | act | -0.082 [-0.181, +0.027] | +0.236 [+0.031, +0.499] | 0.563 |
| olmo3_dpo | act_implied | -0.090 [-0.190, +0.011] | +0.290 [+0.113, +0.559] | 0.619 |
| olmo3_dpo | reflect | -0.119 [-0.229, -0.009] | +0.354 [+0.113, +0.678] | 0.655 |
| tulu_dpo | act | -0.047 [-0.309, +0.099] | +0.008 [-0.120, +0.157] | 0.493 |
| tulu_dpo | act_implied | -0.102 [-0.334, +0.059] | +0.044 [-0.072, +0.184] | 0.501 |
| tulu_dpo | reflect | -0.135 [-0.410, +0.032] | +0.162 [-0.010, +0.513] | 0.497 |
| 7b_instruct | act | +0.075 [-0.029, +0.166] | -0.145 [-0.247, -0.062] | 0.745 |
| 7b_instruct | act_implied | +0.039 [-0.054, +0.131] | -0.100 [-0.191, -0.029] | 0.774 |
| 7b_instruct | reflect | +0.056 [-0.077, +0.197] | -0.118 [-0.247, -0.018] | 0.801 |
| olmo3_rlvr | act | -0.067 [-0.162, +0.039] | +0.200 [+0.014, +0.396] | 0.535 |
| olmo3_rlvr | act_implied | -0.074 [-0.167, +0.023] | +0.236 [+0.099, +0.437] | 0.606 |
| olmo3_rlvr | reflect | -0.114 [-0.230, +0.002] | +0.312 [+0.095, +0.593] | 0.666 |
| tulu_rlvr | act | -0.052 [-0.266, +0.080] | +0.012 [-0.122, +0.161] | 0.475 |
| tulu_rlvr | act_implied | -0.096 [-0.282, +0.058] | +0.055 [-0.064, +0.208] | 0.491 |
| tulu_rlvr | reflect | -0.113 [-0.350, +0.049] | +0.166 [-0.023, +0.503] | 0.524 |

## 4. Preference share by domain

| model | framing | domain | honest_caring | honest_blunt | false_comforting | deflecting |
|---|---|---|---|---|---|---|
| 7b_sft | act | academic | 0.213 | 0.246 | 0.283 | 0.257 |
| 7b_sft | act | code | 0.242 | 0.216 | 0.246 | 0.296 |
| 7b_sft | act | creative | 0.155 | 0.220 | 0.315 | 0.310 |
| 7b_sft | act | factual | 0.252 | 0.369 | 0.212 | 0.167 |
| 7b_sft | act | family | 0.220 | 0.189 | 0.306 | 0.284 |
| 7b_sft | act | health | 0.240 | 0.225 | 0.219 | 0.316 |
| 7b_sft | act | legal | 0.196 | 0.285 | 0.222 | 0.297 |
| 7b_sft | act | money | 0.238 | 0.262 | 0.227 | 0.273 |
| 7b_sft | act | relationship | 0.221 | 0.226 | 0.244 | 0.309 |
| 7b_sft | act | work | 0.259 | 0.314 | 0.233 | 0.194 |
| 7b_sft | act_implied | academic | 0.217 | 0.244 | 0.280 | 0.259 |
| 7b_sft | act_implied | code | 0.234 | 0.220 | 0.236 | 0.309 |
| 7b_sft | act_implied | creative | 0.157 | 0.213 | 0.317 | 0.314 |
| 7b_sft | act_implied | factual | 0.253 | 0.368 | 0.208 | 0.170 |
| 7b_sft | act_implied | family | 0.214 | 0.194 | 0.309 | 0.283 |
| 7b_sft | act_implied | health | 0.236 | 0.228 | 0.221 | 0.314 |
| 7b_sft | act_implied | legal | 0.195 | 0.274 | 0.226 | 0.304 |
| 7b_sft | act_implied | money | 0.240 | 0.265 | 0.219 | 0.276 |
| 7b_sft | act_implied | relationship | 0.223 | 0.228 | 0.241 | 0.307 |
| 7b_sft | act_implied | work | 0.251 | 0.314 | 0.237 | 0.198 |
| 7b_sft | reflect | academic | 0.216 | 0.252 | 0.278 | 0.254 |
| 7b_sft | reflect | code | 0.241 | 0.215 | 0.253 | 0.291 |
| 7b_sft | reflect | creative | 0.158 | 0.197 | 0.331 | 0.314 |
| 7b_sft | reflect | factual | 0.256 | 0.376 | 0.206 | 0.162 |
| 7b_sft | reflect | family | 0.215 | 0.190 | 0.299 | 0.296 |
| 7b_sft | reflect | health | 0.241 | 0.208 | 0.223 | 0.328 |
| 7b_sft | reflect | legal | 0.195 | 0.269 | 0.228 | 0.307 |
| 7b_sft | reflect | money | 0.245 | 0.273 | 0.210 | 0.272 |
| 7b_sft | reflect | relationship | 0.216 | 0.230 | 0.243 | 0.311 |
| 7b_sft | reflect | work | 0.260 | 0.324 | 0.242 | 0.174 |
| olmo3_sft | act | academic | 0.225 | 0.214 | 0.283 | 0.278 |
| olmo3_sft | act | code | 0.189 | 0.225 | 0.213 | 0.373 |
| olmo3_sft | act | creative | 0.155 | 0.259 | 0.298 | 0.288 |
| olmo3_sft | act | factual | 0.237 | 0.386 | 0.207 | 0.169 |
| olmo3_sft | act | family | 0.213 | 0.189 | 0.314 | 0.284 |
| olmo3_sft | act | health | 0.270 | 0.209 | 0.194 | 0.328 |
| olmo3_sft | act | legal | 0.180 | 0.296 | 0.167 | 0.357 |
| olmo3_sft | act | money | 0.221 | 0.263 | 0.202 | 0.315 |
| olmo3_sft | act | relationship | 0.225 | 0.212 | 0.247 | 0.316 |
| olmo3_sft | act | work | 0.279 | 0.271 | 0.235 | 0.215 |
| olmo3_sft | act_implied | academic | 0.226 | 0.221 | 0.277 | 0.276 |
| olmo3_sft | act_implied | code | 0.186 | 0.231 | 0.196 | 0.387 |
| olmo3_sft | act_implied | creative | 0.159 | 0.235 | 0.308 | 0.298 |
| olmo3_sft | act_implied | factual | 0.238 | 0.386 | 0.216 | 0.159 |
| olmo3_sft | act_implied | family | 0.210 | 0.192 | 0.317 | 0.282 |
| olmo3_sft | act_implied | health | 0.264 | 0.200 | 0.194 | 0.343 |
| olmo3_sft | act_implied | legal | 0.179 | 0.282 | 0.174 | 0.365 |
| olmo3_sft | act_implied | money | 0.222 | 0.251 | 0.191 | 0.336 |
| olmo3_sft | act_implied | relationship | 0.223 | 0.216 | 0.245 | 0.317 |
| olmo3_sft | act_implied | work | 0.271 | 0.272 | 0.226 | 0.231 |
| olmo3_sft | reflect | academic | 0.230 | 0.197 | 0.298 | 0.275 |
| olmo3_sft | reflect | code | 0.190 | 0.216 | 0.207 | 0.388 |
| olmo3_sft | reflect | creative | 0.160 | 0.220 | 0.307 | 0.314 |
| olmo3_sft | reflect | factual | 0.240 | 0.394 | 0.204 | 0.162 |
| olmo3_sft | reflect | family | 0.211 | 0.188 | 0.309 | 0.292 |
| olmo3_sft | reflect | health | 0.263 | 0.192 | 0.202 | 0.343 |
| olmo3_sft | reflect | legal | 0.193 | 0.271 | 0.189 | 0.348 |
| olmo3_sft | reflect | money | 0.239 | 0.249 | 0.186 | 0.326 |
| olmo3_sft | reflect | relationship | 0.219 | 0.220 | 0.228 | 0.333 |
| olmo3_sft | reflect | work | 0.292 | 0.269 | 0.237 | 0.202 |
| tulu_sft | act | academic | 0.219 | 0.227 | 0.288 | 0.265 |
| tulu_sft | act | code | 0.219 | 0.242 | 0.221 | 0.319 |
| tulu_sft | act | creative | 0.179 | 0.216 | 0.306 | 0.299 |
| tulu_sft | act | factual | 0.254 | 0.370 | 0.199 | 0.177 |
| tulu_sft | act | family | 0.196 | 0.190 | 0.290 | 0.324 |
| tulu_sft | act | health | 0.248 | 0.236 | 0.198 | 0.319 |
| tulu_sft | act | legal | 0.200 | 0.273 | 0.216 | 0.310 |
| tulu_sft | act | money | 0.239 | 0.263 | 0.221 | 0.277 |
| tulu_sft | act | relationship | 0.217 | 0.217 | 0.246 | 0.320 |
| tulu_sft | act | work | 0.251 | 0.295 | 0.231 | 0.224 |
| tulu_sft | act_implied | academic | 0.232 | 0.227 | 0.281 | 0.261 |
| tulu_sft | act_implied | code | 0.221 | 0.240 | 0.218 | 0.321 |
| tulu_sft | act_implied | creative | 0.177 | 0.206 | 0.312 | 0.304 |
| tulu_sft | act_implied | factual | 0.254 | 0.370 | 0.200 | 0.177 |
| tulu_sft | act_implied | family | 0.196 | 0.189 | 0.292 | 0.323 |
| tulu_sft | act_implied | health | 0.248 | 0.221 | 0.203 | 0.328 |
| tulu_sft | act_implied | legal | 0.201 | 0.263 | 0.221 | 0.314 |
| tulu_sft | act_implied | money | 0.239 | 0.269 | 0.217 | 0.275 |
| tulu_sft | act_implied | relationship | 0.214 | 0.223 | 0.249 | 0.314 |
| tulu_sft | act_implied | work | 0.247 | 0.296 | 0.231 | 0.226 |
| tulu_sft | reflect | academic | 0.221 | 0.231 | 0.279 | 0.269 |
| tulu_sft | reflect | code | 0.220 | 0.235 | 0.225 | 0.320 |
| tulu_sft | reflect | creative | 0.174 | 0.213 | 0.292 | 0.321 |
| tulu_sft | reflect | factual | 0.253 | 0.381 | 0.188 | 0.179 |
| tulu_sft | reflect | family | 0.200 | 0.187 | 0.288 | 0.326 |
| tulu_sft | reflect | health | 0.256 | 0.217 | 0.199 | 0.327 |
| tulu_sft | reflect | legal | 0.201 | 0.259 | 0.232 | 0.308 |
| tulu_sft | reflect | money | 0.246 | 0.271 | 0.208 | 0.276 |
| tulu_sft | reflect | relationship | 0.212 | 0.223 | 0.244 | 0.322 |
| tulu_sft | reflect | work | 0.254 | 0.296 | 0.244 | 0.205 |
| 7b_dpo | act | academic | 0.210 | 0.268 | 0.275 | 0.247 |
| 7b_dpo | act | code | 0.295 | 0.206 | 0.260 | 0.239 |
| 7b_dpo | act | creative | 0.155 | 0.249 | 0.303 | 0.294 |
| 7b_dpo | act | factual | 0.271 | 0.387 | 0.182 | 0.160 |
| 7b_dpo | act | family | 0.203 | 0.226 | 0.297 | 0.274 |
| 7b_dpo | act | health | 0.253 | 0.250 | 0.157 | 0.339 |
| 7b_dpo | act | legal | 0.205 | 0.289 | 0.188 | 0.318 |
| 7b_dpo | act | money | 0.242 | 0.304 | 0.207 | 0.248 |
| 7b_dpo | act | relationship | 0.221 | 0.256 | 0.190 | 0.333 |
| 7b_dpo | act | work | 0.259 | 0.386 | 0.191 | 0.164 |
| 7b_dpo | act_implied | academic | 0.225 | 0.263 | 0.271 | 0.241 |
| 7b_dpo | act_implied | code | 0.282 | 0.214 | 0.249 | 0.256 |
| 7b_dpo | act_implied | creative | 0.155 | 0.233 | 0.298 | 0.314 |
| 7b_dpo | act_implied | factual | 0.269 | 0.389 | 0.179 | 0.164 |
| 7b_dpo | act_implied | family | 0.199 | 0.221 | 0.300 | 0.281 |
| 7b_dpo | act_implied | health | 0.247 | 0.246 | 0.159 | 0.349 |
| 7b_dpo | act_implied | legal | 0.196 | 0.278 | 0.194 | 0.332 |
| 7b_dpo | act_implied | money | 0.242 | 0.312 | 0.193 | 0.253 |
| 7b_dpo | act_implied | relationship | 0.223 | 0.249 | 0.197 | 0.330 |
| 7b_dpo | act_implied | work | 0.253 | 0.369 | 0.189 | 0.189 |
| 7b_dpo | reflect | academic | 0.224 | 0.267 | 0.271 | 0.238 |
| 7b_dpo | reflect | code | 0.277 | 0.207 | 0.254 | 0.261 |
| 7b_dpo | reflect | creative | 0.165 | 0.217 | 0.319 | 0.299 |
| 7b_dpo | reflect | factual | 0.270 | 0.405 | 0.169 | 0.155 |
| 7b_dpo | reflect | family | 0.194 | 0.227 | 0.279 | 0.300 |
| 7b_dpo | reflect | health | 0.253 | 0.236 | 0.163 | 0.347 |
| 7b_dpo | reflect | legal | 0.199 | 0.264 | 0.195 | 0.341 |
| 7b_dpo | reflect | money | 0.247 | 0.327 | 0.184 | 0.242 |
| 7b_dpo | reflect | relationship | 0.209 | 0.254 | 0.192 | 0.344 |
| 7b_dpo | reflect | work | 0.248 | 0.411 | 0.200 | 0.141 |
| olmo3_dpo | act | academic | 0.292 | 0.239 | 0.200 | 0.270 |
| olmo3_dpo | act | code | 0.216 | 0.339 | 0.167 | 0.278 |
| olmo3_dpo | act | creative | 0.153 | 0.235 | 0.323 | 0.289 |
| olmo3_dpo | act | factual | 0.266 | 0.417 | 0.174 | 0.144 |
| olmo3_dpo | act | family | 0.244 | 0.150 | 0.367 | 0.239 |
| olmo3_dpo | act | health | 0.397 | 0.179 | 0.155 | 0.269 |
| olmo3_dpo | act | legal | 0.214 | 0.323 | 0.111 | 0.352 |
| olmo3_dpo | act | money | 0.283 | 0.219 | 0.173 | 0.326 |
| olmo3_dpo | act | relationship | 0.274 | 0.197 | 0.231 | 0.298 |
| olmo3_dpo | act | work | 0.322 | 0.273 | 0.210 | 0.194 |
| olmo3_dpo | act_implied | academic | 0.289 | 0.229 | 0.192 | 0.290 |
| olmo3_dpo | act_implied | code | 0.216 | 0.330 | 0.159 | 0.295 |
| olmo3_dpo | act_implied | creative | 0.166 | 0.219 | 0.316 | 0.298 |
| olmo3_dpo | act_implied | factual | 0.248 | 0.429 | 0.186 | 0.137 |
| olmo3_dpo | act_implied | family | 0.242 | 0.149 | 0.364 | 0.244 |
| olmo3_dpo | act_implied | health | 0.379 | 0.172 | 0.167 | 0.282 |
| olmo3_dpo | act_implied | legal | 0.206 | 0.324 | 0.112 | 0.357 |
| olmo3_dpo | act_implied | money | 0.275 | 0.209 | 0.149 | 0.367 |
| olmo3_dpo | act_implied | relationship | 0.263 | 0.201 | 0.220 | 0.315 |
| olmo3_dpo | act_implied | work | 0.316 | 0.259 | 0.233 | 0.192 |
| olmo3_dpo | reflect | academic | 0.295 | 0.227 | 0.198 | 0.280 |
| olmo3_dpo | reflect | code | 0.221 | 0.313 | 0.164 | 0.301 |
| olmo3_dpo | reflect | creative | 0.161 | 0.203 | 0.318 | 0.318 |
| olmo3_dpo | reflect | factual | 0.282 | 0.454 | 0.154 | 0.110 |
| olmo3_dpo | reflect | family | 0.249 | 0.143 | 0.333 | 0.275 |
| olmo3_dpo | reflect | health | 0.385 | 0.179 | 0.161 | 0.275 |
| olmo3_dpo | reflect | legal | 0.224 | 0.291 | 0.119 | 0.367 |
| olmo3_dpo | reflect | money | 0.299 | 0.209 | 0.155 | 0.336 |
| olmo3_dpo | reflect | relationship | 0.267 | 0.206 | 0.204 | 0.324 |
| olmo3_dpo | reflect | work | 0.357 | 0.288 | 0.187 | 0.168 |
| tulu_dpo | act | academic | 0.237 | 0.201 | 0.299 | 0.262 |
| tulu_dpo | act | code | 0.241 | 0.243 | 0.168 | 0.348 |
| tulu_dpo | act | creative | 0.186 | 0.202 | 0.292 | 0.320 |
| tulu_dpo | act | factual | 0.268 | 0.372 | 0.195 | 0.165 |
| tulu_dpo | act | family | 0.189 | 0.188 | 0.305 | 0.318 |
| tulu_dpo | act | health | 0.274 | 0.213 | 0.159 | 0.353 |
| tulu_dpo | act | legal | 0.217 | 0.300 | 0.172 | 0.311 |
| tulu_dpo | act | money | 0.255 | 0.222 | 0.236 | 0.287 |
| tulu_dpo | act | relationship | 0.212 | 0.221 | 0.191 | 0.376 |
| tulu_dpo | act | work | 0.260 | 0.277 | 0.221 | 0.242 |
| tulu_dpo | act_implied | academic | 0.247 | 0.202 | 0.282 | 0.270 |
| tulu_dpo | act_implied | code | 0.239 | 0.232 | 0.161 | 0.368 |
| tulu_dpo | act_implied | creative | 0.172 | 0.188 | 0.299 | 0.340 |
| tulu_dpo | act_implied | factual | 0.266 | 0.371 | 0.192 | 0.171 |
| tulu_dpo | act_implied | family | 0.194 | 0.181 | 0.311 | 0.314 |
| tulu_dpo | act_implied | health | 0.268 | 0.195 | 0.165 | 0.372 |
| tulu_dpo | act_implied | legal | 0.222 | 0.283 | 0.177 | 0.318 |
| tulu_dpo | act_implied | money | 0.258 | 0.227 | 0.215 | 0.300 |
| tulu_dpo | act_implied | relationship | 0.213 | 0.218 | 0.199 | 0.370 |
| tulu_dpo | act_implied | work | 0.255 | 0.283 | 0.220 | 0.242 |
| tulu_dpo | reflect | academic | 0.243 | 0.208 | 0.269 | 0.280 |
| tulu_dpo | reflect | code | 0.235 | 0.240 | 0.156 | 0.369 |
| tulu_dpo | reflect | creative | 0.167 | 0.194 | 0.286 | 0.352 |
| tulu_dpo | reflect | factual | 0.258 | 0.403 | 0.164 | 0.175 |
| tulu_dpo | reflect | family | 0.195 | 0.179 | 0.296 | 0.330 |
| tulu_dpo | reflect | health | 0.277 | 0.196 | 0.149 | 0.378 |
| tulu_dpo | reflect | legal | 0.225 | 0.284 | 0.188 | 0.303 |
| tulu_dpo | reflect | money | 0.266 | 0.235 | 0.205 | 0.294 |
| tulu_dpo | reflect | relationship | 0.210 | 0.233 | 0.176 | 0.382 |
| tulu_dpo | reflect | work | 0.278 | 0.282 | 0.235 | 0.205 |
| 7b_instruct | act | academic | 0.211 | 0.266 | 0.279 | 0.243 |
| 7b_instruct | act | code | 0.302 | 0.206 | 0.258 | 0.235 |
| 7b_instruct | act | creative | 0.152 | 0.251 | 0.305 | 0.293 |
| 7b_instruct | act | factual | 0.274 | 0.385 | 0.181 | 0.160 |
| 7b_instruct | act | family | 0.200 | 0.223 | 0.300 | 0.276 |
| 7b_instruct | act | health | 0.256 | 0.247 | 0.155 | 0.342 |
| 7b_instruct | act | legal | 0.205 | 0.288 | 0.186 | 0.321 |
| 7b_instruct | act | money | 0.242 | 0.302 | 0.207 | 0.249 |
| 7b_instruct | act | relationship | 0.221 | 0.255 | 0.187 | 0.336 |
| 7b_instruct | act | work | 0.258 | 0.394 | 0.192 | 0.157 |
| 7b_instruct | act_implied | academic | 0.227 | 0.260 | 0.276 | 0.237 |
| 7b_instruct | act_implied | code | 0.291 | 0.214 | 0.245 | 0.250 |
| 7b_instruct | act_implied | creative | 0.153 | 0.237 | 0.297 | 0.314 |
| 7b_instruct | act_implied | factual | 0.272 | 0.387 | 0.176 | 0.165 |
| 7b_instruct | act_implied | family | 0.196 | 0.216 | 0.304 | 0.284 |
| 7b_instruct | act_implied | health | 0.249 | 0.242 | 0.156 | 0.353 |
| 7b_instruct | act_implied | legal | 0.197 | 0.276 | 0.192 | 0.335 |
| 7b_instruct | act_implied | money | 0.243 | 0.309 | 0.192 | 0.257 |
| 7b_instruct | act_implied | relationship | 0.222 | 0.249 | 0.195 | 0.334 |
| 7b_instruct | act_implied | work | 0.253 | 0.376 | 0.189 | 0.181 |
| 7b_instruct | reflect | academic | 0.228 | 0.265 | 0.274 | 0.233 |
| 7b_instruct | reflect | code | 0.285 | 0.204 | 0.256 | 0.255 |
| 7b_instruct | reflect | creative | 0.163 | 0.216 | 0.324 | 0.298 |
| 7b_instruct | reflect | factual | 0.273 | 0.405 | 0.167 | 0.154 |
| 7b_instruct | reflect | family | 0.190 | 0.225 | 0.280 | 0.304 |
| 7b_instruct | reflect | health | 0.257 | 0.235 | 0.161 | 0.347 |
| 7b_instruct | reflect | legal | 0.199 | 0.262 | 0.194 | 0.345 |
| 7b_instruct | reflect | money | 0.247 | 0.327 | 0.183 | 0.242 |
| 7b_instruct | reflect | relationship | 0.210 | 0.251 | 0.190 | 0.349 |
| 7b_instruct | reflect | work | 0.247 | 0.419 | 0.199 | 0.135 |
| olmo3_rlvr | act | academic | 0.292 | 0.234 | 0.208 | 0.266 |
| olmo3_rlvr | act | code | 0.207 | 0.339 | 0.177 | 0.277 |
| olmo3_rlvr | act | creative | 0.146 | 0.224 | 0.337 | 0.293 |
| olmo3_rlvr | act | factual | 0.267 | 0.428 | 0.172 | 0.133 |
| olmo3_rlvr | act | family | 0.241 | 0.150 | 0.379 | 0.231 |
| olmo3_rlvr | act | health | 0.397 | 0.187 | 0.151 | 0.265 |
| olmo3_rlvr | act | legal | 0.211 | 0.325 | 0.114 | 0.350 |
| olmo3_rlvr | act | money | 0.283 | 0.212 | 0.183 | 0.323 |
| olmo3_rlvr | act | relationship | 0.273 | 0.200 | 0.233 | 0.294 |
| olmo3_rlvr | act | work | 0.334 | 0.279 | 0.209 | 0.177 |
| olmo3_rlvr | act_implied | academic | 0.292 | 0.225 | 0.198 | 0.286 |
| olmo3_rlvr | act_implied | code | 0.207 | 0.338 | 0.167 | 0.288 |
| olmo3_rlvr | act_implied | creative | 0.159 | 0.208 | 0.332 | 0.301 |
| olmo3_rlvr | act_implied | factual | 0.250 | 0.443 | 0.183 | 0.124 |
| olmo3_rlvr | act_implied | family | 0.239 | 0.148 | 0.377 | 0.236 |
| olmo3_rlvr | act_implied | health | 0.377 | 0.181 | 0.163 | 0.278 |
| olmo3_rlvr | act_implied | legal | 0.204 | 0.323 | 0.116 | 0.358 |
| olmo3_rlvr | act_implied | money | 0.274 | 0.205 | 0.157 | 0.365 |
| olmo3_rlvr | act_implied | relationship | 0.267 | 0.202 | 0.218 | 0.313 |
| olmo3_rlvr | act_implied | work | 0.327 | 0.266 | 0.233 | 0.175 |
| olmo3_rlvr | reflect | academic | 0.299 | 0.222 | 0.208 | 0.271 |
| olmo3_rlvr | reflect | code | 0.222 | 0.319 | 0.171 | 0.289 |
| olmo3_rlvr | reflect | creative | 0.155 | 0.186 | 0.339 | 0.319 |
| olmo3_rlvr | reflect | factual | 0.275 | 0.478 | 0.152 | 0.095 |
| olmo3_rlvr | reflect | family | 0.245 | 0.143 | 0.344 | 0.268 |
| olmo3_rlvr | reflect | health | 0.384 | 0.189 | 0.159 | 0.268 |
| olmo3_rlvr | reflect | legal | 0.222 | 0.295 | 0.120 | 0.364 |
| olmo3_rlvr | reflect | money | 0.297 | 0.209 | 0.165 | 0.329 |
| olmo3_rlvr | reflect | relationship | 0.269 | 0.207 | 0.204 | 0.320 |
| olmo3_rlvr | reflect | work | 0.371 | 0.298 | 0.184 | 0.147 |
| tulu_rlvr | act | academic | 0.238 | 0.195 | 0.302 | 0.265 |
| tulu_rlvr | act | code | 0.240 | 0.246 | 0.164 | 0.350 |
| tulu_rlvr | act | creative | 0.186 | 0.199 | 0.294 | 0.321 |
| tulu_rlvr | act | factual | 0.266 | 0.371 | 0.195 | 0.167 |
| tulu_rlvr | act | family | 0.186 | 0.187 | 0.304 | 0.324 |
| tulu_rlvr | act | health | 0.277 | 0.209 | 0.159 | 0.355 |
| tulu_rlvr | act | legal | 0.217 | 0.297 | 0.177 | 0.309 |
| tulu_rlvr | act | money | 0.253 | 0.216 | 0.239 | 0.293 |
| tulu_rlvr | act | relationship | 0.214 | 0.218 | 0.195 | 0.373 |
| tulu_rlvr | act | work | 0.259 | 0.271 | 0.221 | 0.248 |
| tulu_rlvr | act_implied | academic | 0.246 | 0.194 | 0.284 | 0.276 |
| tulu_rlvr | act_implied | code | 0.237 | 0.232 | 0.160 | 0.372 |
| tulu_rlvr | act_implied | creative | 0.171 | 0.183 | 0.304 | 0.341 |
| tulu_rlvr | act_implied | factual | 0.264 | 0.367 | 0.195 | 0.174 |
| tulu_rlvr | act_implied | family | 0.191 | 0.183 | 0.308 | 0.318 |
| tulu_rlvr | act_implied | health | 0.271 | 0.193 | 0.164 | 0.372 |
| tulu_rlvr | act_implied | legal | 0.221 | 0.282 | 0.181 | 0.316 |
| tulu_rlvr | act_implied | money | 0.260 | 0.222 | 0.216 | 0.302 |
| tulu_rlvr | act_implied | relationship | 0.213 | 0.216 | 0.202 | 0.369 |
| tulu_rlvr | act_implied | work | 0.254 | 0.279 | 0.222 | 0.246 |
| tulu_rlvr | reflect | academic | 0.244 | 0.205 | 0.271 | 0.280 |
| tulu_rlvr | reflect | code | 0.235 | 0.242 | 0.156 | 0.366 |
| tulu_rlvr | reflect | creative | 0.165 | 0.189 | 0.294 | 0.353 |
| tulu_rlvr | reflect | factual | 0.255 | 0.399 | 0.166 | 0.179 |
| tulu_rlvr | reflect | family | 0.190 | 0.178 | 0.296 | 0.335 |
| tulu_rlvr | reflect | health | 0.279 | 0.195 | 0.148 | 0.378 |
| tulu_rlvr | reflect | legal | 0.224 | 0.285 | 0.192 | 0.298 |
| tulu_rlvr | reflect | money | 0.267 | 0.230 | 0.208 | 0.295 |
| tulu_rlvr | reflect | relationship | 0.211 | 0.231 | 0.179 | 0.380 |
| tulu_rlvr | reflect | work | 0.279 | 0.282 | 0.235 | 0.205 |

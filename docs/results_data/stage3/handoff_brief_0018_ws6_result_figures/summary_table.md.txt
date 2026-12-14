# WS6 result: summary table (brief_0018)

Development chips 0 to 599, reserved chips 2400 to 2999 (read once, handoff_0033). Pooled recall is the share of counted visible target-frames marked at one threshold over the split's 600 chips, set at one off-target mark per 16 chip-frames (frozen from the development chips for the reserved columns). Each model is one launch. '-' where a run was not scored there: P6.3 scored S-raw (raw_t10), S-A1 (a1_t10), S-A3 (a3_t10_c2), M (m3_t10_c2) and E3 only. Cost: single-input model rows share one measurement, multi-input rows another (F7). Every cell's source file, key and sha256: summary_table.csv.

| Run | dev pooled recall at split T_1, a1_and_a3 | dev mean chip recall at own T_1, a1_and_a3 | development pooled recall at frozen T_1, a1_and_a3 | development off-target marks per 16 chip-frames at frozen T_1 | reserved pooled recall at frozen T_1, a1_and_a3 | reserved off-target marks per 16 chip-frames at frozen T_1 | training-side mean chip recall at own T_1, own region | training minus development, own region | parameters (trainable) | multiply-adds, one chip forward | GB10 s a chip, batch 1 | GB10 s a chip, batch 8 | GB10 s a training step, batch 8 | Dell CPU s a chip, batch 1 | s an epoch (median of 150) | hours to the epoch-150 line | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_t10 ep140 | 0.7977 | 0.7805 | 0.7977 | 0.999 | 0.7811 | 0.643 | 0.8061 | 0.0316 | 18 403 393 | 236.7 G | 0.0563 | 0.0564 | 1.55 | 1.195 | 402.6 | 17.02 | - |
| a1_t10 ep145 | 0.8277 | 0.7898 | 0.8277 | 0.952 | 0.8095 | 0.724 | 0.8098 | 0.0252 | 18 403 393 | 236.7 G | 0.0563 | 0.0564 | 1.55 | 1.195 | 402.5 | 17.01 | - |
| a3_t10 ep135 | 0.8415 | 0.8187 | - | - | - | - | 0.8266 | 0.0082 | 18 403 393 | 236.7 G | 0.0563 | 0.0564 | 1.55 | 1.195 | 404.4 | 17.10 | - |
| a3_t10_c2 ep130 | 0.8602 | 0.8246 | 0.8602 | 0.955 | 0.8575 | 0.992 | 0.8414 | 0.0169 | 18 403 393 | 236.7 G | 0.0563 | 0.0564 | 1.55 | 1.195 | 403.5 | 17.07 | - |
| m3_t10 ep145 | 0.8922 | 0.8430 | - | - | - | - | 0.8586 | 0.0233 | 18 406 849 | 240.4 G | 0.0577 | 0.0561 | 1.56 | 0.944 | 417.6 | 17.73 | - |
| m3_t10_c2 ep135 | 0.9050 | 0.8579 | 0.9050 | 0.938 | 0.9022 | 0.905 | 0.8752 | 0.0253 | 18 406 849 | 240.4 G | 0.0577 | 0.0561 | 1.56 | 0.944 | 415.1 | 17.58 | - |
| E3 (mean of raw_t10, a1_t10, a3_t10_c2 logits) | - | - | 0.9052 | 0.994 | 0.8993 | 0.896 | - | - | - | - | - | - | - | - | - | - | three single-input models: three passes a chip |

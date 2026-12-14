# Per-chip check over `a1_and_a3`, development chips

Mean chip recall at own T_1 over chips with a counted target-frame in every run.

| Layers | Chips | m3_t10 | raw_t10 | a3_t10 | a3_t10_c2 | better of raw_t10,a3_t10 | better of m3_t10,a3_t10 | better of m3_t10,raw_t10 |
|---|---|---|---|---|---|---|---|---|
| all | 436 | 0.8430 | 0.7805 | 0.8187 | 0.8246 | 0.8441 | 0.8570 | 0.8554 |
| 0 | 85 | 0.9961 | 0.9634 | 0.9856 | 0.9836 | 0.9912 | 0.9967 | 0.9971 |
| 1 | 177 | 0.8906 | 0.8379 | 0.8782 | 0.8867 | 0.9017 | 0.9072 | 0.9064 |
| 2 | 174 | 0.7196 | 0.6327 | 0.6765 | 0.6839 | 0.7136 | 0.7376 | 0.7344 |

Chips led on by more than 0.05:

- all layers, m3_t10_vs_raw_t10: m3_t10_leads 137, raw_t10_leads 22, within 277, mean_difference 0.06245721754719121
- all layers, m3_t10_vs_a3_t10: m3_t10_leads 92, a3_t10_leads 33, within 311, mean_difference 0.024284437304089038
- all layers, m3_t10_vs_a3_t10_c2: m3_t10_leads 78, a3_t10_c2_leads 41, within 317, mean_difference 0.01832020127342976
- all layers, raw_t10_vs_a3_t10: raw_t10_leads 59, a3_t10_leads 108, within 269, mean_difference -0.038172780243102174
- all layers, raw_t10_vs_a3_t10_c2: raw_t10_leads 43, a3_t10_c2_leads 122, within 271, mean_difference -0.044137016273761445
- all layers, a3_t10_vs_a3_t10_c2: a3_t10_leads 26, a3_t10_c2_leads 44, within 366, mean_difference -0.005964236030659277
- 0 layers, m3_t10_vs_raw_t10: m3_t10_leads 10, raw_t10_leads 0, within 75, mean_difference 0.03265588432897606
- 0 layers, m3_t10_vs_a3_t10: m3_t10_leads 6, a3_t10_leads 0, within 79, mean_difference 0.010477396005065743
- 0 layers, m3_t10_vs_a3_t10_c2: m3_t10_leads 4, a3_t10_c2_leads 0, within 81, mean_difference 0.012500621092424507
- 0 layers, raw_t10_vs_a3_t10: raw_t10_leads 3, a3_t10_leads 6, within 76, mean_difference -0.022178488323910315
- 0 layers, raw_t10_vs_a3_t10_c2: raw_t10_leads 1, a3_t10_c2_leads 8, within 76, mean_difference -0.020155263236551542
- 0 layers, a3_t10_vs_a3_t10_c2: a3_t10_leads 1, a3_t10_c2_leads 2, within 82, mean_difference 0.0020232250873587656
- 1 layers, m3_t10_vs_raw_t10: m3_t10_leads 54, raw_t10_leads 8, within 115, mean_difference 0.05273376489574767
- 1 layers, m3_t10_vs_a3_t10: m3_t10_leads 31, a3_t10_leads 16, within 130, mean_difference 0.012392685082148459
- 1 layers, m3_t10_vs_a3_t10_c2: m3_t10_leads 23, a3_t10_c2_leads 18, within 136, mean_difference 0.003951816991395976
- 1 layers, raw_t10_vs_a3_t10: raw_t10_leads 20, a3_t10_leads 46, within 111, mean_difference -0.04034107981359921
- 1 layers, raw_t10_vs_a3_t10_c2: raw_t10_leads 13, a3_t10_c2_leads 50, within 114, mean_difference -0.0487819479043517
- 1 layers, a3_t10_vs_a3_t10_c2: a3_t10_leads 10, a3_t10_c2_leads 18, within 149, mean_difference -0.008440868090752483
- 2 layers, m3_t10_vs_raw_t10: m3_t10_leads 73, raw_t10_leads 14, within 87, mean_difference 0.08690643848313256
- 2 layers, m3_t10_vs_a3_t10: m3_t10_leads 55, a3_t10_leads 17, within 102, mean_difference 0.04312603876213768
- 2 layers, m3_t10_vs_a3_t10_c2: m3_t10_leads 51, a3_t10_c2_leads 23, within 100, mean_difference 0.035779214683231066
- 2 layers, raw_t10_vs_a3_t10: raw_t10_leads 36, a3_t10_leads 56, within 82, mean_difference -0.04378039972099488
- 2 layers, raw_t10_vs_a3_t10_c2: raw_t10_leads 29, a3_t10_c2_leads 64, within 81, mean_difference -0.05112722379990149
- 2 layers, a3_t10_vs_a3_t10_c2: a3_t10_leads 15, a3_t10_c2_leads 24, within 135, mean_difference -0.0073468240789066105

Coverage:

- S3_m3_t10 counts 5907 target-frames (0.0744 of its 79357) that S3_a3_t10 does not; S3_m3_t10's recall on them 0.8357880480785509 at split T_1 6.200000000000003, 0.8273235144743525 at chip own T_1
- S3_m3_t10 counts 5907 target-frames (0.0744 of its 79357) that S3_a3_t10_c2 does not; S3_m3_t10's recall on them 0.8357880480785509 at split T_1 6.200000000000003, 0.8273235144743525 at chip own T_1
- S3_raw_t10 counts 5907 target-frames (0.0744 of its 79357) that S3_a3_t10 does not; S3_raw_t10's recall on them 0.7255798205518876 at split T_1 8.0, 0.7668867445403759 at chip own T_1
- S3_raw_t10 counts 5907 target-frames (0.0744 of its 79357) that S3_a3_t10_c2 does not; S3_raw_t10's recall on them 0.7255798205518876 at split T_1 8.0, 0.7668867445403759 at chip own T_1
- S3_a3_t10 counts 0 target-frames (0.0000 of its 73450) that S3_a3_t10_c2 does not; S3_a3_t10's recall on them None at split T_1 6.900000000000002, None at chip own T_1
- S3_a3_t10_c2 counts 0 target-frames (0.0000 of its 73450) that S3_a3_t10 does not; S3_a3_t10_c2's recall on them None at split T_1 7.100000000000001, None at chip own T_1

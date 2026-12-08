# Baselines: 5 published ways to use (or not use) a calculator

Every row uses the same 84k-parameter transformer, the same supervised starts and the same 500 report problems (`testbed/grpo.py --tool 1`). Rows 1, 2 and 4 come from the RL-trained model of each run (`pass_force_nocall`, `pass_force_call`, `pass`); row 3 is the start before RL (`pass0`); row 5 is computed from the start's own accuracy. Scores below are for the mid start (own accuracy 0.69, 10% call demos) at calculator error 0.1; Table 1 of the paper has eight settings.

| # | Method | Source | What it does here | pass, mid start, e = 0.1 |
|---|---|---|---|---|
| 1 | No tool, plain GRPO | Shao et al. 2024, arXiv:2402.03300 | decision token forced to "no call" | 0.75 |
| 2 | Always call the calculator | Schick et al. 2023 (Toolformer), arXiv:2302.04761 | decision token forced to "call" | 0.84 |
| 3 | Tool-use imitation only | Gou et al. 2023 (ToRA), arXiv:2309.17452 | supervised start, no RL | 0.69 |
| 4 | Outcome-reward RL with the tool | Feng et al. 2025 (ReTool), arXiv:2504.11536 | GRPO, model chooses to call (call rate 0.66) | 0.81 |
| 5 | Call and verify the tool output | Sun et al. 2024, arXiv:2406.19228 | computed: (1 - e) + e × own accuracy | 0.97 |

RL (row 4) ends within 0.05 of the better of rows 1 and 2 in all 32 runs; row 5 stays 0.05-0.20 above it whenever e > 0.

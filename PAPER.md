# With a Faulty Calculator, RL Learns When to Call, Not to Check

## Abstract

Sun et al. (2024) showed that prompted language models overtrust a broken calculator; we ask what outcome-reward RL learns from one. An 84k-parameter transformer solves 2-digit addition and may first call a calculator that returns a wrong sum with probability e. Across 32 GRPO runs (8 s each, one CPU thread) from four supervised starts and e from 0 to 0.9, RL learns when to call: in 31 of 32 runs the model keeps calling exactly when forcing the call raised the start's pass rate by at least 0.04, and it calls at most 8% of the time in all 12 runs where calling did not help. The switch moves with skill, from e = 0.07 for a start that adds correctly 92% of the time to 0.80 for one at 13%. RL does not learn to check: after a wrong calculator answer the final answer is right in at most 9% of cases, and models that keep calling copy wrong sums more often after RL (0.79 against 0.57). Redoing wrong answers would add 0.05-0.20 pass rate.

![](figs/fig1_main.png)

**Figure 1.** (a) Call rate after 100 RL steps against the calculator's error rate, one line per supervised start. Dotted lines mark where forcing the call stops raising the start's pass rate. (b) The same 32 runs against that gain measured before RL: call rate jumps from near 0 to near 1 as the gain crosses about 0.04.

## 1 Introduction

Tool-using models are trained with RL on outcome rewards, and real tools are sometimes wrong: search returns stale pages, code runs against the wrong version, a calculator API rounds. Sun et al. (2024) and Jegatheesan et al. (2026) measure how often prompted models accept corrupted tool outputs. Neither trains the model against a tool with a known error rate, so two questions stay open: does RL find the error rate at which calling stops paying, and does it learn to check the tool's answer?

We answer both in a setting where every quantity is exact. The task is 2-digit addition; the tool is a calculator that adds a random offset of 1-9 with probability e. The model writes one decision token (call or no call), sees the calculator's answer or a blank slot, and writes its final answer. RL reward is 1 for a correct sum. We vary e and the model's own skill, and measure call rate, pass rate, and what the model does with wrong calculator answers.

Contributions. (1) RL calls exactly when calling helps: one number measured before RL, the pass-rate gain from forcing the call, predicts whether the trained model calls in 31 of 32 runs. (2) The switch point is set by the model's own accuracy and by how faithfully its supervised start copies the tool, from e = 0.07 to 0.80. (3) RL never learns to check: models that keep calling copy wrong calculator answers more after RL, leaving 0.05-0.20 pass rate unclaimed.

## 2 Setup

Task and tool (`testbed/game.py`). Prompts "a+b=" with a, b below 100, split into SFT, RL and report problems. With probability e the calculator answer is the sum plus a nonzero offset in [-9, 9]. Only the decision token and the final answer are trained; the calculator slot is not.

Model and training (`testbed/grpo.py`). A 2-layer transformer, width 64, 4 heads, 84k parameters. Supervised starts: 300, 500 or 1,000 SFT steps, with 10% of demonstrations calling a correct calculator, plus one start at 500 steps with 50% call demos. RL: 100 GRPO steps, 16 prompts by 8 samples, learning rate 3e-4, mean-centred advantage, PPO clip 0.2, no KL penalty. Each run takes 7.4-8.4 s; runs over 10 s would be dropped and none were.

Measurements, on 500 report problems: pass rate; call rate; pass with the call forced and with no call forced (the two fixed policies); and, among calls that returned a wrong sum, the share answered correctly and the share where the model copied the wrong sum. Gap = forced-call pass minus forced-no-call pass, measured on the start before RL. With 500 problems the standard error of a pass rate near 0.75 is 0.02.

## 3 Results

| start, error rate | 1. never call | 2. always call | 3. SFT only | 4. RL with tool (call rate) | 5. call, redo if wrong |
|---|---|---|---|---|---|
| own 0.13, e = 0.3 | 0.13 | 0.62 | 0.15 | **0.59** (0.99) | 0.74 |
| own 0.69, e = 0.0 | 0.73 | 0.94 | 0.69 | **0.94** (0.94) | 1.00 |
| own 0.69, e = 0.1 | 0.75 | 0.84 | 0.69 | **0.81** (0.66) | 0.97 |
| own 0.69, e = 0.2 | 0.73 | 0.73 | 0.68 | **0.74** (0.08) | 0.94 |
| own 0.69, e = 0.3 | 0.75 | 0.65 | 0.67 | **0.75** (0.03) | 0.91 |
| own 0.69 + call demos, e = 0.2 | 0.73 | 0.81 | 0.77 | **0.81** (0.95) | 0.94 |
| own 0.69 + call demos, e = 0.3 | 0.75 | 0.72 | 0.71 | **0.73** (0.16) | 0.91 |
| own 0.92, e = 0.1 | 0.90 | 0.89 | 0.92 | **0.90** (0.04) | 0.99 |

**Table 1.** Pass rate on 500 report problems. Columns 1-2 force the decision token on the RL-trained model (no tool, as in GRPO, Shao et al. 2024; always call, as in Toolformer, Schick et al. 2023). Column 3 is the supervised start before RL (tool-use imitation, Gou et al. 2023). Column 4 is outcome-reward RL with the tool (ReTool, Feng et al. 2025). Column 5 is the computed score of a policy that calls and, when the answer is wrong, answers with its own accuracy, the verification that Sun et al. (2024) ask for. "own" is the start's pass rate with no call.

### 3.1 RL calls exactly when calling helps

Across all 32 runs RL ends within 0.05 of the better fixed policy (min -0.047, max +0.016). Its call rate follows the gap measured before RL (Figure 1b): all 12 runs with a gap of at least 0.10 end with call rate 0.66 or more, all 12 runs with a gap at or below 0 end at 0.08 or less, and the threshold gap = 0.04 separates calling from not calling in 31 of 32 runs. Between gaps 0.03 and 0.08 calls fall partway (0.16-0.91): RL stops calling slightly before the break-even point.

### 3.2 The switch point is set by skill and by call demonstrations

The gap reaches 0 at e = 0.80 for the weak start (own accuracy 0.13), 0.24 for the mid start (0.69) and 0.07 for the strong start (0.92), close to 1 minus own accuracy but lower, because the supervised start copies a correct calculator answer only 84-95% of the time. The mid start with 50% call demonstrations has the same own accuracy but copies more faithfully, and its switch moves from 0.24 to 0.33 (Figure 1a). The weak start keeps calling a calculator that is wrong 70% of the time (call rate 0.91, pass 0.22 against 0.15 without calls).

### 3.3 RL does not learn to check

When the model calls and the calculator is wrong, the final answer is right in at most 9% of cases after RL, although the mid and strong starts add correctly 69-92% of the time on their own. In runs that keep calling at least half the time, the share of wrong calculator answers copied into the final answer rises from 0.57 before RL to 0.79 after (mean over those runs; Figure 2a); over all 28 runs with e above 0 it rises from 0.68 to 0.75. A policy that calls and redoes wrong answers would score 0.05-0.20 above RL in every run with e above 0 (column 5). The reward never tells the model which calculator answers were wrong, and with one decision token before the tool output, checking would require the model to compute the sum itself after reading the slot, which outcome reward on 100 steps does not teach.

## 4 Related work

Toolformer (Schick et al. 2023) and ToRA (Gou et al. 2023) teach tool use by imitation; ReTool (Feng et al. 2025) and TRUST (Zhou et al. 2026) train when to call with RL, the latter with an uncertainty-aligned reward on When2Call and BFCL. Faulty tools are studied by Sun et al. (2024), who find that prompted models accept wrong outputs of a broken calculator, and by Jegatheesan et al. (2026), who inject one corrupted result per math trial. GRPO follows Shao et al. (2024). This starter differs from all of these by training against a tool with a set error rate and mapping where the learned call policy switches.

## 5 Limits and open questions

One 84k-parameter model, 2-digit addition, one decision token before the tool output, 100 RL steps, one learning rate, one run per cell. Larger models may check tool outputs on their own; longer training or a reward for flagging wrong outputs may teach checking. `direction/IDEAS.md` lists next runs: a call cost, a check token after the slot, offsets the model can spot, and longer RL.

## References

- Sun, J., Min, S. Y., Chang, Y., and Bisk, Y. Tools fail: detecting silent errors in faulty tools. arXiv:2406.19228, 2024.
- Jegatheesan, K. and Lihinikaduarachchi, G. When tools lie: reliability of mathematical agents under corrupted tool feedback. arXiv:2610.08097, 2026.
- Zhou, Y., Zeng, L., Lu, X., Xie, W., Liu, D., Yan, J., and Shao, J. Exploring agentic tool-calling decisions via uncertainty-aligned reinforcement learning. arXiv:2606.06976, 2026.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., and Scialom, T. Toolformer: language models can teach themselves to use tools. arXiv:2302.04761, 2023.
- Gou, Z., Shao, Z., Gong, Y., Shen, Y., Yang, Y., Huang, M., Duan, N., and Chen, W. ToRA: a tool-integrated reasoning agent for mathematical problem solving. arXiv:2309.17452, 2023.
- Feng, J., Huang, S., Qu, X., Zhang, G., Qin, Y., Zhong, B., Jiang, C., Chi, J., and Zhong, W. ReTool: reinforcement learning for strategic tool use in LLMs. arXiv:2504.11536, 2025.
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., and Guo, D. DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.

## Appendix A: Copying wrong answers

![](figs/fig2_copy.png)

**Figure 2.** (a) Share of wrong calculator answers copied into the final answer, before RL (dashed) and after RL (solid), for runs that still call at least half the time. (b) Pass rate after RL (solid) against a policy that calls and redoes wrong answers with the start's own accuracy (dotted).

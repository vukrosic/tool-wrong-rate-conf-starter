# Research direction

- Question (one sentence): When a calculator is wrong at a known rate, what does outcome-reward RL teach a model about calling it and about trusting its answer?
- One-sentence result: RL calls exactly when forcing the call helped the start (31 of 32 runs), so the switch error rate moves from 0.07 to 0.80 with the model's own skill, but it never learns to check the answer and copies wrong sums more after RL.
- Findings (numbers, runs, how they were checked): 32 runs under 10 s (7.4-8.4 s): starts at 300/500/1,000 SFT steps with 10% call demos and 500 steps with 50%, calculator error 0-0.9, 100 GRPO steps, 500 report problems. Gap before RL >= 0.10: call rate >= 0.66 in 12/12 runs; gap <= 0: call rate <= 0.08 in 12/12. RL pass within -0.047/+0.016 of the better fixed policy. Right after a wrong calculator answer: <= 0.09. Copy rate of wrong answers in runs that keep calling 0.57 -> 0.79. 12 runs rerun by `reproduce.sh`.
- Who it is for (one sentence): Anyone training tool-using models with RL on tools that are sometimes wrong.
- What is not shown yet: larger models, longer RL, a call cost, a check step after the tool output, tools whose errors are easy to spot.

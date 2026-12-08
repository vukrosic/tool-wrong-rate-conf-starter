# Open questions

Each run takes about 8 s on one CPU thread. Base command: `python3 testbed/grpo.py --tool 1 --sft 500 --sft_tool_frac 0.1 --tool_err 0.1 --neval 500 --tag NAME --out runs/ideas.jsonl`.

1. **Call cost.** `--tool_cost 0.05`: does the switch point move by exactly the cost, as the gap rule predicts?
2. **Longer RL.** `--steps 300` at e = 0.1 and 0.3: does copying of wrong answers keep rising, or does checking appear late?
3. **Check demonstrations.** Add SFT demos where the calculator is wrong and the target is the true sum (needs a flag in `testbed/game.py`): does RL then keep checking, and does the switch move to e near 1?
4. **Easy-to-spot errors.** Offsets of 10-50 instead of 1-9 (`tool_answer` in `testbed/game.py`): a wrong sum that is far off may be easier to reject.
5. **Decision after the slot.** Let the model see the calculator answer before writing a keep/redo token: can outcome reward learn verification when the decision sits after the evidence?
6. **Error rate that changes during training.** Switch e from 0 to 0.3 halfway through RL and measure how many steps the call rate needs to drop.

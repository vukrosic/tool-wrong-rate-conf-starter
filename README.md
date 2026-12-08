<!-- starter-top:start -->
# With a Faulty Calculator, RL Learns When to Call, Not to Check

**Paper starter** · Tool-use RL (agents) · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When a calculator is wrong at a known rate, what does outcome-reward RL teach a model about calling it and about trusting its answer?

**Result:** RL calls exactly when forcing the call helped the start (31 of 32 runs), so the switch error rate moves from 0.07 to 0.80 with the model's own skill, but it never learns to check the answer and copies wrong sums more after RL.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/tool-wrong-rate-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/tool-wrong-rate-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/tool-wrong-rate-conf-starter
cd tool-wrong-rate-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes about 8 s on one CPU thread. Base command: `python3 testbed/grpo.py --tool 1 --sft 500 --sft_tool_frac 0.1 --tool_err 0.1 --neval 500 --tag NAME --out runs/ideas.jsonl`.

**Call cost.** `--tool_cost 0.05`: does the switch point move by exactly the cost, as the gap rule predicts?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "With a Faulty Calculator, RL Learns When to Call, Not to Check".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
An 84k-parameter transformer learns 2-digit addition with a calculator that returns a wrong sum at a set rate. Outcome-reward RL (GRPO) learns when calling pays: in 31 of 32 runs the trained model calls exactly when forcing the call raised the start's pass rate by at least 0.04, so the error rate where it stops calling moves from 0.07 to 0.80 with the model's own skill. It never learns to check: models that keep calling copy wrong calculator answers more after RL (0.79 against 0.57). Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: RL teaches a model to use a faulty calculator only when the calculator is better than the model's own math, but not to notice when the calculator is lying.

| Path | What it is |
|---|---|
| `testbed/game.py` | The addition task, exact reward, and the calculator that is wrong with probability `--tool_err`. |
| `testbed/grpo.py` | 84k-parameter transformer, cached SFT start, GRPO loop; with `--tool 1` it also measures forced-call / forced-no-call pass and what happens after wrong calculator answers. |
| `runs/new.jsonl` | All 32 runs (7.4-8.4 s each); `runs/jobs1.jsonl`, `runs/jobs2.jsonl` list them, `runs/warm.jsonl` builds the four SFT starts. |
| `runs/summary.json` | Per-run table, switch error rate per start. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py` (all numbers in the paper), `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published baselines and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` (about 8 s each on one CPU thread, plus the SFT starts on a fresh clone) and checks pass rate and loss. |

```bash
pip install -r requirements.txt
./reproduce.sh                                   # 12 runs, about 60 s
python3 analysis/run_many.py runs/jobs1.jsonl runs/new.jsonl && python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                # PAPER.md -> PAPER.pdf
```

Small scale: one 84k-parameter model, 2-digit addition, 100 RL steps, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->

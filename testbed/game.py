"""The addition game: prompt "a+b=" with a, b in [0, 10^digits), answer the sum's digits then "$".

Every problem has one right answer, so the reward checker is exact. Problems are split by a fixed shuffle into
SFT problems (the supervised start), RL problems (what RL samples from) and report problems (scored only).

Tool layout (--tool 1): after the prompt the model writes one decision token, C (call the calculator) or N (no
call). After C the environment writes the calculator's answer into a 4-token slot (it may be wrong, see
tool_answer); after N the slot is blank. Then the model writes its own final answer. Only the decision and the
final answer are the model's tokens; the slot is never trained on.
"""
import numpy as np

VOCAB = list("0123456789+=$") + ["_", "C", "N"]
TOK = {c: i for i, c in enumerate(VOCAB)}
PAD, END, CALL, NOCALL = TOK["_"], TOK["$"], TOK["C"], TOK["N"]
DIGITS = 2


def lens():
    """prompt length, answer length for the current DIGITS."""
    return 2 * DIGITS + 2, DIGITS + 2


def n_problems():
    return (10 ** DIGITS) ** 2


def problems(split):
    N = n_problems(); order = np.random.default_rng(0).permutation(N); m = 10 ** DIGITS
    fr = {"sft": (0, .25), "rl": (.25, .65), "tune": (.65, .75), "report": (.75, .9), "final": (.9, 1.0)}[split]
    idx = order[int(fr[0] * N):int(fr[1] * N)]
    return np.stack([idx // m, idx % m], 1)


def prompt_ids(ab):
    P, _ = lens(); out = np.full((len(ab), P), PAD, dtype=np.int64)
    for i, (a, b) in enumerate(ab):
        s = f"{a}+{b}="; out[i, P - len(s):] = [TOK[c] for c in s]
    return out


def num_ids(vals, L):
    out = np.full((len(vals), L), PAD, dtype=np.int64)
    for i, v in enumerate(vals):
        s = f"{v}$"; out[i, :len(s)] = [TOK[c] for c in s]
    return out


def answer_ids(ab):
    return num_ids(ab[:, 0] + ab[:, 1], lens()[1])


def reward(ab, ans):
    """1 where the answer tokens spell the sum followed by "$", else 0. Tokens after "$" are ignored."""
    want = answer_ids(ab); r = np.zeros(len(ab))
    for i in range(len(ab)):
        n = len(str(ab[i, 0] + ab[i, 1])) + 1; r[i] = float((ans[i, :n] == want[i, :n]).all())
    return r


def tool_answer(ab, err, rng):
    """The calculator's output: the true sum, or with probability err the sum plus a nonzero offset in [-9, 9]."""
    s = ab[:, 0] + ab[:, 1]; bad = rng.random(len(ab)) < err
    off = rng.integers(1, 10, len(ab)) * rng.choice([-1, 1], len(ab))
    v = np.where(bad, np.clip(s + off, 0, None), s)
    v = np.where(bad & (v == s), s + 1, v)
    return num_ids(v, lens()[1])

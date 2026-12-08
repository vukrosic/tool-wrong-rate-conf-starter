"""RL post-training bed: a small transformer is first trained with SFT on part of the addition problems, then
trained with a group-relative policy gradient (GRPO family) on other problems with an exact right/wrong reward.

    python3 testbed/grpo.py --lr 3e-4 --G 8 --B 16
Every flag is one knob (group size, KL, clipping, reuse epochs, temperature, zero-spread filtering, positive and
negative weights, entropy bonus, std normalisation, and the calculator tool of game.py). One JSON line per run:
  pass        mean pass rate over k sampled answers on report problems after RL (the score)
  pass0       the same before RL (the SFT start)
  val_loss    mean negative log-likelihood of the right answer on report problems after RL
  call_rate   share of report answers that called the tool (tool runs only)
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game as G

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_args(argv=None):
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--digits", type=int, default=2)
    A("--d", type=int, default=64); A("--layers", type=int, default=2); A("--heads", type=int, default=4)
    A("--sft", type=int, default=500); A("--sft_lr", type=float, default=3e-3); A("--sft_batch", type=int, default=128)
    A("--sft_tool_frac", type=float, default=0.0, help="share of SFT examples that show a correct tool call (tool runs)")
    A("--steps", type=int, default=100); A("--B", type=int, default=16); A("--G", type=int, default=8)
    A("--lr", type=float, default=3e-4); A("--warm", type=int, default=0)
    A("--kl", type=float, default=0.0, help="weight of the k3 KL estimate to the SFT start")
    A("--clip_low", type=float, default=0.2); A("--clip_high", type=float, default=0.2)
    A("--epochs", type=int, default=1, help="gradient steps on each sampled batch (sample reuse)")
    A("--temp", type=float, default=1.0); A("--std_norm", type=int, default=0)
    A("--filter_zero", type=int, default=0, help="1: drop groups whose rewards are all equal from the loss")
    A("--pos_w", type=float, default=1.0); A("--neg_w", type=float, default=1.0)
    A("--ent", type=float, default=0.0)
    A("--tool", type=int, default=0); A("--tool_err", type=float, default=0.0); A("--tool_cost", type=float, default=0.0)
    A("--neval", type=int, default=1000); A("--keval", type=int, default=4)
    A("--seed", type=int, default=0); A("--tag", default=""); A("--out", default=os.path.join(HERE, "runs", "new.jsonl"))
    return ap.parse_args(argv)


def rope(x, base=100.0):
    T, d = x.shape[-2], x.shape[-1]
    f = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d); ang = torch.arange(T, dtype=torch.float32)[:, None] * f[None]
    c, s = ang.cos(), ang.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.n1, s.n2 = nn.RMSNorm(d), nn.RMSNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.qn, s.kn = nn.RMSNorm(d // h), nn.RMSNorm(d // h)
        s.up, s.gate, s.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(s, x):
        B, T, d = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(s.qn(q)), rope(s.kn(k)), v, is_causal=True).transpose(1, 2).reshape(B, T, d)
        x = x + s.o(y); h = s.n2(x)
        return x + s.down(F.silu(s.gate(h)) * s.up(h))


class GPT(nn.Module):
    def __init__(s, d, layers, heads):
        super().__init__(); V = len(G.VOCAB)
        s.emb = nn.Embedding(V, d); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]); s.norm = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)

    def forward(s, ids):
        x = s.emb(ids)
        for b in s.blocks: x = b(x)
        return s.head(s.norm(x))


def layout(a):
    """Returns (P, L, gen_mask_positions): the generated positions in the part after the prompt."""
    P, L = G.lens()
    if not a.tool: return P, L, list(range(L))
    return P, L, [0] + list(range(1 + L, 1 + 2 * L))


def tok_logp(m, ids, P, temp=1.0):
    """Per-token log-probs (n, len(ids)-P) of ids[:, P:] given the prefix, and entropies."""
    logits = m(ids[:, :-1])[:, P - 1:].float() / temp
    lp = torch.log_softmax(logits, -1)
    tl = lp.gather(-1, ids[:, P:, None])[..., 0]
    ent = -(lp.exp() * lp).sum(-1)
    return tl, ent


def answer_mask(ans):
    """1 for answer tokens up to and including the first "$"."""
    end = (ans == G.END).float(); return 1 - (end.cumsum(1) - end).clamp(max=1)


def gen_mask(a, tail):
    """Mask over the post-prompt tokens that the model generated and that count."""
    P, L, pos = layout(a)
    if not a.tool: return answer_mask(tail)
    m = torch.zeros_like(tail, dtype=torch.float32); m[:, 0] = 1; m[:, 1 + L:] = answer_mask(tail[:, 1 + L:])
    return m


@torch.no_grad()
def sample(a, m, ab, temp, gen, rng, force=None):
    """Sample full post-prompt sequences for problems ab. Returns ids (n, P+tail)."""
    P, L, _ = layout(a); ids = torch.from_numpy(G.prompt_ids(ab))
    def nxt(ids, allowed=None):
        lg = m(ids)[:, -1].float()
        if allowed is not None:
            mask = torch.full_like(lg, -1e9); mask[:, allowed] = 0; lg = lg + mask
        if temp == 0: return lg.argmax(-1)
        return torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=gen)[:, 0]
    if a.tool:
        dec = nxt(ids, [G.CALL, G.NOCALL]) if force is None else torch.full((len(ab),), force)
        slot = torch.from_numpy(G.tool_answer(ab, a.tool_err, rng)); blank = torch.full_like(slot, G.PAD)
        slot = torch.where((dec == G.CALL)[:, None], slot, blank)
        ids = torch.cat([ids, dec[:, None], slot], 1)
    for _ in range(L): ids = torch.cat([ids, nxt(ids)[:, None]], 1)
    return ids


def score(a, ab, ids):
    P, L, _ = layout(a); ans = ids[:, -L:].numpy(); r = G.reward(ab, ans)
    called = (ids[:, P] == G.CALL).numpy() if a.tool else np.zeros(len(ab), bool)
    return r, called


def sft_start(a):
    """SFT on the SFT split, cached by its settings."""
    key = hashlib.md5(json.dumps([a.digits, a.d, a.layers, a.heads, a.sft, a.sft_lr, a.sft_batch, a.tool, a.sft_tool_frac]).encode()).hexdigest()[:10]
    path = os.path.join(HERE, "runs", "ckpt", f"sft_{key}.pt"); torch.manual_seed(0)
    m = GPT(a.d, a.layers, a.heads)
    if os.path.exists(path): m.load_state_dict(torch.load(path)); return m
    ab = G.problems("sft"); P, L = G.lens(); rng = np.random.default_rng(0)
    Pi, Ai = torch.from_numpy(G.prompt_ids(ab)), torch.from_numpy(G.answer_ids(ab))
    opt = torch.optim.Adam(m.parameters(), lr=a.sft_lr); g = torch.Generator().manual_seed(0)
    for s in range(a.sft):
        i = torch.randint(0, len(ab), (a.sft_batch,), generator=g)
        for pg in opt.param_groups: pg["lr"] = a.sft_lr * min(1, (s + 1) / 50)
        if a.tool:
            call = torch.from_numpy(rng.random(a.sft_batch) < a.sft_tool_frac)
            dec = torch.where(call, torch.tensor(G.CALL), torch.tensor(G.NOCALL))
            slot = torch.where(call[:, None], Ai[i], torch.full_like(Ai[i], G.PAD))
            ids = torch.cat([Pi[i], dec[:, None], slot, Ai[i]], 1)
        else:
            ids = torch.cat([Pi[i], Ai[i]], 1)
        tl, _ = tok_logp(m, ids, P); mk = gen_mask(a, ids[:, P:])
        loss = -(tl * mk).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    os.makedirs(os.path.dirname(path), exist_ok=True); torch.save(m.state_dict(), path)
    return m


@torch.no_grad()
def evaluate(a, m, ab, seed=1):
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    rep = np.repeat(ab, a.keval, 0); ids = sample(a, m, rep, 1.0, gen, rng)
    r, called = score(a, rep, ids)
    P, L, _ = layout(a); Pi = torch.from_numpy(G.prompt_ids(ab)); Ai = torch.from_numpy(G.answer_ids(ab))
    if a.tool:
        full = torch.cat([Pi, torch.full((len(ab), 1), G.NOCALL), torch.full_like(Ai, G.PAD), Ai], 1)
    else:
        full = torch.cat([Pi, Ai], 1)
    tl, _ = tok_logp(m, full, P); mk = gen_mask(a, full[:, P:])
    if a.tool: mk[:, 0] = 0
    nll = float(-(tl * mk).sum(1).mean())
    if a.tool:
        a.extra = tool_stats(a, m, ab, rep, ids, r, called, seed)
    return float(r.mean()), float(called.mean()), nll


@torch.no_grad()
def tool_stats(a, m, ab, rep, ids, r, called, seed):
    """Tool runs: pass rate split by call / wrong tool answer, share of wrong tool answers copied, and pass rates
    when the call decision is forced (always call, never call) on the same problems."""
    P, L, _ = layout(a); want = G.answer_ids(rep); slot = ids[:, P + 1:P + 1 + L].numpy(); ans = ids[:, -L:].numpy()
    n = np.array([len(str(x)) + 1 for x in rep.sum(1)])
    def same(u, v): return np.array([(u[i, :n[i]] == v[i, :n[i]]).all() for i in range(len(u))])
    wrong = called & ~same(slot, want); right = called & ~wrong
    copied = same(ans, slot)
    def mean(x, w): return round(float(x[w].mean()), 4) if w.any() else -1.0
    out = dict(pass_call_right=mean(r, right), pass_call_wrong=mean(r, wrong), pass_nocall=mean(r, ~called),
               copy_wrong=mean(copied.astype(float), wrong), share_wrong=round(float(wrong.mean()), 4))
    for name, f in (("pass_force_call", G.CALL), ("pass_force_nocall", G.NOCALL)):
        gen = torch.Generator().manual_seed(seed + 7); rng = np.random.default_rng(seed + 7)
        ids2 = sample(a, m, rep, 1.0, gen, rng, force=f); r2, _ = score(a, rep, ids2); out[name] = round(float(r2.mean()), 4)
    return out


def main(argv=None):
    a = get_args(argv)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10: os.nice(10)
    torch.set_num_threads(1); t0 = time.time(); G.DIGITS = a.digits
    m = sft_start(a); ref = None; a.extra = {}
    if a.kl:
        ref = GPT(a.d, a.layers, a.heads); ref.load_state_dict(m.state_dict()); ref.eval()
    ev = G.problems("report")[:a.neval]
    p0, c0, _ = evaluate(a, m, ev)
    torch.manual_seed(a.seed); opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(0.9, 0.99))
    pool = G.problems("rl"); gen = torch.Generator().manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    P, L, _ = layout(a); rew, spread, calls, samples = [], [], [], 0
    for step in range(a.steps):
        for pg in opt.param_groups: pg["lr"] = a.lr * (min(1, (step + 1) / a.warm) if a.warm else 1)
        i = torch.randint(0, len(pool), (a.B,), generator=gen).numpy()
        ab = np.repeat(pool[i], a.G, 0); ids = sample(a, m, ab, a.temp, gen, rng); samples += len(ab)
        r, called = score(a, ab, ids); r = r - a.tool_cost * called
        R = r.reshape(a.B, a.G); adv = R - R.mean(1, keepdims=True)
        if a.std_norm: adv = adv / (R.std(1, keepdims=True) + 1e-4)
        keep = np.ones(a.B, bool)
        if a.filter_zero: keep = R.std(1) > 0
        adv = np.where(adv > 0, a.pos_w * adv, a.neg_w * adv)
        rew.append(float(r.mean())); spread.append(float((R.std(1) > 0).mean())); calls.append(float(called.mean()))
        w = torch.from_numpy(np.repeat(keep, a.G)).float(); At = torch.from_numpy(adv.reshape(-1)).float()
        mk = gen_mask(a, ids[:, P:])
        with torch.no_grad(): old, _ = tok_logp(m, ids, P, a.temp)
        n_used = max(1.0, float(w.sum()))
        for ep in range(a.epochs):
            tl, ent = tok_logp(m, ids, P, a.temp)
            ratio = (tl - old).exp()
            s1 = ratio * At[:, None]; s2 = ratio.clamp(1 - a.clip_low, 1 + a.clip_high) * At[:, None]
            obj = torch.minimum(s1, s2) * mk
            loss = -(obj.sum(1) * w).sum() / n_used
            if a.ent: loss = loss - a.ent * ((ent * mk).sum(1) * w).sum() / n_used
            if a.kl:
                with torch.no_grad(): rl, _ = tok_logp(ref, ids, P, a.temp)
                d = rl - tl; k3 = d.exp() - d - 1
                loss = loss + a.kl * ((k3 * mk).sum(1) * w).sum() / n_used
            opt.zero_grad(); loss.backward(); opt.step()
    extra0 = {}
    if a.tool: extra0 = {k + "0": v for k, v in a.extra.items()}
    p1, c1, nll = evaluate(a, m, ev)
    row = dict(tag=a.tag, args={k: v for k, v in vars(a).items() if k not in ("out", "tag", "extra")}, pass0=round(p0, 4), **{"pass": round(p1, 4)},
               val_loss=round(nll, 5), call_rate=round(c1, 4), call_rate0=round(c0, 4), reward_last=round(float(np.mean(rew[-10:])), 4),
               spread_last=round(float(np.mean(spread[-10:])), 4), samples=samples, **(dict(**a.extra, **extra0) if a.tool else {}), wall_s=round(time.time() - t0, 2))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
    print(f"{a.tag} pass {p0:.3f}->{p1:.3f} nll {nll:.3f} calls {c0:.2f}->{c1:.2f} spread {row['spread_last']} {row['wall_s']}s")
    return row


if __name__ == "__main__":
    main()

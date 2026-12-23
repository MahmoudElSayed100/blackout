"""Train the agent with PPO.

    python -m blackout.train --seed 0            # one agent, about 50 minutes on one CPU core

The simulator is numpy and runs 1,024 different days side by side; JAX is used for the network and its gradients.
Everything the run needs is in the config below, and it is saved next to the weights together with the log.
"""

import argparse
import json
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import agent as A
from . import grid as g
from . import scenario, sim
from .data import ROOT

CONFIG = dict(
    iterations=600, days=1024, hidden=[192, 192], lr=8e-4, gamma=0.985, lam=0.95, clip=0.2, epochs=6, minibatch=4096, entropy_move=1e-3,
    entropy_switch=3e-3, value=0.5, grad_norm=0.5, start_std=0.35, no_switch_bias=5.0, target_kl=0.03,
    reward_scale=4e6, reward_knee=4.0,
)  # fmt: skip


def init(key, sizes, bias):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        key, k = jax.random.split(key)
        gain = 0.01 if i == len(sizes) - 2 else 1.0
        layers.append((jax.nn.initializers.orthogonal(gain)(k, (a, b)), jnp.zeros(b) if i < len(sizes) - 2 else bias))
    return layers


def mlp(layers, x):
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


def policy(p, obs, mask):
    move, link, cut = A.split(mlp(p["pi"], obs))
    return move, p["std"], jax.nn.log_softmax(jnp.where(mask, link, -1e9)), jax.nn.log_softmax(cut)


def log_prob(move, log_std, link, cut, act):
    a, li, ci = act
    n = -0.5 * ((a - move) / jnp.exp(log_std)) ** 2 - log_std - 0.919
    pick = lambda q, i: jnp.take_along_axis(q, i[:, None], 1)[:, 0]  # noqa: E731
    return n.sum(1) + pick(link, li) + pick(cut, ci)


@jax.jit
def sample(p, key, obs, mask):
    k1, k2, k3 = jax.random.split(key, 3)
    move, log_std, link, cut = policy(p, obs, mask)
    act = (move + jnp.exp(log_std) * jax.random.normal(k1, move.shape), jax.random.categorical(k2, link), jax.random.categorical(k3, cut))
    return act, log_prob(move, log_std, link, cut, act), mlp(p["v"], obs)[:, 0]


def loss(p, b, c):
    move, log_std, link, cut = policy(p, b["obs"], b["mask"])
    ratio = jnp.exp(lp := log_prob(move, log_std, link, cut, b["act"]) - b["logp"])
    gain = jnp.minimum(ratio * b["adv"], jnp.clip(ratio, 1 - c["clip"], 1 + c["clip"]) * b["adv"]).mean()
    value = ((mlp(p["v"], b["obs"])[:, 0] - b["ret"]) ** 2).mean()
    entropy = lambda q: -(jnp.exp(q) * jnp.maximum(q, -30)).sum(1).mean()  # noqa: E731
    bonus = c["entropy_move"] * log_std.sum() + c["entropy_switch"] * (entropy(link) + entropy(cut))
    return -gain + c["value"] * value - bonus, -lp.mean()


@jax.jit
def update(p, m, v, n, b, lr, c):
    (_, kl), grad = jax.value_and_grad(loss, has_aux=True)(p, b, c)
    norm = jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(grad)))
    grad = jax.tree.map(lambda x: x * jnp.minimum(1, c["grad_norm"] / (norm + 1e-8)), grad)
    m = jax.tree.map(lambda a, x: 0.9 * a + 0.1 * x, m, grad)
    v = jax.tree.map(lambda a, x: 0.999 * a + 0.001 * x * x, v, grad)
    p = jax.tree.map(lambda w, a, x: w - lr * (a / (1 - 0.9**n)) / (jnp.sqrt(x / (1 - 0.999**n)) + 1e-5), p, m, v)
    return p, m, v, kl


def shape_reward(bill, c):
    """Bills range from 0.3 to 300 million EUR per half hour. Beyond the knee they count less, so one collapse does not drown the rest."""
    x = bill / c["reward_scale"]
    k = c["reward_knee"]
    return -np.where(x > k, k * (1 + np.log(np.maximum(x, k) / k)), x)


def validate(p, batch):
    a = A.Agent([(np.array(w), np.array(b)) for w, b in p["pi"]])
    return sim.play(batch, a), sim.play(batch, A.Guarded(a))


def save(p, path):
    path.write_text(json.dumps(dict(
        note="multilayer perceptron, tanh between layers; each layer is [weights, bias]", inputs=A.OBS,
        layers=[[np.round(np.array(w, float), 5).tolist(), np.round(np.array(b, float), 5).tolist()] for w, b in p["pi"]],
    ), separators=(",", ":")))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--set", nargs="*", default=[], help="override the config, for example iterations=50")
    args = ap.parse_args()
    c = CONFIG | {k: json.loads(v) for k, v in (x.split("=") for x in args.set)}
    out = ROOT / args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(c | {"seed": args.seed}, indent=1))

    days, val_days = scenario.Days("train"), scenario.Days("val")
    val_rng = np.random.default_rng(777)
    val = scenario.make(val_days, val_rng.integers(0, len(val_days), 256), val_rng, regional=False)
    rng, key = np.random.default_rng(args.seed), jax.random.PRNGKey(args.seed)
    key, k1, k2 = jax.random.split(key, 3)
    bias = np.zeros(g.K + g.L + 1 + g.N + 1, np.float32)
    bias[g.K + g.L] = bias[-1] = c["no_switch_bias"]
    p = dict(
        pi=init(k1, [A.OBS, *c["hidden"], len(bias)], jnp.array(bias)), v=init(k2, [A.OBS, *c["hidden"], 1], jnp.zeros(1)),
        std=jnp.full(g.K, np.log(c["start_std"])),
    )  # fmt: skip
    m, v, n = jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p), 0
    numbers = {k: x for k, x in c.items() if isinstance(x, float)}
    T, B = g.STEPS, c["days"]
    best, t0, scale = np.inf, time.time(), 1.0
    checkpoint, first = out / "checkpoint.pkl", 0
    if checkpoint.exists():  # carry on exactly where an interrupted run stopped
        p, m, v, n, best, first, key, rng, before = pickle.loads(checkpoint.read_bytes())
        t0 -= before
    log = open(out / "log.jsonl", "a" if first else "w")
    for it in range(first, c["iterations"]):
        batch = scenario.make(days, rng.integers(0, len(days), B), rng, regional=False)
        state = sim.start(batch)
        roll = {k: [] for k in ["obs", "mask", "act", "logp", "val", "rew"]}
        dark = 0
        for _ in range(T):
            obs, mask = A.observe(state, batch), A.mask_links(state, batch)
            key, k = jax.random.split(key)
            act, logp, val_ = sample(p, k, obs, mask)
            act = tuple(np.array(x) for x in act)
            state, info = sim.step(state, batch, *A.to_action(state, *act))
            dark += info.dark.sum(1) * g.STEP_H
            for name, x in zip(roll, [obs, mask, act, np.array(logp), np.array(val_), shape_reward(info.bill, c)]):
                roll[name].append(x)
        rew, value = np.array(roll["rew"]) / scale, np.array(roll["val"])
        adv, last = np.zeros((T, B)), np.zeros(B)
        for t in reversed(range(T)):
            after = value[t + 1] if t + 1 < T else 0
            last = rew[t] + c["gamma"] * after - value[t] + c["gamma"] * c["lam"] * last
            adv[t] = last
        flat = dict(
            obs=np.concatenate(roll["obs"]), mask=np.concatenate(roll["mask"]), logp=np.concatenate(roll["logp"]),
            act=tuple(np.concatenate([a[i] for a in roll["act"]]) for i in range(3)), adv=adv.ravel().astype(np.float32),
            ret=(adv + value).ravel().astype(np.float32),
        )  # fmt: skip
        flat["adv"] = np.clip((flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8), -8, 8)
        lr = c["lr"] * max(1 - it / c["iterations"], 0.03)
        for _ in range(c["epochs"]):
            order, kls = rng.permutation(T * B), []
            for i in range(0, T * B, c["minibatch"]):
                s = order[i : i + c["minibatch"]]
                n += 1
                p, m, v, kl = update(p, m, v, n, jax.tree.map(lambda x: x[s], flat), lr, numbers)
                kls.append(float(kl))
            if np.mean(kls) > c["target_kl"]:
                break
        if it % 20 == 19 or it == c["iterations"] - 1:
            plain, checked = validate(p, val)
            row = dict(
                it=it + 1, minutes=round((time.time() - t0) / 60, 2), train_dark=round(float(dark.mean()), 3), kl=round(float(np.mean(kls)), 4),
                std=np.round(np.exp(np.array(p["std"])), 3).tolist(), val_bill=round(float(plain["bill"].mean() / 1e6), 2),
                val_dark=round(float(plain["dark"].mean()), 3), val_bill_checked=round(float(checked["bill"].mean() / 1e6), 2),
                val_dark_checked=round(float(checked["dark"].mean()), 3),
            )  # fmt: skip
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            if row["val_bill"] < best:  # the weights kept are the best on the validation year, never on the test years
                best = row["val_bill"]
                save(p, out / "agent.json")
            blob = pickle.dumps((*jax.tree.map(np.array, (p, m, v)), n, best, it + 1, np.array(key), rng, time.time() - t0))
            checkpoint.with_suffix(".new").write_bytes(blob)
            checkpoint.with_suffix(".new").replace(checkpoint)


if __name__ == "__main__":
    main()

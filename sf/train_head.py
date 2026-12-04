#!/usr/bin/env python3
"""Train the verifier head from a dense-rollout dump. Needs scipy (inference does not).

This is the recipe behind `checkpoints/head_longlive.pt`: offline regression from the
generator's final-block hidden state at rung k to the measured convergence gap rel_k,
with the generator frozen. Architecture `cap_h96` (D=1536, one output, 4.11M parameters),
smooth-L1 loss, Adam at 1e-3, batch 4, seed 0.

  bash sf/dump_pairs.sh                                  # the (hidden, rel) pairs
  python sf/train_head.py --dump '<dump>/anlz/[0-9]*' --out head.pt

A pair is one (video, chunk, rung): a 30 s clip gives 40 chunks x 3 rungs = 120 pairs, so
1,000 prompts is ~120k pairs. Held-out videos are the first 10 of a RandomState(0) shuffle
of the first dump glob, so adding dumps later does not move the test set. `--cache` counts
hidden-state items held in host RAM (14.4 MB each at the LongLive grid).

The released checkpoint is a mid-run snapshot chosen on held-out loss; see LIMITATIONS.md.
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heads as H

TOK, Fr, NR, dev = 4680, 3, 3, "cuda"
EPS = 0.1937                                   # offline threshold used for the budget readout below

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True,
                help="comma-separated globs; the held-out split is taken from the FIRST glob only, so heads trained on different dumps stay comparable")
ap.add_argument("--arch", default="cap_h96")
ap.add_argument("--npairs", type=int, default=0, help="0 = use every pair")
ap.add_argument("--steps", type=int, default=36000, help="total optimizer steps (fixed, instead of epochs)")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--cache", type=int, default=3000, help="hidden-state cache entries (~14.4 MB each)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out", required=True)
ap.add_argument("--eval-every", type=int, default=50000, help="run the held-out eval and checkpoint every N steps")
a = ap.parse_args()

# The held-out split comes from the FIRST dump only. If it moved every time the dump grew, two
# heads could not be compared on the same test set.
globs = [g.strip() for g in a.dump.split(",") if g.strip()]
d0 = sorted(glob.glob(globs[0]))
dp0 = list(d0); np.random.RandomState(0).shuffle(dp0)
ho = dp0[:10]
tr = [d for d in d0 if d not in set(ho)]
for g in globs[1:]:
    tr += sorted(glob.glob(g))
print(f"[dump] globs {len(globs)} · held-out {len(ho)} (fixed, first dump) · train {len(tr)}", flush=True)


def pairs_of(d):
    out = []
    for f in sorted(glob.glob(f"{d}/rel_f*.npy")):
        st = os.path.basename(f)[5:9]
        for k in range(NR):
            hf = f"{d}/hid_s{k}_f{st}.npy"
            if os.path.exists(hf):
                out.append((hf, f, k))
    return out


all_p = []
for d in tr:
    all_p += pairs_of(d)
np.random.RandomState(1).shuffle(all_p)
tr_pairs = all_p if a.npairs <= 0 else all_p[:a.npairs]
print(f"[pairs] videos {len(tr)} · available {len(all_p):,} · used {len(tr_pairs):,} "
      f"({100*len(tr_pairs)/len(all_p):.1f}%) · step {a.steps:,} (= {a.steps*a.batch/len(tr_pairs):.2f} epoch)",
      flush=True)

torch.manual_seed(int(os.environ.get("SF_HEAD_SEED", "0")))
m = H.build_head(a.arch, D=1536, nout=1).to(dev)
opt = torch.optim.Adam(m.parameters(), a.lr)

CACHE, POOL = {}, ThreadPoolExecutor(max_workers=a.workers)
# The hidden states are stored as fp16. Going np.stack -> fp32 on the host -> H2D moves 115 MB
# and costs 32.0 ms; staging the fp16 bytes in a pinned buffer and casting on the GPU moves
# 58 MB and costs 7.3 ms (4.4x faster, measured).
XBUF = torch.empty(a.batch, TOK, 1536, dtype=torch.float16).pin_memory()
YBUF = torch.empty(a.batch, TOK, dtype=torch.float32).pin_memory()


def load(i):
    hf, rf, k = tr_pairs[i]
    h = np.load(hf)
    if h.shape[0] != TOK:
        return None
    return (h.astype(np.float16), np.load(rf).astype(np.float32)[:, k])


def get_batch(ids):
    miss = [i for i in ids if i not in CACHE]
    if miss:
        for i, v in zip(miss, POOL.map(load, miss)):
            CACHE[i] = v
            if len(CACHE) > a.cache:
                CACHE.pop(next(iter(CACHE)))
    return [CACHE[i] for i in ids if CACHE.get(i) is not None]


def evaluate():
    """10 held-out videos x first 8 chunks x 3 rungs - the periodic eval and the final eval run the same computation."""
    P = {k: [] for k in range(NR)}; Y = {k: [] for k in range(NR)}
    m.eval()
    with torch.no_grad():
        for d in ho:
            for f in sorted(glob.glob(f"{d}/rel_f*.npy"))[:8]:
                st = os.path.basename(f)[5:9]; yv = np.load(f).astype(np.float32)
                for k in range(NR):
                    hf = f"{d}/hid_s{k}_f{st}.npy"
                    if not os.path.exists(hf):
                        continue
                    x = torch.from_numpy(np.load(hf).astype(np.float32))[None].to(dev)
                    P[k].append(m(x, Fr).reshape(-1).cpu().numpy()); Y[k].append(yv[:, k])
    m.train()
    return P, Y


def quick_rep():
    P, Y = evaluate()
    sp = [round(float(spearmanr(np.concatenate(P[k]), np.concatenate(Y[k])).statistic), 4) for k in range(NR)]
    n = min(len(P[k]) for k in range(NR))
    need = 1 + sum((np.stack(P[k][:n]) > EPS) for k in range(NR))
    orc = 1 + sum((np.stack(Y[k][:n]) > EPS) for k in range(NR))
    return sp, round(float(need.mean()), 4), round(float(orc.mean()), 4)


CURVE = []
# fix the SGD order so it does not confound the effect of dump size
np.random.seed(int(os.environ.get("SF_SGD_SEED", "12345")))
idx = np.arange(len(tr_pairs))
np.random.shuffle(idx)
t0 = time.time(); p = 0; done = 0
while done < a.steps:
    if p + a.batch > len(idx):
        np.random.shuffle(idx); p = 0
    bb = get_batch(idx[p:p + a.batch]); p += a.batch
    if not bb:
        continue
    nb = len(bb)
    for j, x in enumerate(bb):
        XBUF[j] = torch.from_numpy(x[0]); YBUF[j] = torch.from_numpy(x[1])
    xb = XBUF[:nb].to(dev, non_blocking=True).float()
    yb = YBUF[:nb].to(dev, non_blocking=True)
    opt.zero_grad()
    F.smooth_l1_loss(m(xb, Fr).reshape(nb, TOK), yb).backward()
    opt.step()
    done += 1
    if done % 4000 == 0:
        print(f"  step {done:,}/{a.steps:,} ({time.time()-t0:.0f}s · {1000*(time.time()-t0)/done:.1f} ms/step)", flush=True)
    if a.eval_every and done % a.eval_every == 0 and done < a.steps:
        sp, pv, ov = quick_rep()
        CURVE.append(dict(step=done, sp=sp, pred=pv, oracle=ov, t=round(time.time() - t0)))
        torch.save({"arch": a.arch, "nout": 1, "input": "hid", "D": 1536, "state_dict": m.state_dict()},
                   a.out.replace(".pt", f"_s{done//1000}k.pt"))
        print(f"  [eval] step {done:,} rho {sp} · budget {pv} (oracle {ov})", flush=True)
m.eval()
torch.save({"arch": a.arch, "nout": 1, "input": "hid", "D": 1536, "state_dict": m.state_dict()}, a.out)

# ---- held-out evaluation
P, Y = evaluate()
rep = {"arch": a.arch, "n_pairs": len(tr_pairs), "n_avail": len(all_p), "steps": a.steps,
       "epochs_equiv": round(a.steps * a.batch / len(tr_pairs), 3), "train_s": round(time.time() - t0)}
for k in range(NR):
    pr, yv = np.concatenate(P[k]), np.concatenate(Y[k])
    rep[f"t{k+1}"] = dict(sp=round(float(spearmanr(pr, yv).statistic), 4),
                          over=round(float((pr > yv).mean()), 3),
                          mae=round(float(np.abs(pr - yv).mean()), 5))
n = min(len(P[k]) for k in range(NR))
need = 1 + sum((np.stack(P[k][:n]) > EPS) for k in range(NR))
orc = 1 + sum((np.stack(Y[k][:n]) > EPS) for k in range(NR))
rep["pred"] = dict(avg=round(float(need.mean()), 4), calls=round(float(need.max(1).mean()), 3))
rep["oracle"] = dict(avg=round(float(orc.mean()), 4), calls=round(float(orc.max(1).mean()), 3))
rep["over_budget"] = round(rep["pred"]["avg"] - rep["oracle"]["avg"], 4)
rep["curve"] = CURVE
json.dump(rep, open(a.out.replace(".pt", "_rep.json"), "w"), indent=1)
print(json.dumps(rep, indent=1), flush=True)
print("TRAIN_PAIRS_DONE", flush=True)

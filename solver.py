#!/usr/bin/env python3
"""
Sublattice reduction with checkpointing for the Darmstadt Lattice Challenge (q-ary, HNF basis).

A sublattice of dimension d = K + (size of q-block) is reduced with LLL, BKZ and
G6K pump-and-jump BKZ. Short vectors are padded with zeros back to full dimension.

Usage:
  python3 pnj12.py 1125.txt --threads 8
  python3 pnj12.py 1125.txt --keep 180 --seed 1
  python3 pnj12.py 1125.txt --target 184 --betas 40,50,60,70,80,90

Each (K, seed) pair has its own checkpoint directory and resumes automatically.
"""
import os
import sys
import json
import math
import time
import random
import signal
import argparse

from fpylll import FPLLL, IntegerMatrix, LLL, BKZ, GSO
from g6k.siever import Siever
from g6k.siever_params import SieverParams
from g6k.algorithms.bkz import pump_n_jump_bkz_tour

try:
    from g6k.utils.stats import dummy_tracer
except ImportError:
    class _Dummy:
        def context(self, *a, **k):
            class C:
                def __enter__(s): return s
                def __exit__(s, *a): return False
            return C()
        def __getattr__(self, name):
            return lambda *a, **k: None
    dummy_tracer = _Dummy()


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# Lattice input and verification
def load_challenge(filename):
    with open(filename, "r") as f:
        lines = f.read().replace("\r", "").split("\n")
    header = [l.strip() for l in lines[:3]]
    rows = []
    for line in lines[3:]:
        c = line.replace("[", "").replace("]", "").strip()
        if c:
            rows.append(list(map(int, c.split())))
    return header, rows


def detect_structure(rows):
    """Validate the upper triangular q-ary form; return (unit block size, ln det)."""
    m = len(rows)
    assert all(len(r) == m for r in rows), "matrix is not square"
    upper = all(rows[i][j] == 0 for i in range(m) for j in range(i))
    assert upper, "matrix is not upper triangular"
    p = next(i for i in range(m) if rows[i][i] != 1)
    assert all(rows[i][i] == 1 for i in range(p))
    # Rows of the unit block are supported on {i} and [p, m)
    for i in range(p):
        assert all(rows[i][j] == 0 for j in range(i + 1, p)), "unexpected entry in unit block"
    log_det = sum(math.log(rows[i][i]) for i in range(m))
    return p, log_det


def in_lattice(B, x):
    """Test whether x belongs to the lattice of the upper triangular basis B."""
    m = len(B)
    s = [0] * m
    for j in range(m):
        r = x[j] - s[j]
        if r % B[j][j]:
            return False
        c = r // B[j][j]
        if c:
            row = B[j]
            for k in range(j, m):
                if row[k]:
                    s[k] += c * row[k]
    return True


def delta_of_beta(b):
    return ((math.pi * b) ** (1 / b) * b / (2 * math.pi * math.e)) ** (1 / (2 * (b - 1)))


def predict(log_det, d, beta):
    ld = math.log(delta_of_beta(beta))
    return math.exp(d * ld + log_det / d)


def optimal_dim(log_det, beta):
    return math.sqrt(log_det / math.log(delta_of_beta(beta)))


def b0_norm(B):
    return math.sqrt(sum(int(B[0, j]) ** 2 for j in range(B.ncols)))


def rhf(g6k):
    d = g6k.full_n
    lv = 0.5 * sum(math.log(g6k.M.get_r(i, i)) for i in range(d))
    return math.exp((0.5 * math.log(g6k.M.get_r(0, 0)) - lv / d) / d)


def best_nontrivial(B, q):
    """Norm of the shortest basis vector, excluding trivial multiples of q*e_i."""
    best = None
    for i in range(B.nrows):
        nz = [int(B[i, j]) for j in range(B.ncols) if B[i, j] != 0]
        if len(nz) == 1 and nz[0] % q == 0:
            continue
        n = math.sqrt(sum(v * v for v in nz))
        if best is None or n < best:
            best = n
    return best if best is not None else float('inf')


def make_siever(A, params, ftype):
    """Build the GSO object explicitly, falling back if a float type is unavailable."""
    last = None
    for ft in dict.fromkeys([ftype, "long double", "double"]):
        try:
            d = A.nrows
            M = GSO.Mat(A, float_type=ft, U=IntegerMatrix.identity(d),
                        UinvT=IntegerMatrix.identity(d))
            M.update_gso()
            log(f"G6K GSO float type: {ft}")
            return Siever(M, params)
        except ValueError as e:
            log(f"float type '{ft}' failed: {e}")
            last = e
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="1125.txt")
    ap.add_argument("--keep", type=int, default=0, help="number of unit rows K to keep (0 = auto)")
    ap.add_argument("--seed", type=int, default=0, help="seed for row subset selection")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--float-type", default="long double")
    ap.add_argument("--pre-bkz", default="20,30")
    ap.add_argument("--betas", default="40,50,60,70,75,80,85,90,95")
    ap.add_argument("--jump", type=int, default=3)
    ap.add_argument("--tours", type=int, default=1)
    ap.add_argument("--target", type=float, default=0.0,
                    help="target norm (0 = third header value)")
    args = ap.parse_args()

    header, B_full = load_challenge(args.file)
    m = len(B_full)
    p, log_det = detect_structure(B_full)
    q = max(B_full[i][i] for i in range(len(B_full)))
    tail = m - p
    betas = [int(x) for x in args.betas.split(",") if x.strip()]
    pre = [int(x) for x in args.pre_bkz.split(",") if x.strip()]

    rho = args.target
    if rho <= 0:
        try:
            rho = float(header[2])
        except Exception:
            rho = 0.0
    log(f"Header: {header} | m={m} | unit block p={p}, q-block={tail} | ln(det)={log_det:.1f}")

    K = args.keep
    if K <= 0:
        d_opt = optimal_dim(log_det, max(betas))
        K = max(10, min(p, int(round(d_opt)) - tail))
    d = K + tail
    log(f"Sublattice: K={K} unit rows + {tail} q-rows => dimension d={d} "
        f"(optimal ~{optimal_dim(log_det, max(betas)):.0f})")

    log("GSA estimate of the shortest reachable norm:")
    for b in sorted(set(betas + [110, 130, 150, 165])):
        log(f"   beta={b:3d}  delta={delta_of_beta(b):.5f}  norm ~ {predict(log_det, d, b):.1f}")
    if rho > 0:
        need = next((b for b in range(40, 400) if predict(log_det, d, b) <= rho), None)
        log(f"Target norm {rho}: required beta ~ {need}")
        if need and need > max(betas) + 10:
            log("WARNING: target is far beyond the selected betas. Check the header values.")

    wd = args.workdir or f"ckpt_k{K}_s{args.seed}"
    os.makedirs(wd, exist_ok=True)
    basis_path, state_path = os.path.join(wd, "current_basis.txt"), os.path.join(wd, "state.json")

    rnd = random.Random(args.seed)
    S = sorted(rnd.sample(range(p), K))
    idx = S + list(range(p, m))              # selected rows and columns coincide
    idx_set = set(idx)
    for i in idx:
        assert all(B_full[i][j] == 0 for j in range(m) if j not in idx_set), \
            f"row {i} has entries outside the selected columns"

    def expand(Bsub):
        x = [0] * m
        for t, j in enumerate(idx):
            x[j] = int(Bsub[0, t])
        return x

    steps = ["lll"] + [f"pre{b}" for b in pre] + [f"b{b}" for b in betas]
    sig = {"K": K, "seed": args.seed}
    if os.path.exists(state_path) and os.path.exists(basis_path) \
            and json.load(open(state_path)).get("sig") == sig:
        state = json.load(open(state_path))
        A = IntegerMatrix.from_file(basis_path)
        if rho > 0 and state["best"] is not None and state["best"] >= rho:
            state["best"] = None   # discard records that do not beat the target
        log(f"Checkpoint: completed steps {state['done']} | best {state['best']}")
    else:
        state = {"sig": sig, "done": [], "best": None}
        A = IntegerMatrix(d, d)
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                A[a, b] = B_full[i][j]

    def checkpoint(B, step=None):
        atomic_write(basis_path, str(B))
        if step is not None:
            state["done"].append(step)
        atomic_write(state_path, json.dumps(state))

    def record_best(B, tag):
        n = b0_norm(B)
        thr = rho if rho > 0 else q
        log(f"   b0={n:.2f} | shortest non-trivial basis vector={best_nontrivial(B, q):.2f} "
            f"| threshold={thr}")
        if n < thr and (state["best"] is None or n < state["best"]):
            x = expand(B)
            ok = in_lattice(B_full, x)
            nx = math.sqrt(sum(v * v for v in x))
            if not ok:
                log("!!! VERIFICATION FAILED: vector is not in the original lattice, not saved")
                return n
            state["best"] = n
            atomic_write(os.path.join(wd, "best_submission.txt"),
                         f"# Norm: {nx:.4f}\n[" + " ".join(map(str, x)) + "]")
            log(f">>> NEW BEST: {nx:.4f} ({tag}) [membership verified] -> best_submission.txt")
        return n

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    g6k = None
    goal_r0 = rho ** 2 - 0.5 if rho > 0 else None   # squared norms are integers: enforce norm < rho

    try:
        for step in steps:
            if step in state["done"]:
                continue
            t0 = time.time()
            if step == "lll":
                log("LLL (fplll wrapper)")
                LLL.reduction(A)
                checkpoint(A, step)
                log(f"LLL | {time.time() - t0:.1f}s | norm {record_best(A, 'lll'):.4f}")
            elif step.startswith("pre"):
                b = int(step[3:])
                log(f"fplll BKZ-{b} (auto-abort)")
                par = BKZ.Param(block_size=b, strategies=BKZ.DEFAULT_STRATEGY,
                                flags=BKZ.AUTO_ABORT | BKZ.MAX_LOOPS, max_loops=10)
                BKZ.reduction(A, par, float_type="long double")
                checkpoint(A, step)
                log(f"{step} | {time.time() - t0:.1f}s | norm {record_best(A, step):.4f}")
            else:
                beta = int(step[1:])
                if g6k is None:
                    kw = dict(threads=args.threads)
                    if args.gpus:
                        kw["gpus"] = args.gpus
                    g6k = make_siever(A, SieverParams(**kw), args.float_type)
                for t in range(args.tours):
                    t1 = time.time()
                    kw = {"goal_r0": goal_r0} if goal_r0 else {}
                    pump_n_jump_bkz_tour(g6k, dummy_tracer, beta, jump=args.jump, **kw)
                    Bc = g6k.M.B
                    n = record_best(Bc, f"beta={beta} tour={t + 1}")
                    log(f"PNJ-BKZ-{beta} tour {t + 1}/{args.tours} | {time.time() - t1:.1f}s | "
                        f"norm {n:.4f} | rhf {rhf(g6k):.6f}")
                    checkpoint(Bc)
                    if rho > 0 and n < rho:
                        log("TARGET NORM REACHED.")
                        checkpoint(Bc, step)
                        return
                checkpoint(g6k.M.B, step)
    except KeyboardInterrupt:
        log("Interrupted - saving basis...")
        checkpoint(g6k.M.B if g6k is not None else A)
        sys.exit(130)
    log("Done.")


if __name__ == "__main__":
    FPLLL.set_precision(256)
    main()

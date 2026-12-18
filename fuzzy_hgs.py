"""
fuzzy_hgs.py  --  Fuzzy-HGS: online fuzzy control of parent selection in PyVRP's hybrid genetic search (CVRP).
Reproduces all experiments of the paper.

Requires:  pip install pyvrp==0.10.1 pandas scipy
Implements HGS (PyVRP 0.10.1), Fuzzy-HGS (expert), Tuned Fuzzy-HGS and Static-HGS
on exactly the same code path (only parent selection differs).

STEPS (run in a terminal, in the folder containing this file):

  1) python fuzzy_hgs.py download             # 30 test instances + X-n214-k11
  2) python fuzzy_hgs.py smoke                # 2-minute check that everything works
  3) python fuzzy_hgs.py tune-grid            # grid search for Static-HGS -> static_grid.json
  4) python fuzzy_hgs.py run --exp static_grid --jobs 2
  5) python fuzzy_hgs.py run --exp baseline  --jobs 2   # HGS + Tuned re-run on SAME machine
  6) python fuzzy_hgs.py run --exp profile   --jobs 2
  7) python fuzzy_hgs.py run --exp iterlimit --jobs 2
     python fuzzy_hgs.py run --exp iterlimit --jobs 2 --seed-from 5 --seed-to 20 --methods "HGS,Tuned Fuzzy-HGS"
  8) python fuzzy_hgs.py run --exp ablation   --jobs 2
  9) python fuzzy_hgs.py run --exp longbudget --jobs 2
 10) python fuzzy_hgs.py analyse

Every run is appended to results_revision.csv; stopping and restarting skips finished runs.
--jobs = number of parallel runs; use at most the number of physical cores and keep
the computer otherwise idle.
"""
import argparse, csv, json, os, platform, random, subprocess, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor

from pyvrp import (GeneticAlgorithm, PenaltyManager, Population, RandomNumberGenerator,
                   Solution, read)
from pyvrp.crossover import selective_route_exchange as srex
from pyvrp.diversity import broken_pairs_distance as bpd
from pyvrp.search import NODE_OPERATORS, ROUTE_OPERATORS, LocalSearch, compute_neighbours

# ---------------------------------------------------------------------------------
INSTANCES = ["X-n200-k36", "X-n219-k73", "X-n237-k14", "X-n256-k16", "X-n275-k28", "X-n294-k50",
             "X-n303-k21", "X-n327-k20", "X-n344-k43", "X-n367-k17", "X-n393-k38", "X-n420-k130",
             "X-n439-k37", "X-n469-k138", "X-n502-k39", "X-n524-k153", "X-n548-k50", "X-n573-k30",
             "X-n599-k92", "X-n627-k43", "X-n655-k131", "X-n685-k75", "X-n716-k35", "X-n749-k98",
             "X-n783-k48", "X-n819-k171", "X-n856-k95", "X-n895-k37", "X-n936-k151", "X-n979-k58"]
TRAIN = "X-n214-k11"
SHORT_RUNS = ["X-n327-k20", "X-n420-k130", "X-n573-k30", "X-n627-k43",
              "X-n716-k35", "X-n749-k98", "X-n783-k48", "X-n979-k58"]
# Median HGS iterations per instance in the original runs (Table S10) = iteration budget
ITER_BUDGET = {"X-n200-k36": 1116, "X-n219-k73": 2488, "X-n237-k14": 2311, "X-n256-k16": 2258,
               "X-n275-k28": 2406, "X-n294-k50": 1724, "X-n303-k21": 1420, "X-n327-k20": 701,
               "X-n344-k43": 993, "X-n367-k17": 842, "X-n393-k38": 802, "X-n420-k130": 755,
               "X-n439-k37": 1726, "X-n469-k138": 780, "X-n502-k39": 1003, "X-n524-k153": 982,
               "X-n548-k50": 1088, "X-n573-k30": 531, "X-n599-k92": 815, "X-n627-k43": 517,
               "X-n655-k131": 1053, "X-n685-k75": 855, "X-n716-k35": 258, "X-n749-k98": 602,
               "X-n783-k48": 373, "X-n819-k171": 608, "X-n856-k95": 1184, "X-n895-k37": 614,
               "X-n936-k151": 881, "X-n979-k58": 188}
BKS = {'X-n200-k36': 58578, 'X-n219-k73': 117595, 'X-n237-k14': 27042, 'X-n256-k16': 18839,
       'X-n275-k28': 21245, 'X-n294-k50': 47161, 'X-n303-k21': 21736, 'X-n327-k20': 27532,
       'X-n344-k43': 42050, 'X-n367-k17': 22814, 'X-n393-k38': 38260, 'X-n420-k130': 107798,
       'X-n439-k37': 36391, 'X-n469-k138': 221824, 'X-n502-k39': 69226, 'X-n524-k153': 154593,
       'X-n548-k50': 86700, 'X-n573-k30': 50673, 'X-n599-k92': 108451, 'X-n627-k43': 62164,
       'X-n655-k131': 106780, 'X-n685-k75': 68205, 'X-n716-k35': 43373, 'X-n749-k98': 77269,
       'X-n783-k48': 72386, 'X-n819-k171': 158121, 'X-n856-k95': 88965, 'X-n895-k37': 53860,
       'X-n936-k151': 132715, 'X-n979-k58': 118976}
URL = "https://raw.githubusercontent.com/vidalt/HGS-CVRP/main/Instances/CVRP/{}.vrp"
DATA = "data"
OUT = "results_revision.csv"

EXPERT = {"m_div": 0.50, "m_imp": 0.50,
          "k":  [[2.00, 2.00, 3.00], [2.00, 3.00, 4.00], [3.00, 4.00, 5.00]],
          "lb": [[0.350, 0.250, 0.150], [0.250, 0.150, 0.100], [0.150, 0.100, 0.050]]}
TUNED = {"m_div": 0.647, "m_imp": 0.167,
         "k":  [[2.21, 2.33, 2.12], [1.50, 3.55, 3.41], [2.73, 3.57, 5.89]],
         "lb": [[0.356, 0.218, 0.150], [0.233, 0.080, 0.078], [0.357, 0.066, 0.000]]}
DIV_ONLY = dict(TUNED, clamp_imp=0.167)   # ablation: improvement fixed at its Medium centre
IMP_ONLY = dict(TUNED, clamp_div=0.647)   # ablation: diversity fixed at its Medium centre
LONG = ["X-n200-k36", "X-n256-k16", "X-n303-k21", "X-n367-k17", "X-n439-k37",
        "X-n502-k39", "X-n599-k92", "X-n685-k75", "X-n783-k48", "X-n895-k37"]


def static_rules(k, lb):
    return {"m_div": 0.5, "m_imp": 0.5, "k": [[k] * 3] * 3, "lb": [[lb] * 3] * 3}


def n_customers(name):
    return int(name.split("-n")[1].split("-")[0]) - 1


# ---------------------------------------------------------------------------------
# Fuzzy controller (zero-order Takagi-Sugeno, 3x3 rules, min AND, weighted average)
# ---------------------------------------------------------------------------------
def tri3(x, m):
    """Memberships (Low, Medium, High) for triangular sets centred at (0, m, 1)."""
    if x <= m:
        return (1 - x / m, x / m, 0.0)
    return (0.0, (1 - x) / (1 - m), (x - m) / (1 - m))


def controller(delta, iota, rb):
    md, mi = tri3(delta, rb["m_div"]), tri3(iota, rb["m_imp"])
    sw = sk = sl = 0.0
    for a in range(3):
        for b in range(3):
            w = min(md[a], mi[b])
            sw += w; sk += w * rb["k"][a][b]; sl += w * rb["lb"][a][b]
    k = max(1, int(round(sk / sw)))
    lb = sl / sw
    return k, lb, max(0.5, lb + 0.2)


class ControlledPopulation(Population):
    """PyVRP Population whose parent selection uses the current (k, lb, ub)."""
    k, lb, ub = 2, 0.1, 0.5          # PyVRP defaults

    def select(self, rng, cost_evaluator, k=2):
        self._update_fitness(cost_evaluator)
        first = self._tournament(rng, self.k)
        second = self._tournament(rng, self.k)
        div = self._op(first, second)
        tries = 1
        while not (self.lb <= div <= self.ub) and tries <= 10:
            tries += 1
            second = self._tournament(rng, self.k)
            div = self._op(first, second)
        return first, second


class Stop:
    """Stopping criterion that also runs the controller every M iterations.
    PyVRP calls it once per iteration with the current best cost."""

    def __init__(self, pop, rules, rng, time_limit, max_iters, window, every, trace):
        self.pop, self.rules, self.rng = pop, rules, rng
        self.tl, self.mi, self.W, self.M, self.trace = time_limit, max_iters, window, every, trace
        self.t0 = time.perf_counter()
        self.calls = 0; self.best = float("inf"); self.since = 0; self.ctrl_time = 0.0

    def __call__(self, best_cost):
        it = self.calls          # iterations completed so far
        self.calls += 1
        if best_cost < self.best:
            self.best, self.since = best_cost, 0
        elif it > 0:
            self.since += 1
        if self.rules is not None and it > 0 and it % self.M == 0:
            t = time.perf_counter()
            sols = list(self.pop)
            sample = self.rng.sample(sols, min(10, len(sols)))
            pairs = [(a, b) for i, a in enumerate(sample) for b in sample[i + 1:]]
            delta = sum(bpd(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0
            iota = max(0.0, 1 - self.since / self.W)
            if 'clamp_div' in self.rules: delta = self.rules['clamp_div']
            if 'clamp_imp' in self.rules: iota = self.rules['clamp_imp']
            k, lb, ub = controller(delta, iota, self.rules)
            self.pop.k, self.pop.lb, self.pop.ub = k, lb, ub
            dt = time.perf_counter() - t
            self.ctrl_time += dt
            if self.trace is not None:
                self.trace.append({"iter": it, "delta": delta, "iota": iota, "k": k,
                                   "lb": lb, "ub": ub, "ctrl_seconds": dt})
        if self.mi is not None and it >= self.mi:
            return True
        return self.tl is not None and time.perf_counter() - self.t0 >= self.tl


def solve(path, seed, rules=None, time_limit=None, max_iterations=None, window=500,
          every=50, trace=None):
    data = read(path, round_func="round")
    rng = RandomNumberGenerator(seed=seed)
    ls = LocalSearch(data, rng, compute_neighbours(data))
    for op in NODE_OPERATORS:
        ls.add_node_operator(op(data))
    for op in ROUTE_OPERATORS:
        ls.add_route_operator(op(data))
    pm = PenaltyManager.init_from(data)
    pop = ControlledPopulation(bpd)
    init = [Solution.make_random(data, rng) for _ in range(25)]
    algo = GeneticAlgorithm(data, pm, rng, pop, ls, srex, init)
    stop = Stop(pop, rules, random.Random(seed), time_limit, max_iterations, window, every, trace)
    res = algo.run(stop, collect_stats=False)
    best = res.best
    return {"cost": int(round(best.distance())), "routes": best.num_routes(),
            "iterations": res.num_iterations, "seconds": round(res.runtime, 2),
            "feasible": best.is_feasible(), "ctrl_seconds": round(stop.ctrl_time, 4)}


# ---------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------
def cmd_download(_):
    os.makedirs(DATA, exist_ok=True)
    for name in INSTANCES + [TRAIN]:
        f = os.path.join(DATA, name + ".vrp")
        if not os.path.exists(f):
            print("downloading", name); urllib.request.urlretrieve(URL.format(name), f)
    print("done:", len(os.listdir(DATA)), "files in", DATA)


def cmd_smoke(_):
    p = os.path.join(DATA, "X-n200-k36.vrp")
    for name, rb in [("HGS", None), ("Tuned Fuzzy-HGS", TUNED)]:
        tr = []
        r = solve(p, 0, rb, time_limit=20, trace=tr)
        print(name, r, "| controller updates:", len(tr))
    print("OK - gap to BKS should be roughly 0.5-2%. BKS =", BKS["X-n200-k36"])


def cmd_tune_static(a):
    """(1+1)-ES on fixed (k, lb): same objective, steps, bounds, instance, seed, 5% budget."""
    inst = os.path.join(DATA, TRAIN + ".vrp")
    tl = a.frac * 0.2 * n_customers(TRAIN)
    seeds = [100 + i for i in range(a.seeds)]
    results = []
    for rep in range(a.repeats):
        rnd = random.Random(1000 + rep)
        base = {s: solve(inst, s, None, time_limit=tl)["cost"] for s in seeds}

        def J(k, lb):
            return sum(solve(inst, s, static_rules(k, lb), time_limit=tl)["cost"] / base[s]
                       for s in seeds) / len(seeds)
        k, lb = 2.0, 0.1
        best = J(k, lb); hist = [[0, k, lb, best]]
        for it in range(1, a.iters + 1):
            k2 = min(6.0, max(1.5, k + rnd.gauss(0, 0.6)))
            lb2 = min(0.5, max(0.0, lb + rnd.gauss(0, 0.06)))
            j2 = J(k2, lb2); hist.append([it, k2, lb2, j2])
            if j2 < best:
                k, lb, best = k2, lb2, j2
            print(f"repeat {rep} iter {it}: candidate k={k2:.2f} lb={lb2:.3f} J={j2:.5f} | best k={k:.2f} lb={lb:.3f} J={best:.5f}")
        results.append({"repeat": rep, "k": k, "lb": lb, "J": best, "history": hist})
    json.dump({"protocol": vars(a), "results": results}, open(a.out, "w"), indent=2)
    print("saved", a.out, "->", results[0]["k"], results[0]["lb"])


def cmd_tune_grid(a):
    """Grid search over fixed (k, lb) on the training instance: a stronger static baseline."""
    inst = os.path.join(DATA, TRAIN + ".vrp")
    tl = 0.05 * 0.2 * n_customers(TRAIN)
    seeds = [100, 101]
    base = {s: solve(inst, s, None, time_limit=tl)["cost"] for s in seeds}
    rows = []
    for k in (2, 3, 4, 5):
        for lb in (0.0, 0.05, 0.1, 0.2, 0.3):
            J = sum(solve(inst, s, static_rules(k, lb), time_limit=tl)["cost"] / base[s] for s in seeds) / 2
            rows.append([k, lb, J]); print(f"k={k} lb={lb:.2f} J={J:.5f}")
    k, lb, J = min(rows, key=lambda r: r[2])
    json.dump({"protocol": "grid k in 2..5, lb in {0,.05,.1,.2,.3}; X-n214-k11; seeds 100,101; 5% time",
               "results": [{"k": k, "lb": lb, "J": J}], "grid": rows}, open("static_grid.json", "w"), indent=2)
    print("best:", k, lb, J, "-> saved static_grid.json")


FIELDS = ["exp", "instance", "method", "seed", "window", "budget", "cost", "routes", "iterations",
          "seconds", "feasible", "ctrl_seconds", "n_updates", "share_lb_gt_030", "mean_lb",
          "share_lb_zero"]


def job(j):
    exp, inst, method, seed, rb, window, tl, it = j
    tr = [] if exp == "profile" else None
    r = solve(os.path.join(DATA, inst + ".vrp"), seed, rb, time_limit=tl, max_iterations=it,
              window=window, trace=tr)
    row = {"exp": exp, "instance": inst, "method": method, "seed": seed, "window": window,
           "budget": tl if tl else it, **r}
    if tr:
        row.update(n_updates=len(tr), share_lb_gt_030=sum(t["lb"] > 0.30 for t in tr) / len(tr),
                   mean_lb=sum(t["lb"] for t in tr) / len(tr),
                   share_lb_zero=sum(t["lb"] < 1e-9 for t in tr) / len(tr))
        json.dump(tr, open(f"trace_{inst}_{method.replace(' ', '_')}_{seed}.json", "w"))
    return row


def cmd_run(a):
    try:
        cpu = [l for l in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()
               if "Model name" in l][0].split(":", 1)[1].strip()
    except Exception:
        cpu = platform.processor() or platform.machine()
    print("CPU:", cpu, "| cores:", os.cpu_count())
    st = None
    if a.exp in ("static", "iterlimit", "static_grid"):
        f = "static_grid.json" if a.exp == "static_grid" or os.path.exists("static_grid.json") else a.static
        p = json.load(open(f))["results"][0]
        st = static_rules(p["k"], p["lb"])
        print("static (k, lb) from", f, ":", p["k"], p["lb"])
    M = {"HGS": None, "Fuzzy-HGS": EXPERT, "Tuned Fuzzy-HGS": TUNED, "Static-HGS": st}
    jobs = []
    for inst in INSTANCES:
        tl = 0.2 * n_customers(inst)
        S = range(a.seed_from, a.seed_to)
        if a.exp == "static_grid":
            jobs += [(a.exp, inst, "Static-HGS (grid)", s, st, 500, tl, None) for s in S]
        elif a.exp == "static":
            jobs += [(a.exp, inst, "Static-HGS", s, st, 500, tl, None) for s in S]
        elif a.exp == "baseline":
            jobs += [(a.exp, inst, m, s, M[m], 500, tl, None) for m in ("HGS", "Tuned Fuzzy-HGS") for s in S]
        elif a.exp == "iterlimit":
            jobs += [(a.exp, inst, m, s, M[m], 500, None, ITER_BUDGET[inst]) for m in a.methods.split(",") for s in S]
        elif a.exp == "ablation":
            jobs += [(a.exp, inst, m, s, rb, 500, None, ITER_BUDGET[inst])
                     for m, rb in (("Diversity-only", DIV_ONLY), ("Improvement-only", IMP_ONLY)) for s in S]
        elif a.exp == "longbudget" and inst in LONG:
            jobs += [(a.exp, inst, m, s, M[m], 500, 3 * tl, None) for m in ("HGS", "Tuned Fuzzy-HGS") for s in S]
        elif a.exp == "window" and inst in SHORT_RUNS:
            jobs += [(a.exp, inst, "Tuned Fuzzy-HGS", s, TUNED, w, tl, None) for w in (100, 250) for s in S]
        elif a.exp == "profile":
            jobs += [(a.exp, inst, m, 0, M[m], 500, tl, None) for m in ("Fuzzy-HGS", "Tuned Fuzzy-HGS")]
    done = set()
    if os.path.exists(OUT):
        done = {(r["exp"], r["instance"], r["method"], int(r["seed"]), int(r["window"]))
                for r in csv.DictReader(open(OUT))}
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3], j[5]) not in done]
    hours = sum(j[6] or j[7] / 15 for j in jobs) / 3600
    print(f"{len(jobs)} runs to do, ~{hours:.1f} CPU-hours (~{hours / a.jobs:.1f} h with --jobs {a.jobs})")
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        with ProcessPoolExecutor(a.jobs) as ex:
            for row in ex.map(job, jobs):
                w.writerow(row); f.flush()
                print(f"{row['exp']:9s} {row['instance']:12s} {row['method']:16s} seed {row['seed']} "
                      f"cost {row['cost']} iters {row['iterations']}")


def cmd_analyse(_):
    import numpy as np, pandas as pd
    from scipy import stats
    d = pd.read_csv(OUT)
    lines = []
    P = lambda *x: (print(*x), lines.append(" ".join(map(str, x))))

    def compare(df, a, b):
        X = df.pivot_table(index=["instance", "seed"], columns="method", values="cost").dropna(subset=[a, b])
        I = (100 * (X[a] - X[b]) / X[b]).groupby("instance").mean()
        rng = np.random.default_rng(1)
        bs = I.values[rng.integers(0, len(I), (20000, len(I)))].mean(1)
        return (f"{a} vs {b}: mean {I.mean():+.3f}% [95% CI {np.percentile(bs, 2.5):+.3f}, "
                f"{np.percentile(bs, 97.5):+.3f}], improved {(I < 0).sum()}/{len(I)}, "
                f"Wilcoxon p={stats.wilcoxon(I).pvalue:.4g}")

    for exp, pairs in [("static+baseline", [("Static-HGS", "HGS"), ("Tuned Fuzzy-HGS", "Static-HGS"),
                                            ("Tuned Fuzzy-HGS", "HGS")]),
                       ("static_grid+baseline", [("Static-HGS (grid)", "HGS"),
                                                 ("Tuned Fuzzy-HGS", "Static-HGS (grid)")]),
                       ("iterlimit", [("Fuzzy-HGS", "HGS"), ("Tuned Fuzzy-HGS", "HGS"), ("Static-HGS", "HGS"),
                                      ("Tuned Fuzzy-HGS", "Static-HGS")])]:
        sub = d[d.exp.isin(exp.split("+"))]
        if sub.empty:
            continue
        P(f"\n== {exp} ==")
        for a, b in pairs:
            if {a, b} <= set(sub.method):
                P(compare(sub, a, b))
        sub = sub.assign(gap_bks=100 * (sub.cost - sub.instance.map(BKS)) / sub.instance.map(BKS))
        P("mean gap to BKS (%):", sub.groupby("method").gap_bks.mean().round(3).to_dict())
    w = d[d.exp == "window"]
    if not w.empty:
        P("\n== window (Tuned, short-run instances): mean cost by W ==")
        P(w.groupby(["instance", "window"]).cost.mean().unstack().round(0).to_string())
    p = d[d.exp == "profile"]
    if not p.empty:
        P("\n== profile ==")
        p = p.assign(share=100 * p.ctrl_seconds / p.seconds)
        P(p.groupby("method")[["share", "share_lb_gt_030", "share_lb_zero"]].agg(["mean", "max"]).round(4).to_string())
        P("(share = % of run time inside the controller)")
    open("analysis_output.txt", "w").write("\n".join(lines))
    print("\nsaved analysis_output.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("download"); sp.add_parser("smoke"); sp.add_parser("analyse"); sp.add_parser("tune-grid")
    t = sp.add_parser("tune-static")
    t.add_argument("--iters", type=int, default=2); t.add_argument("--seeds", type=int, default=1)
    t.add_argument("--repeats", type=int, default=1); t.add_argument("--frac", type=float, default=0.05)
    t.add_argument("--out", default="static_params.json")
    r = sp.add_parser("run")
    r.add_argument("--exp", required=True, choices=["static", "static_grid", "baseline", "iterlimit", "window", "profile", "ablation", "longbudget"])
    r.add_argument("--jobs", type=int, default=1); r.add_argument("--seed-from", type=int, default=0); r.add_argument("--seed-to", type=int, default=5)
    r.add_argument("--methods", default="HGS,Fuzzy-HGS,Tuned Fuzzy-HGS,Static-HGS"); r.add_argument("--static", default="static_params.json")
    a = ap.parse_args()
    {"download": cmd_download, "smoke": cmd_smoke, "tune-static": cmd_tune_static,
     "run": cmd_run, "analyse": cmd_analyse, "tune-grid": cmd_tune_grid}[a.cmd](a)


if __name__ == "__main__":
    main()

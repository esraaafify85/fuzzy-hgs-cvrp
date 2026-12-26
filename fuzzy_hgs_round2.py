"""
fuzzy_hgs_round2.py -- second-round experiments for information-4768317 (Reviewer 1, round 2).

Requires:  pip install pyvrp==0.10.1 pandas scipy
All runs are ITERATION-LIMITED (same budgets as the paper's iteration-limited experiment,
seeds 0-4), so results do not depend on the Colab machine and can be paired with the
HGS / Tuned runs already in results_revision.csv.

STEPS (Colab cells, each starts with !):
  1) python fuzzy_hgs_round2.py download
  2) python fuzzy_hgs_round2.py run --exp diag   --jobs 2   # point 7:  60 runs  (~0.8 h)
  3) python fuzzy_hgs_round2.py run --exp konly  --jobs 2   # point 6: 150 runs  (~2 h)
  4) python fuzzy_hgs_round2.py run --exp lbonly --jobs 2   # point 6: 150 runs  (~2 h)
  5) python fuzzy_hgs_round2.py run --exp wnorm  --jobs 2   # point 5: 150 runs  (~2 h)
  6) python fuzzy_hgs_round2.py tune --rep A                 # point 1: tuning repeat A (~30 min)
     python fuzzy_hgs_round2.py tune --rep B
     python fuzzy_hgs_round2.py tune --rep C
  7) python fuzzy_hgs_round2.py run --exp tunerep --jobs 2  # point 1: 450 runs  (~6 h)

Every run is appended to results_round2.csv; if Colab stops, just run the same cell again:
finished runs are skipped. Download results_round2.csv and tuned_*.json at the end.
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
OUT = "results_round2.csv"

EXPERT = {"m_div": 0.50, "m_imp": 0.50,
          "k":  [[2.00, 2.00, 3.00], [2.00, 3.00, 4.00], [3.00, 4.00, 5.00]],
          "lb": [[0.350, 0.250, 0.150], [0.250, 0.150, 0.100], [0.150, 0.100, 0.050]]}
TUNED = {"m_div": 0.647, "m_imp": 0.167,
         "k":  [[2.21, 2.33, 2.12], [1.50, 3.55, 3.41], [2.73, 3.57, 5.89]],
         "lb": [[0.356, 0.218, 0.150], [0.233, 0.080, 0.078], [0.357, 0.066, 0.000]]}
DIV_ONLY = dict(TUNED, clamp_imp=0.167)   # improvement clamped to its Medium centre
IMP_ONLY = dict(TUNED, clamp_div=0.647)   # diversity clamped to its Medium centre
# k-only / lb-only: the other parameter fixed at its PyVRP default (k=2, lb=0.1)
K_ONLY = dict(TUNED, lb=[[0.1] * 3] * 3)
LB_ONLY = dict(TUNED, k=[[2.0] * 3] * 3)
# training instances for the tuning-robustness repeats (none is in the test set)
TUNE_REPEATS = [("A", "X-n214-k11", 200), ("B", "X-n251-k28", 300), ("C", "X-n322-k28", 400)]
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

    # selection diagnostics (reviewer request): counts per run
    n_sel = n_fail = n_below = n_above = n_ident = 0
    sum_tries = sum_d = 0.0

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
        self.n_sel += 1; self.sum_tries += tries; self.sum_d += div
        if not (self.lb <= div <= self.ub):
            self.n_fail += 1
            if div < self.lb: self.n_below += 1
            else: self.n_above += 1
        if div < 1e-12: self.n_ident += 1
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
            "feasible": best.is_feasible(), "ctrl_seconds": round(stop.ctrl_time, 4),
            "sel_calls": pop.n_sel, "fail_share": pop.n_fail / max(1, pop.n_sel),
            "below_lb_share": pop.n_below / max(1, pop.n_sel), "above_ub_share": pop.n_above / max(1, pop.n_sel),
            "identical_share": pop.n_ident / max(1, pop.n_sel),
            "mean_tries": pop.sum_tries / max(1, pop.n_sel), "mean_parent_dist": pop.sum_d / max(1, pop.n_sel)}



# ---------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------
def cmd_download(_):
    os.makedirs(DATA, exist_ok=True)
    for name in INSTANCES + [t[1] for t in TUNE_REPEATS]:
        f = os.path.join(DATA, name + ".vrp")
        if not os.path.exists(f):
            print("downloading", name); urllib.request.urlretrieve(URL.format(name), f)
    print("done:", len(os.listdir(DATA)), "files in", DATA)


def _tune_eval(args):
    inst, s, th, iters = args
    return solve(inst, s, th, max_iterations=iters)["cost"]


def cmd_tune(a):
    """Tuning repeat with an ITERATION budget (independent of machine speed):
    (1+1)-ES from the expert rules, same step sizes and bounds as the paper,
    J = mean cost ratio Fuzzy/HGS over the training seeds."""
    tag, train, seed = [t for t in TUNE_REPEATS if t[0] == a.rep][0]
    inst = os.path.join(DATA, train + ".vrp")
    seeds = [seed + i for i in range(a.seeds)]
    rnd = random.Random(seed)
    ex = ProcessPoolExecutor(2)
    base = dict(zip(seeds, ex.map(_tune_eval, [(inst, s, None, a.run_iters) for s in seeds])))

    def J(th):
        c = list(ex.map(_tune_eval, [(inst, s, th, a.run_iters) for s in seeds]))
        return sum(ci / base[s] for ci, s in zip(c, seeds)) / len(seeds)

    clip = lambda x, lo, hi: min(hi, max(lo, x))
    th = json.loads(json.dumps(EXPERT)); best = J(th); hist = [best]
    print(f"repeat {tag} ({train}) expert J={best:.5f}")
    for it in range(1, a.iters + 1):
        c = {"m_div": clip(th["m_div"] + rnd.gauss(0, 0.1), 0.1, 0.9),
             "m_imp": clip(th["m_imp"] + rnd.gauss(0, 0.1), 0.1, 0.9),
             "k": [[clip(v + rnd.gauss(0, 0.6), 1.5, 6.0) for v in row] for row in th["k"]],
             "lb": [[clip(v + rnd.gauss(0, 0.06), 0.0, 0.5) for v in row] for row in th["lb"]]}
        j = J(c); hist.append(j)
        if j < best:
            th, best = c, j
        print(f"repeat {tag} ({train}) iter {it}: candidate J={j:.5f} | best J={best:.5f}")
    json.dump({"repeat": tag, "train": train, "seed": seed, "es_iters": a.iters, "seeds": seeds,
               "run_iterations": a.run_iters, "J_expert": hist[0], "J_history": hist,
               "J_best": best, "rules": th}, open(f"tuned2_{tag}.json", "w"), indent=2)
    print("saved", f"tuned2_{tag}.json", "J =", round(best, 5))


FIELDS = ["exp", "instance", "method", "seed", "window", "budget", "cost", "routes", "iterations",
          "seconds", "feasible", "ctrl_seconds", "sel_calls", "fail_share", "below_lb_share",
          "above_ub_share", "identical_share", "mean_tries", "mean_parent_dist"]


def job(j):
    exp, inst, method, seed, rb, window, it = j
    r = solve(os.path.join(DATA, inst + ".vrp"), seed, rb, max_iterations=it, window=window)
    return {"exp": exp, "instance": inst, "method": method, "seed": seed, "window": window,
            "budget": it, **r}


def cmd_run(a):
    try:
        cpu = [l for l in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()
               if "Model name" in l][0].split(":", 1)[1].strip()
    except Exception:
        cpu = platform.processor() or platform.machine()
    print("CPU:", cpu, "| cores:", os.cpu_count())
    S = range(5)
    jobs = []
    for inst in INSTANCES:
        B = ITER_BUDGET[inst]
        if a.exp == "diag":
            jobs += [(a.exp, inst, m, 0, rb, 500, B) for m, rb in (("HGS", None), ("Tuned Fuzzy-HGS", TUNED))]
        elif a.exp == "konly":
            jobs += [(a.exp, inst, "k-only", s, K_ONLY, 500, B) for s in S]
        elif a.exp == "lbonly":
            jobs += [(a.exp, inst, "lb-only", s, LB_ONLY, 500, B) for s in S]
        elif a.exp == "wnorm":
            W = max(25, round(0.2 * B))
            jobs += [(a.exp, inst, "Tuned W=0.2B", s, TUNED, W, B) for s in S]
        elif a.exp == "tunerep":
            for tag, _, _ in TUNE_REPEATS[1:]:  # repeat A returned the expert rules (already tested)
                f = f"tuned2_{tag}.json"
                if not os.path.exists(f):
                    sys.exit(f"{f} missing: run  python fuzzy_hgs_round2.py tune --rep {tag}  first")
                rb = json.load(open(f))["rules"]
                jobs += [(a.exp, inst, f"Tuned2-{tag}", s, rb, 500, B) for s in S]
    done = set()
    if os.path.exists(OUT):
        done = {(r["exp"], r["instance"], r["method"], int(r["seed"])) for r in csv.DictReader(open(OUT))}
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    hours = sum(j[6] / 11 for j in jobs) / 3600
    print(f"{len(jobs)} runs to do, ~{hours / a.jobs:.1f} h with --jobs {a.jobs}")
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        with ProcessPoolExecutor(a.jobs) as ex:
            for row in ex.map(job, jobs):
                w.writerow(row); f.flush()
                print(f"{row['exp']:7s} {row['instance']:12s} {row['method']:16s} seed {row['seed']} "
                      f"cost {row['cost']} iters {row['iterations']} fail {row['fail_share']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("download")
    t = sp.add_parser("tune")
    t.add_argument("--rep", required=True, choices=["A", "B", "C"])
    t.add_argument("--iters", type=int, default=10); t.add_argument("--seeds", type=int, default=2)
    t.add_argument("--run-iters", dest="run_iters", type=int, default=1000)
    r = sp.add_parser("run")
    r.add_argument("--exp", required=True, choices=["diag", "konly", "lbonly", "wnorm", "tunerep"])
    r.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    {"download": cmd_download, "tune": cmd_tune, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()

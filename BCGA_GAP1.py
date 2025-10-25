import numpy as np
import random
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

# =================== GAP Reader ===================
def read_gap_instances(filename="gap2.txt"):
    with open(filename, "r") as f:
        data = [line.strip() for line in f if line.strip()]

    instances = []
    idx = 0
    while idx < len(data):
        tokens = data[idx].split()
        if len(tokens) == 1:
            m = int(tokens[0])
            idx += 1
            m2, n = map(int, data[idx].split()[:2])
            idx += 1
        else:
            m, n = map(int, tokens[:2])
            idx += 1

        c = np.array([list(map(float, data[idx + i].split())) for i in range(m)])
        idx += m
        r = np.array([list(map(float, data[idx + i].split())) for i in range(m)])
        idx += m
        b = np.array(list(map(float, data[idx].split())))
        idx += 1

        instances.append((m, n, c, r, b))
    return instances

# =================== GA Functions ===================
def random_chromosome(n, m):
    return np.random.randint(0, m, size=n)  # 1D chromosome: job -> assigned agent

def repair_chromosome(chrom, c, r, b):
    n = len(chrom)
    m = len(b)
    used = np.zeros(m)
    assign = np.zeros((m, n), dtype=int)
    
    # First pass: assign jobs, respecting capacity
    for j in range(n):
        agent = chrom[j]
        if used[agent] + r[agent, j] <= b[agent]:
            assign[agent, j] = 1
            used[agent] += r[agent, j]
        else:
            # find feasible agent
            feasible = [i for i in range(m) if used[i] + r[i, j] <= b[i]]
            if feasible:
                best = min(feasible, key=lambda i: c[i, j])
                assign[best, j] = 1
                used[best] += r[best, j]
            else:
                # no feasible agent: assign to min cost
                best = np.argmin(c[:, j])
                assign[best, j] = 1
                used[best] += r[best, j]
    
    return assign

def evaluate(assign, c, r, b):
    total_cost = np.sum(assign * c)
    used = np.sum(assign * r, axis=1)
    penalty = np.sum(np.maximum(0, used - b)) * 1000
    return total_cost + penalty, total_cost, penalty

def fitness(chrom, c, r, b):
    assign = repair_chromosome(chrom, c, r, b)
    return evaluate(assign, c, r, b)

def tournament_selection(pop, fits, k=3):
    candidates = random.sample(range(len(pop)), k)
    best = min(candidates, key=lambda i: fits[i][0])
    return pop[best].copy()

def one_point_crossover(a, b):
    pt = random.randint(1, len(a) - 1)
    return np.concatenate([a[:pt], b[pt:]]), np.concatenate([b[:pt], a[pt:]])

def mutate(chrom, m, rate=0.05):
    for j in range(len(chrom)):
        if random.random() < rate:
            chrom[j] = random.randint(0, m - 1)
    return chrom

# =================== GA Main ===================
def run_ga(m, n, c, r, b, pop_size=40, generations=100, cx_prob=0.8, mut_rate=0.05):
    pop = [random_chromosome(n, m) for _ in range(pop_size)]
    
    # Parallel fitness evaluation
    fits = Parallel(n_jobs=-1)(delayed(fitness)(ch, c, r, b) for ch in pop)
    best_hist = []

    for gen in range(generations):
        newpop = []

        # Elite preservation
        elite_idx = np.argsort([f[0] for f in fits])[:2]
        for i in elite_idx:
            newpop.append(pop[i].copy())

        while len(newpop) < pop_size:
            p1 = tournament_selection(pop, fits)
            p2 = tournament_selection(pop, fits)
            if random.random() < cx_prob:
                c1, c2 = one_point_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            c1 = mutate(c1, m, mut_rate)
            c2 = mutate(c2, m, mut_rate)
            newpop.extend([c1, c2])

        pop = newpop[:pop_size]
        fits = Parallel(n_jobs=-1)(delayed(fitness)(ch, c, r, b) for ch in pop)
        best = min(fits, key=lambda x: x[0])
        best_hist.append(best[0])

        if gen % 20 == 0 or gen == generations - 1:
            print(f"Gen {gen}: best={best[0]:.2f}, cost={best[1]:.2f}, pen={best[2]:.2f}")

    best_idx = np.argmin([f[0] for f in fits])
    best_assign = repair_chromosome(pop[best_idx], c, r, b)
    best_fit, best_cost, best_pen = evaluate(best_assign, c, r, b)
    return best_assign, best_fit, best_cost, best_pen, best_hist

# =================== Run GA for all instances ===================
instances = read_gap_instances("gap1.txt")

for inst_id, (m, n, c, r, b) in enumerate(instances, start=1):
    print("\n" + "="*60)
    print(f"Running GAP Instance {inst_id}: {m} agents × {n} jobs")
    print("="*60)

    best_assign, total, cost, pen, hist = run_ga(m, n, c, r, b)
    used = (best_assign * r).sum(axis=1)

    print("\n=== Best Solution Found ===")
    print(f"Total Objective (cost+penalty): {total}")
    print(f"Cost: {cost}, Penalty: {pen}")
    print("Used Resources:", used)
    print("Capacities:    ", b)

    df = pd.DataFrame({
        "Agent": np.arange(m),
        "Used": used,
        "Capacity": b,
        "Num_Jobs": best_assign.sum(axis=1)
    })
    print("\nAssignment Summary:")
    print(df)

    # Save convergence plot to file instead of showing it
    plt.figure()
    plt.plot(hist)
    plt.xlabel("Generation")
    plt.ylabel("Best Objective (Cost + Penalty)")
    plt.title(f"GAP Instance {inst_id}")
    plt.grid(True)
    plt.savefig(f"gap_instance_{inst_id}.png")
    plt.close()

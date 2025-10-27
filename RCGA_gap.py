import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# GAP file reader
# ============================================================
def read_gap_instances(filename="gap1.txt"):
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
        elif len(tokens) >= 2:
            m = int(tokens[0])
            n = int(tokens[1])
            idx += 1
        else:
            break

        c = np.zeros((m, n))
        for i in range(m):
            c[i] = list(map(float, data[idx].split()))
            idx += 1

        r = np.zeros((m, n))
        for i in range(m):
            r[i] = list(map(float, data[idx].split()))
            idx += 1

        b = np.array(list(map(float, data[idx].split())))
        idx += 1

        instances.append((m, n, c, r, b))
    return instances

# ============================================================
# Real-coded GA: repair and evaluation
# ============================================================
def repair_real_chrom(chrom, m, n, c, r, b):
    """
    chrom: real vector of length n, each value in [0, m)
    Returns: feasible assignment matrix (m x n)
    """
    assign = np.zeros((m, n), dtype=int)
    used = np.zeros(m)

    for j in range(n):
        # ensure valid agent index
        agent = min(max(int(chrom[j]), 0), m-1)
        if used[agent] + r[agent, j] <= b[agent]:
            assign[agent, j] = 1
            used[agent] += r[agent, j]
        else:
            feasible = [i for i in range(m) if used[i] + r[i, j] <= b[i]]
            if feasible:
                best = min(feasible, key=lambda i: c[i, j])
            else:
                best = np.argmin(c[:, j])
            assign[best, j] = 1
            used[best] += r[best, j]

    return assign

def evaluate(assign, c, r, b):
    total_cost = np.sum(assign * c)
    used = np.sum(assign * r, axis=1)
    penalty = np.sum(np.maximum(0, used - b)) * 1000
    return total_cost + penalty, total_cost, penalty

def fitness_real(chrom, m, n, c, r, b):
    assign = repair_real_chrom(chrom, m, n, c, r, b)
    return evaluate(assign, c, r, b)

# ============================================================
# GA Components (Real-coded)
# ============================================================
def random_chrom_real(m, n):
    # Each gene: real number in [0, m)
    return np.random.uniform(0, m, size=n)

def tournament_selection(pop, fits, k=3):
    candidates = random.sample(range(len(pop)), k)
    best = min(candidates, key=lambda i: fits[i][0])
    return pop[best].copy()

def simulated_binary_crossover(parent1, parent2, eta=2, m=None):
    """
    SBX crossover for real-coded GA
    """
    child1 = np.zeros_like(parent1)
    child2 = np.zeros_like(parent2)
    for i in range(len(parent1)):
        u = random.random()
        if u <= 0.5:
            beta = (2*u)**(1/(eta+1))
        else:
            beta = (1/(2*(1-u)))**(1/(eta+1))
        child1[i] = 0.5*((1+beta)*parent1[i] + (1-beta)*parent2[i])
        child2[i] = 0.5*((1-beta)*parent1[i] + (1+beta)*parent2[i])
        # clip to valid range
        if m is not None:
            child1[i] = min(max(child1[i], 0), m-1e-6)
            child2[i] = min(max(child2[i], 0), m-1e-6)
    return child1, child2

def mutate_real(chrom, m, rate=0.1, sigma=0.2):
    for i in range(len(chrom)):
        if random.random() < rate:
            chrom[i] += np.random.normal(0, sigma)
            chrom[i] = min(max(chrom[i], 0), m-1e-6)
    return chrom

# ============================================================
# GA Main Loop (Real-coded)
# ============================================================
def run_ga_real(m, n, c, r, b, pop_size=50, generations=200, cx_prob=0.9, mut_rate=0.1):
    pop = [random_chrom_real(m, n) for _ in range(pop_size)]
    fits = [fitness_real(ch, m, n, c, r, b) for ch in pop]
    best_hist = []

    for gen in range(generations):
        newpop = []
        # Elitism: keep top 2
        elite_idx = sorted(range(pop_size), key=lambda i: fits[i][0])[:2]
        for i in elite_idx:
            newpop.append(pop[i].copy())

        while len(newpop) < pop_size:
            p1 = tournament_selection(pop, fits)
            p2 = tournament_selection(pop, fits)
            if random.random() < cx_prob:
                c1, c2 = simulated_binary_crossover(p1, p2, m=m)
            else:
                c1, c2 = p1.copy(), p2.copy()
            c1 = mutate_real(c1, m, mut_rate)
            c2 = mutate_real(c2, m, mut_rate)
            newpop.extend([c1, c2])

        pop = newpop[:pop_size]
        fits = [fitness_real(ch, m, n, c, r, b) for ch in pop]
        best = min(fits, key=lambda x: x[0])
        best_hist.append(best[0])

        if gen % 50 == 0 or gen == generations - 1:
            print(f"Gen {gen:4d}: best={best[0]:.2f}, cost={best[1]:.2f}, pen={best[2]:.2f}")

    best_idx = np.argmin([f[0] for f in fits])
    best_assign = repair_real_chrom(pop[best_idx], m, n, c, r, b)
    best_fit, best_cost, best_pen = evaluate(best_assign, c, r, b)
    return best_assign, best_fit, best_cost, best_pen, best_hist

# ============================================================
# MAIN: Run GA on all instances
# ============================================================
instances = read_gap_instances("gap1.txt")

for inst_id, (m, n, c, r, b) in enumerate(instances, start=1):
    print("\n" + "="*60)
    print(f"Running GAP Instance {inst_id}: {m} agents × {n} jobs")
    print("="*60)

    best_assign, total, cost, pen, hist = run_ga_real(m, n, c, r, b)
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
        "Num_Jobs": (best_assign.sum(axis=1))
    })
    print("\nAssignment Summary:")
    print(df)

    # Plot convergence
    plt.figure()
    plt.plot(hist)
    plt.xlabel("Generation")
    plt.ylabel("Best Objective (Cost + Penalty)")
    plt.title(f"GAP Instance {inst_id}")
    plt.grid(True)
    plt.show()

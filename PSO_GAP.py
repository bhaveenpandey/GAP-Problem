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
# PSO repair and evaluation
# ============================================================
def repair_particle(pos, m, n, c, r, b):
    """
    pos: real vector of length n, each value in [0, m)
    Returns: feasible assignment matrix (m x n)
    """
    assign = np.zeros((m, n), dtype=int)
    used = np.zeros(m)

    for j in range(n):
        agent = min(max(int(pos[j]), 0), m-1)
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

# ============================================================
# PSO Components
# ============================================================
def random_particle(m, n):
    return np.random.uniform(0, m, size=n)

def pso_update(pos, vel, pbest, gbest, w=0.5, c1=1.5, c2=1.5, m=None):
    r1, r2 = np.random.rand(len(pos)), np.random.rand(len(pos))
    vel_new = w*vel + c1*r1*(pbest - pos) + c2*r2*(gbest - pos)
    pos_new = pos + vel_new
    if m is not None:
        pos_new = np.clip(pos_new, 0, m-1e-6)
    return pos_new, vel_new

# ============================================================
# PSO Main Loop
# ============================================================
def run_pso(m, n, c, r, b, swarm_size=30, generations=200, w=0.5, c1=1.5, c2=1.5):
    swarm_pos = [random_particle(m, n) for _ in range(swarm_size)]
    swarm_vel = [np.zeros(n) for _ in range(swarm_size)]
    pbest_pos = [p.copy() for p in swarm_pos]
    pbest_val = [evaluate(repair_particle(p, m, n, c, r, b), c, r, b)[0] for p in swarm_pos]

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    best_hist = []

    for gen in range(generations):
        for i in range(swarm_size):
            swarm_pos[i], swarm_vel[i] = pso_update(swarm_pos[i], swarm_vel[i], 
                                                    pbest_pos[i], gbest_pos, w, c1, c2, m)
            assign = repair_particle(swarm_pos[i], m, n, c, r, b)
            fitness = evaluate(assign, c, r, b)[0]
            if fitness < pbest_val[i]:
                pbest_val[i] = fitness
                pbest_pos[i] = swarm_pos[i].copy()

        gbest_idx = np.argmin(pbest_val)
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_val = pbest_val[gbest_idx]
        best_hist.append(gbest_val)

        if gen % 50 == 0 or gen == generations - 1:
            best_assign = repair_particle(gbest_pos, m, n, c, r, b)
            total, cost, pen = evaluate(best_assign, c, r, b)
            print(f"Gen {gen:4d}: best={total:.2f}, cost={cost:.2f}, pen={pen:.2f}")

    best_assign = repair_particle(gbest_pos, m, n, c, r, b)
    best_fit, best_cost, best_pen = evaluate(best_assign, c, r, b)
    return best_assign, best_fit, best_cost, best_pen, best_hist

# ============================================================
# MAIN: Run PSO on all instances
# ============================================================
instances = read_gap_instances("gap1.txt")

for inst_id, (m, n, c, r, b) in enumerate(instances, start=1):
    print("\n" + "="*60)
    print(f"Running GAP Instance {inst_id}: {m} agents × {n} jobs")
    print("="*60)

    best_assign, total, cost, pen, hist = run_pso(m, n, c, r, b)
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

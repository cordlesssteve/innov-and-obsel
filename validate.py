"""Step 1: validate the C simulator against the authors' jit_unit_sim_loop logic
(copied below without the @njit decorator) at the paper's Fig. 2 parameters."""
import time, numpy as np
from sim import simulate

G, r, rd, I = 4.0, 0.395, 0.4, 0.9


def authors_loop(T, dt, G, ro, re, rd, I, a, rng):
    """Verbatim logic of jit_unit_sim_loop (tag pnas), with np.random.rand -> rng.random
    and per-unit-time recording added."""
    counter = 0; occupancy = [0]; Ls = []; n0s = []
    rec = int(round(1 / dt))
    while (counter * dt) < T:
        if counter % rec == 0:
            Ls.append(len(occupancy)); n0s.append(occupancy[-1])
        innov = False
        if occupancy[-1] and rng.random() < (re * I * occupancy[-1] ** a * dt):
            occupancy.append(1); innov = True
        if len(occupancy) > 1 and rng.random() < (ro * dt):
            occupancy.pop(0)
        for x in range(len(occupancy) - 1, -1, -1):
            if x < (len(occupancy) - 1 - innov):
                if occupancy[x] and rng.random() < (occupancy[x] * re * dt):
                    occupancy[x + 1] += 1
            if occupancy[x] and rng.random() < (occupancy[x] * rd * dt):
                occupancy[x] -= 1
            if rng.random() < (G / len(occupancy) * dt):
                occupancy[x] += 1
        counter += 1
    return np.array(Ls), np.array(n0s)


def summ(Ls, n0s, burn):
    return Ls[burn:].mean(), n0s[burn:].mean()


if __name__ == "__main__":
    T, dt, burn, nseed = 600.0, 0.05, 200, 8
    print(f"Fig. 2 parameters G={G}, r={r}, r_d={rd}, I={I}; T={T}, dt={dt}, burn-in {burn}, {nseed} seeds")
    for ro in (0.5, 1.0):
        a_res, c_res, c_l1 = [], [], []
        t0 = time.time()
        for s in range(nseed):
            a_res.append(summ(*authors_loop(T, dt, G, ro, r, rd, I, 1.0, np.random.default_rng(100 + s)), burn))
        ta = time.time() - t0
        t0 = time.time()
        for s in range(nseed):
            o = simulate(G, ro, r, rd, I, T=T, dt=dt, seed=200 + s)
            c_res.append(summ(o["L"], o["n0"], burn))
            o = simulate(G, ro, r, rd, I, T=T, dt=dt, seed=300 + s, l1_rule=True)
            c_l1.append(summ(o["L"], o["n0"], burn))
        tc = time.time() - t0
        for name, res in (("authors (Python)", a_res), ("C, jit rules", c_res), ("C, +L=1 rule", c_l1)):
            res = np.array(res)
            m, se = res.mean(0), res.std(0, ddof=1) / np.sqrt(len(res))
            print(f"  r_o={ro} {name:17s}: mean L = {m[0]:6.2f} ± {se[0]:.2f}, "
                  f"mean n0 = {m[1]:.3f} ± {se[1]:.3f}")
        print(f"  theory n0 = r_o/(rI) = {ro / (r * I):.3f};  time: authors {ta:.1f}s, C (x2) {tc:.2f}s")
    # dt sensitivity of the C simulator at balance
    for dt2 in (0.05, 0.01, 0.005):
        res = np.array([summ(*(lambda o: (o["L"], o["n0"]))(simulate(G, 0.5, r, rd, I, T=T, dt=dt2, seed=400 + s)), burn)
                        for s in range(nseed)])
        print(f"  dt={dt2}: r_o=0.5 mean L = {res[:,0].mean():.2f} ± {res[:,0].std(ddof=1)/np.sqrt(nseed):.2f}, "
              f"n0 = {res[:,1].mean():.3f}")
    t0 = time.time(); simulate(G, 0.5, r, rd, I, T=2000, dt=0.01, seed=1)
    print(f"  one T=2000, dt=0.01 balance run in C: {time.time() - t0:.2f}s")

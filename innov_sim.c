/* Lee-Kempes-West (PNAS 2024) innovation-obsolescence automaton.
 * Follows jit_unit_sim_loop in innov/simple_model.py (github.com/eltrompetero/innovation,
 * tag "pnas"), event order and all. l1_rule=1 switches on the extra rule found in the
 * authors' non-jit Python path (always add an agent when the lattice has one site).
 * Records L(t), front occupancy n0(t) and total agents N(t) once per time unit.
 * Build: gcc -O3 -shared -fPIC -o libinnov.so innov_sim.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

static uint64_t s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) {            /* xoshiro256** */
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return result;
}
static inline double unif(void) { return (next() >> 11) * 0x1.0p-53; }
static void seed_rng(uint64_t seed) {   /* splitmix64 */
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
}

/* returns number of records written; *hit_cap = 1 if L reached L_cap (run stops) */
int simulate(double T, double dt, double G, double ro, double re, double rd, double I,
             double a, int L_cap, int l1_rule, uint64_t seed,
             int *L_rec, int *n0_rec, int *N_rec, int max_rec, int *hit_cap) {
    seed_rng(seed);
    int cap = L_cap + 4;
    long *occ = calloc(cap, sizeof(long));   /* ring buffer: occ[(head + x) % cap] */
    int head = 0, L = 1;
    occ[0] = 0;
    long steps = (long) llround(T / dt);
    long rec_every = (long) llround(1.0 / dt);
    int nrec = 0;
    *hit_cap = 0;
    for (long k = 0; k < steps; k++) {
        if (k % rec_every == 0 && nrec < max_rec) {
            long tot = 0;
            for (int x = 0; x < L; x++) tot += occ[(head + x) % cap];
            L_rec[nrec] = L; n0_rec[nrec] = (int) occ[(head + L - 1) % cap]; N_rec[nrec] = (int) tot;
            nrec++;
        }
        /* innovation */
        int innov = 0;
        long nf = occ[(head + L - 1) % cap];
        if (nf && unif() < re * I * pow((double) nf, a) * dt) {
            occ[(head + L) % cap] = 1; L++; innov = 1;
        }
        /* obsolescence */
        if (L > 1 && unif() < ro * dt) { occ[head] = 0; head = (head + 1) % cap; L--; }
        /* sites, front to back */
        for (int x = L - 1; x >= 0; x--) {
            long *o = &occ[(head + x) % cap];
            if (x < L - 1 - innov) {
                if (*o && unif() < (*o) * re * dt) occ[(head + x + 1) % cap] += 1;
            }
            if (*o && unif() < (*o) * rd * dt) *o -= 1;
            if (l1_rule && L == 1) *o += 1;
            else if (unif() < G / L * dt) *o += 1;
        }
        if (L >= L_cap) { *hit_cap = 1; break; }
    }
    free(occ);
    return nrec;
}

"""ctypes wrapper around innov_sim.c."""
import ctypes, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "libinnov.so")
if not os.path.exists(SO):
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", "-o", SO,
                           os.path.join(HERE, "innov_sim.c"), "-lm"])
_lib = ctypes.CDLL(SO)
_ip = ctypes.POINTER(ctypes.c_int)
_lib.simulate.restype = ctypes.c_int
_lib.simulate.argtypes = [ctypes.c_double] * 8 + [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                                   _ip, _ip, _ip, ctypes.c_int, _ip]


def simulate(G, ro, r, rd, I, T=2000.0, dt=0.01, alpha=1.0, L_cap=500, l1_rule=False, seed=0):
    """Returns dict with per-time-unit records of L, n0 (front occupancy), N (total agents)."""
    m = int(T) + 2
    L = np.zeros(m, np.int32); n0 = np.zeros(m, np.int32); N = np.zeros(m, np.int32)
    hit = ctypes.c_int(0)
    k = _lib.simulate(T, dt, G, ro, r, rd, I, alpha, L_cap, int(l1_rule), seed,
                      L.ctypes.data_as(_ip), n0.ctypes.data_as(_ip), N.ctypes.data_as(_ip),
                      m, ctypes.byref(hit))
    return {"L": L[:k], "n0": n0[:k], "N": N[:k], "hit_cap": bool(hit.value)}

# Innovation-Obsolescence Baseline

Code for "Can early dynamics predict collapse in an innovation-obsolescence
model?" (Group AAM, ESE 5420).

The repository simulates the Lee-Kempes-West innovation-obsolescence automaton
and asks how well a short observation window predicts which side of the
collapse boundary a system is on. It has three layers:

1. **Baseline** (`run_all.py`): labels runs by late-time collapse and compares a
   logistic-regression baseline against the paper's theoretical cutoff (Eq. 6)
   under nested cross-validation.
2. **Stage one** (`stage1.py`): recovers theta = r_o/r from a short window and
   decides which side of the boundary b* the system is on.
3. **Boundary study** (`boundary.py`, `robustness.py`, `intervals.py`): how long
   a system must be watched, as a function of its distance from b*, plus
   robustness checks and intervals.

## Requirements

- Python 3 with the packages in `requirements.txt` (scikit-learn also brings in
  `scipy` and `joblib`, which the scripts import directly)
- A C compiler (`gcc` or `clang`)

```bash
pip install -r requirements.txt
```

## Quick start: baseline pipeline

```bash
python3 run_all.py
```

This will:
1. Check that a C compiler and the required Python packages are available.
2. Compile `innov_sim.c` into `libinnov.so`.
3. Validate the simulator against the authors' reference values (`validate.py`).
4. Run the 1-D slice baseline (`run_slice.py`): simulation, labeling, nested
   CV, bootstrap, theory comparison, and the `baseline.png` figure.
5. Copy all outputs into `outputs/<timestamp>/` and print the headline numbers.

`run_all.py` builds `libinnov.so`, which `sim.py` and every script below
depend on. Run it (or compile the library yourself) before the later stages.

## Stage one and the boundary study

Run these in order. Each command that writes results accepts `--quick` for a
small smoke test (separate `*_quick/` output folder; never use its numbers).

```bash
# Stage one: theta recovery and side-of-boundary decision
python3 stage1.py build            # calibration (b*), training, nested CV, freeze
python3 stage1.py report           # tables from out-of-fold predictions
python3 stage1.py test             # ONCE: score frozen models on the test set
python3 stage1.py dtcheck          # rerun a subset at dt = 0.005 (limitations check)
python3 stage1_figures.py cv       # or: test, after `stage1.py test`

# Boundary study: how long must we watch, vs. distance from b*?
python3 boundary.py build
python3 boundary.py report
python3 boundary.py test           # ONCE
python3 robustness.py all          # summaries, noise, replicates, conventions
python3 robustness.py confirm      # ONCE: fresh confirmation set
python3 intervals.py               # ~2 min; error bars, run after confirm
python3 boundary_figures.py confirm   # or: cv, test
```

### Held-out sets

Test and confirmation sets are single-use. `stage1.py test`, `boundary.py test`
and `robustness.py confirm` each refuse to run a second time.

The paper's reported test set is the one scored by `robustness.py confirm`
(files named `confirm_*`). `boundary.py test` and the `test_*` files are an
earlier held-out set that the paper does not report; the summaries in
`robustness.py` were chosen after it had been scored, which is why the
confirmation set exists.

### What the boundary study compares

Decision rules (1 = "collapse side"), each scored per observation length T:

- `meanL`: window-mean L < 5. No fitted parameter; its accuracy is predicted
  from the long-run mean, variance and autocovariance of L (noise / slope).
- `logistic`: course baseline, logistic regression on degree-2 polynomial
  features of 15 summaries.
- `logit1`: logistic regression on window-mean L alone.
- `boosting`: histogram gradient boosting on the 15 summaries.

For each rule and T, a two-parameter logistic curve P(call collapse | theta) is
fitted; its width gives d95, the distance from the curve's midpoint at which 95%
of calls are correct.

### Supporting checks

- `stationarity_check.py` (~2 min): compares window means of L, n0 and N with
  the long-run mean; justifies the lower limit of theta used in `stage1.py`.
- `recheck_methods.py` (~5 min): exploratory, training runs only. Asks why
  logistic regression matches the more flexible methods in `boundary.py`.
  Run after the test set was scored.

## Files

Simulator and baseline

- `innov_sim.c`: C implementation of the simulator (compiled to `libinnov.so`)
- `sim.py`: Python wrapper around the compiled simulator
- `validate.py`: checks the simulator against the authors' reference code
- `run_slice.py`: labeling, nested CV, bootstrap, theory comparison, figure
- `run_all.py`: runs the baseline pipeline end to end

Stage one and boundary study

- `stage1.py`: theta recovery and side-of-boundary decision (build/report/test/dtcheck)
- `stage1_figures.py`: figures from the tables `stage1.py` writes
- `boundary.py`: detection time vs. distance from b* (build/report/test)
- `boundary_figures.py`: figures from the tables `boundary.py` and `robustness.py` write
- `robustness.py`: robustness pass and the single-use confirmation set
- `intervals.py`: bootstrap intervals for quantities reported without one
- `stationarity_check.py`: stationarity check behind the theta lower limit
- `recheck_methods.py`: post-hoc comparison of logistic regression with flexible methods

Output folders (`stage1_out/`, `boundary_out/`, `outputs/`) are created by the
scripts.

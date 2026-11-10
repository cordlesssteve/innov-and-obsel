# Innovation-Obsolescence Baseline

Baseline C/Python pipeline for "Can early dynamics predict collapse in an
innovation-obsolescence model?" (Group AAM).

Simulates the Lee-Kempes-West innovation-obsolescence automaton, labels runs
by late-time collapse, and compares a logistic-regression baseline against
the paper's theoretical cutoff (Eq. 6) under nested cross-validation.

## Requirements

- Python 3 with the packages in `requirements.txt`
- A C compiler (`gcc` or `clang`)

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Running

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

## Files

- `innov_sim.c` — C implementation of the simulator (compiled to `libinnov.so`)
- `sim.py` — Python wrapper around the compiled simulator
- `validate.py` — checks the simulator against the authors' reference code
- `run_slice.py` — labeling, nested CV, bootstrap, theory comparison, figure
- `run_all.py` — runs the full pipeline end to end

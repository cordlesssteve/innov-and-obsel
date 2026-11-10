#!/usr/bin/env python3
"""Run the whole baseline pipeline in one go.

    python3 run_all.py

Steps:
  1. Check that the Python packages and a C compiler are available.
  2. Compile the C simulator from source (innov_sim.c -> libinnov.so).
  3. Validate the simulator against the authors' code (validate.py).
  4. Run the 1-D slice baseline (run_slice.py): simulations, labels, nested CV,
     bootstrap, theory comparison, and the figure baseline.png.
  5. Copy all outputs into outputs/<timestamp>/ and print the headline numbers.

Run it from the folder that holds innov_sim.c, sim.py, validate.py and run_slice.py.
"""
import importlib, json, os, shutil, subprocess, sys, time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def check_requirements():
    step("1/5 Checking requirements")
    missing = []
    for pkg in ("numpy", "pandas", "matplotlib", "sklearn"):
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append("scikit-learn" if pkg == "sklearn" else pkg)
    if missing:
        sys.exit(f"Missing packages: {' '.join(missing)}\nInstall with: pip install {' '.join(missing)}")
    import sklearn
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) < (1, 6):
        sys.exit(f"scikit-learn {sklearn.__version__} found; 1.6 or newer is needed "
                 "(GroupKFold with shuffle). Upgrade with: pip install -U scikit-learn")
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        sys.exit("No C compiler found (gcc or clang). On macOS run: xcode-select --install")
    for f in ("innov_sim.c", "sim.py", "validate.py", "run_slice.py"):
        if not os.path.exists(f):
            sys.exit(f"Missing file: {f}. Run this script from the project folder.")
    print(f"Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, compiler {cc}")
    return cc


def compile_simulator(cc):
    step("2/5 Compiling the C simulator")
    if os.path.exists("libinnov.so"):
        os.remove("libinnov.so")          # always rebuild from source
    subprocess.check_call([cc, "-O3", "-shared", "-fPIC", "-o", "libinnov.so", "innov_sim.c", "-lm"])
    print("Built libinnov.so")


def run(script, log):
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            fh.write(line)
            if script == "validate.py":    # short output: show it live
                print(line, end="")
        proc.wait()
    if proc.returncode != 0:
        sys.exit(f"{script} failed (exit {proc.returncode}); see {log}")
    print(f"{script} finished in {time.time() - t0:.0f} s (log: {log})")


def main():
    start = time.time()
    cc = check_requirements()
    compile_simulator(cc)

    step("3/5 Validating against the authors' code")
    run("validate.py", "validate_output.txt")

    step("4/5 Running the 1-D slice baseline (about 1-2 minutes)")
    run("run_slice.py", "slice_output.txt")
    if not os.path.exists("baseline.png"):
        sys.exit("baseline.png was not produced; see slice_output.txt")

    step("5/5 Collecting outputs")
    out_dir = os.path.join("outputs", datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(out_dir)
    for f in ("baseline.png", "slice_results.json", "slice_runs.csv",
              "validate_output.txt", "slice_output.txt"):
        shutil.copy2(f, out_dir)
    print(f"Saved to {out_dir}/")

    r = json.load(open("slice_results.json"))
    lg, th = r["results"]["logistic"], r["results"]["theory_eq6"]
    d = r["ba_diff_logistic_minus_theory"]
    print("\nHeadline numbers (training points, out-of-fold; test set untouched):")
    print(f"  runs: {r['n_runs']} total, {r['train_runs']} train, {r['test_runs']} test")
    print(f"  CV choice: degree {int(r['final_choice']['poly__degree'])}, C = {r['final_choice']['lr__C']:.3g}")
    print(f"  logistic   balanced acc {lg['balanced_acc']:.3f} [{lg['ba_ci'][0]:.3f}, {lg['ba_ci'][1]:.3f}], "
          f"false safe {lg['false_safe']:.3f} [{lg['fs_ci'][0]:.3f}, {lg['fs_ci'][1]:.3f}]")
    print(f"  theory Eq6 balanced acc {th['balanced_acc']:.3f} [{th['ba_ci'][0]:.3f}, {th['ba_ci'][1]:.3f}], "
          f"false safe {th['false_safe']:.3f} [{th['fs_ci'][0]:.3f}, {th['fs_ci'][1]:.3f}]")
    print(f"  difference {d['est']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    print(f"  label changes if collapse threshold moves (of {r['n_runs']}): {r['label_sensitivity']}")
    print(f"\nFigure: {os.path.join(out_dir, 'baseline.png')}   Total time: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()

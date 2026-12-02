"""Reproduce every result of the paper.

Usage:
    python run_all.py --data data/arrhythmia.data            # full run (~2-3 h on CPU)
    python run_all.py --data data/arrhythmia.data --quick    # smoke test (~7 min)
    python run_all.py --analyze-only                         # tables + figures from results/
"""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "data", "arrhythmia.data"))
ap.add_argument("--out", default=os.path.join(HERE, "results"))
ap.add_argument("--quick", action="store_true", help="MCAR, 10%% only: checks the setup")
ap.add_argument("--analyze-only", action="store_true")
ap.add_argument("--mechanisms", nargs="+", default=["MCAR", "MAR", "MNAR"])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
results = os.path.join(a.out, "results_merged.csv")

if not a.analyze_only:
    import warnings; warnings.filterwarnings("ignore")
    from data import load_clean_data
    from imputers import METHODS, METHOD_CATEGORY
    import pipeline, explain
    X, y, feats, const, high_na = load_clean_data(a.data)
    print("matrix", X.shape, "(expected (452, 261)) | prevalence", round(y.mean(), 3), "(expected 0.458)")
    if a.quick:
        results = os.path.join(a.out, "quick_test.csv")
        pipeline.run(X, y, METHODS, METHOD_CATEGORY, results, mechanisms=["MCAR"], rates=[0.1])
        print("quick test finished:", results); sys.exit(0)
    pipeline.run(X, y, METHODS, METHOD_CATEGORY, results, mechanisms=a.mechanisms)
    explain.run(X, y, feats, os.path.join(HERE, "figures"))

import analyze
analyze.run(results, os.path.join(a.out, "stats"))
subprocess.run([sys.executable, os.path.join(HERE, "src", "make_figures.py"), results,
                os.path.join(HERE, "figures")], check=True)

# pipeline/detect_nested.py
#
# PURPOSE:
#   NESTED geographical cross-validation for the two places where a decision
#   threshold is chosen (yes/no calibration and conformal-style triage).
#
#   The earlier version chose the threshold for test fold f from the
#   out-of-fold predictions of the OTHER folds. Those predictions came from
#   models that had been trained on data including fold f, so fold f
#   influenced its own threshold indirectly.
#
#   Here, for every outer test fold f:
#     - the outer model is trained on the other folds (as before) and scores fold f;
#     - an INNER grouped 4-fold CV runs over the remaining regions only, and its
#       out-of-fold scores (from models that never saw fold f) are used to choose
#       the threshold / conformal quantile;
#     - that threshold is applied to the outer model's scores on fold f.
#   Fold f is never used to train, calibrate or select anything it is scored with.
#
# OUTPUT: outputs/exp_cache/nested{EXTRA_TAG}_<draw>_f<fold>.npz (one per draw and fold)
#         Analysed by analyze_nested.py
#
# USAGE:  python -m pipeline.detect_nested --extra-tag _fabdem [--budget 150]
#         exit code 3 = not finished, run again (finished units are memoised)

import argparse
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

import pipeline.detect_dem as D

N_INNER = 4
METHODS = list(D.NAMES)


def fit_score(r, m, tr, te, seed):
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                random_state=seed, n_jobs=-1).fit(r["feats"][m][tr], r["y"][tr])
    s = rf.predict_proba(r["feats"][m][te])[:, 1]
    ref_idx = np.where(np.isin(r["ref_tile"], list(set(r["tile"][te]))))[0]
    rs = rf.predict_proba(r["ref"][m][ref_idx])[:, 1] if len(ref_idx) else np.array([])
    nz = np.full(len(te), np.nan)
    for j, i in enumerate(te):
        pool = rs[r["ref_tile"][ref_idx] == r["tile"][i]]
        if len(pool) >= 5:
            nz[j] = (s[j] - pool.mean()) / (pool.std() + 1e-6)
    return s, nz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-tag", default="_fabdem")
    ap.add_argument("--budget", type=float, default=150)
    args = ap.parse_args()
    D.EXTRA_TAG = args.extra_tag
    os.makedirs("outputs/exp_cache", exist_ok=True)
    t0 = time.time()
    unfinished = False
    for name, path in [(n, p) for n, p in D.RUNS if os.path.exists(p)]:
        draw = name.split()[1]
        todo = [f for f in range(D.N_FOLDS)
                if not os.path.exists(f"outputs/exp_cache/nested{args.extra_tag}_{draw}_f{f}.npz")]
        if not todo:
            continue
        if time.time() - t0 > args.budget:
            unfinished = True
            break
        r = D.load_run(path)
        y, grp = r["y"], r["grp"]
        folds = list(GroupKFold(n_splits=D.N_FOLDS).split(r["feats"]["rf_1date"], y, grp))
        for f in todo:
            if time.time() - t0 > args.budget:
                unfinished = True
                break
            tr, te = folds[f]
            out = dict(tr=tr, te=te)
            inner = list(GroupKFold(n_splits=N_INNER).split(tr, y[tr], grp[tr]))
            for m in METHODS:
                s, nz = fit_score(r, m, tr, te, f)            # outer model, identical to the earlier run
                in_s, in_nz = np.zeros(len(tr)), np.full(len(tr), np.nan)
                for k, (itr, ite) in enumerate(inner):
                    a, b = fit_score(r, m, tr[itr], tr[ite], 100 + 10 * f + k)
                    in_s[ite], in_nz[ite] = a, b
                out.update({f"{m}_te": s, f"{m}_te_norm": nz, f"{m}_in": in_s, f"{m}_in_norm": in_nz})
            np.savez(f"outputs/exp_cache/nested{args.extra_tag}_{draw}_f{f}.npz", **out)
            print(f"draw {draw} fold {f} done ({time.time() - t0:.0f}s)", flush=True)
    sys.exit(3 if unfinished else 0)


if __name__ == "__main__":
    main()

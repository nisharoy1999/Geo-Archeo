# pipeline/region_sensitivity.py
#
# PURPOSE:
#   Sensitivity of the MAIN detection task (within-site AUC, 196 sites, five
#   background draws) to the geographical hold-out distance. The paper's regions
#   use single linkage at 300 km; here the same samples, backgrounds and models
#   are re-run with regions built at other distances. Folds are GroupKFold(5) on
#   the regions. Methods: random forest 1 date, elevation only, random forest 1 date
#   + elevation (bare-earth FABDEM). Thresholds that give fewer than 5 regions are skipped.
#
# OUTPUT: outputs/exp_cache/regsens_<km>_<draw>.npz, then analyze with --report
# USAGE:  python -m pipeline.region_sensitivity --km 50,100,150,200,300,400,500 [--budget 140]
#         python -m pipeline.region_sensitivity --km ... --report
#         exit code 3 = not finished, run again

import argparse, ast, math, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
import pipeline.detect_dem as D

METHODS = ["rf_1date", "dem_only", "rf_1date_dem"]


def site_coords():
    # pipeline/evaluate.py imports torch; lift only the coordinate loader
    import json
    from pathlib import Path
    src = open("pipeline/evaluate.py").read(); tree = ast.parse(src)
    ns = {"math": math, "np": np, "json": json, "Path": Path, "cfg": D.cfg}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "load_site_coords":
            exec(compile(ast.Module([node], []), "evaluate.py", "exec"), ns)
            return ns["load_site_coords"]()
    raise SystemExit("load_site_coords not found")


def groups_at(ids, coords, km):
    n = len(ids); p = list(range(n))
    def f(i):
        while p[i] != i:
            p[i] = p[p[i]]; i = p[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            (a, b), (e, g) = coords[ids[i]], coords[ids[j]]
            if math.hypot(abs(a - e) * 111.32 * math.cos(math.radians((b + g) / 2)), abs(b - g) * 110.57) < km:
                p[f(i)] = f(j)
    return np.array([f(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--km", default="50,100,150,200,300,400,500")
    ap.add_argument("--extra-tag", default="_fabdem")
    ap.add_argument("--budget", type=float, default=140)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(); D.EXTRA_TAG = a.extra_tag
    kms = [int(k) for k in a.km.split(",")]
    runs = [(n.split()[1], p) for n, p in D.RUNS if os.path.exists(p)]
    z0 = np.load(runs[0][1]); ids = list(z0["ids"]); coords = site_coords()
    G = {km: groups_at(ids, coords, km) for km in kms}
    ok = [km for km in kms if len(np.unique(G[km])) >= 5]
    if a.report:
        return report(ok, G, runs, a.extra_tag)
    t0 = time.time(); unfinished = False
    for km in ok:
        for d, path in runs:
            out = f"outputs/exp_cache/regsens{a.extra_tag}_{km}_{d}.npz"
            if os.path.exists(out): continue
            if time.time() - t0 > a.budget: unfinished = True; break
            r = D.load_run(path); y = r["y"]; grp = G[km][r["site"]]
            folds = list(GroupKFold(n_splits=5).split(r["feats"]["rf_1date"], y, grp))
            res = {}
            for m in METHODS:
                s = np.zeros(len(y))
                for f, (tr, te) in enumerate(folds):
                    s[te] = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                                   random_state=f, n_jobs=-1).fit(r["feats"][m][tr], y[tr]).predict_proba(r["feats"][m][te])[:, 1]
                ws = D.within_site(s, y, r["site"])
                res[m] = np.array([ws[i] for i in range(len(ids))])
            np.savez(out, **res); print(f"{km} km draw {d} done ({time.time()-t0:.0f}s)", flush=True)
        if unfinished: break
    sys.exit(3 if unfinished else 0)


def report(ok, G, runs, tag):
    rng = np.random.default_rng(0)
    print(f"{'km':>5}{'regions':>9}{'largest':>9}{'RF 1 date':>20}{'Elev only':>20}{'1 date + elev':>20}{'elev gain (site CI | region CI)':>42}")
    rows = []
    for km in ok:
        fs = [f"outputs/exp_cache/regsens{tag}_{km}_{d}.npz" for d, _ in runs]
        if not all(os.path.exists(f) for f in fs): print(km, "incomplete"); continue
        U = [np.load(f) for f in fs]
        P = {m: np.mean([u[m] for u in U], 0) for m in METHODS}
        g = G[km]; reg = np.unique(g); n = len(g)
        bs = [rng.choice(n, n, replace=True) for _ in range(3000)]
        def ci(v): return np.percentile([v[i].mean() for i in bs], [2.5, 97.5])
        diff = P["rf_1date_dem"] - P["rf_1date"]
        rb = []
        for _ in range(3000):
            rr = rng.choice(reg, len(reg), replace=True)
            idx = np.concatenate([np.where(g == x)[0] for x in rr]); rb.append(diff[idx].mean())
        cells = []
        for m in METHODS:
            lo, hi = ci(P[m]); cells.append(f"{P[m].mean():.3f} [{lo:.2f}-{hi:.2f}]")
        dl, dh = ci(diff); rl, rh = np.percentile(rb, [2.5, 97.5])
        sizes = np.bincount(np.unique(g, return_inverse=True)[1])
        print(f"{km:>5}{len(reg):>9}{sizes.max():>9}{cells[0]:>20}{cells[1]:>20}{cells[2]:>20}   {diff.mean():+.3f} [{dl:+.3f},{dh:+.3f}] | [{rl:+.3f},{rh:+.3f}]")
        rows.append((km, len(reg), sizes.max(), *[P[m].mean() for m in METHODS], diff.mean(), dl, dh, rl, rh))
    import csv
    with open(f"outputs/region_sensitivity{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["km", "regions", "largest", "rf_1date", "dem_only", "rf_1date_dem", "gain", "gain_lo_site", "gain_hi_site", "gain_lo_region", "gain_hi_region"]); w.writerows(rows)


if __name__ == "__main__":
    main()

# eval_hard_negatives.py
#
# PURPOSE:
#   Can the models tell archaeological sites from natural mound-like terrain?
#   Uses the hard negatives from build_hard_negatives.py:
#     matched   - natural relief whose mound-scale relief matches the site's
#     prominent - the most prominent natural relief in the image (higher than the sites)
#   Two regimes, same 196 sites, five background draws and 300 km region folds as the paper:
#     A. main models (trained on sites vs ordinary same-image backgrounds), then each
#        held-out site is compared with its own hard negatives;
#     B. hard-negative training: the training folds also contain the hard negatives of
#        their own sites (label 0); held-out sites are compared with their hard negatives.
#   Hard negatives of a test region are never used in training.
#
# USAGE: python eval_hard_negatives.py [--budget 150]   (exit 3 = run again)
#        python eval_hard_negatives.py --report
import argparse, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
import pipeline.detect_dem as D

METHODS = ["rf_1date", "rf_4season", "dem_only", "rf_1date_dem"]
SETS = ["matched", "prominent"]


def hn_feats(H):
    f = {"rf_1date": H["rf1"], "rf_4season": H["rf4"], "dem_only": H["dem"]}
    f["rf_1date_dem"] = np.hstack([H["rf1"], H["dem"]])
    return {k: D.clean(v.astype(np.float64)) for k, v in f.items()}


def pair_auc(p, negs):
    return float(np.mean([(p > n) + 0.5 * (p == n) for n in negs])) if len(negs) else np.nan


def fit(X, y, seed):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                  random_state=seed, n_jobs=-1).fit(X, y)


def run_draw(r, HN):
    y, site, grp = r["y"], r["site"], r["grp"]; nS = len(r["ids"]); pos = {r["ids"][k]: k for k in range(nS)}
    srow = {int(site[i]): i for i in np.where(y == 1)[0]}
    folds = list(GroupKFold(n_splits=5).split(r["feats"]["rf_1date"], y, grp))
    out = {}
    hsite = {s: np.array([pos[str(v)] for v in HN[s]["site_id"]]) for s in SETS}
    hf = {s: hn_feats(HN[s]) for s in SETS}
    for m in METHODS:
        A_site = np.full(nS, np.nan); A_bg = {}
        A_neg = {s: np.full(len(hsite[s]), np.nan) for s in SETS}
        B_site = {s: np.full(nS, np.nan) for s in SETS}; B_neg = {s: np.full(len(hsite[s]), np.nan) for s in SETS}
        B_bg = {s: np.full(len(y), np.nan) for s in SETS}
        A_all = np.full(len(y), np.nan)
        for f, (tr, te) in enumerate(folds):
            te_sites = np.unique(site[te]); tr_sites = np.unique(site[tr])
            mdl = fit(r["feats"][m][tr], y[tr], f)
            A_all[te] = mdl.predict_proba(r["feats"][m][te])[:, 1]
            for s in SETS:
                q = np.isin(hsite[s], te_sites)
                if q.any(): A_neg[s][q] = mdl.predict_proba(hf[s][m][q])[:, 1]
                qt = np.isin(hsite[s], tr_sites)
                X = np.vstack([r["feats"][m][tr], hf[s][m][qt]]); yy = np.r_[y[tr], np.zeros(qt.sum())]
                mb = fit(X, yy, f)
                B_bg[s][te] = mb.predict_proba(r["feats"][m][te])[:, 1]
                if q.any(): B_neg[s][q] = mb.predict_proba(hf[s][m][q])[:, 1]
        # per-site AUCs
        std = D.within_site(A_all, y, site)
        res = {"std": np.array([std[k] for k in range(nS)])}
        for s in SETS:
            res[f"A_{s}"] = np.array([pair_auc(A_all[srow[k]], A_neg[s][hsite[s] == k]) for k in range(nS)])
            res[f"B_{s}"] = np.array([pair_auc(B_bg[s][srow[k]], B_neg[s][hsite[s] == k]) for k in range(nS)])
            sb = D.within_site(B_bg[s], y, site); res[f"Bstd_{s}"] = np.array([sb[k] for k in range(nS)])
            res[f"Aneg_{s}"] = A_neg[s]; res[f"Bneg_{s}"] = B_neg[s]
        res["Asite"] = np.array([A_all[srow[k]] for k in range(nS)])
        for s in SETS: res[f"Bsite_{s}"] = np.array([B_bg[s][srow[k]] for k in range(nS)])
        for k, v in res.items(): out[f"{m}__{k}"] = v
    out["grp_site"] = np.array([grp[srow[k]] for k in range(nS)]); out["ids"] = np.array(r["ids"])
    return out


def category(H):
    nd, br, sl = H["ndvi"], H["bright"], H["dem"][:, 8]
    return np.where(nd >= 0.25, "vegetated", np.where(sl >= 0.10, "rocky", np.where(br >= 0.25, "bright_smooth", "other")))


def report():
    D.EXTRA_TAG = "_fabdem"
    runs = [(n.split()[1], p) for n, p in D.RUNS if os.path.exists(p)]
    U = [np.load(f"outputs/exp_cache/hneval_{d}.npz") for d, _ in runs]
    HN = {s: np.load(f"data/hard_negatives_{s}_fabdem.npz") for s in SETS}
    ids = list(U[0]["ids"]); g = U[0]["grp_site"]; n = len(ids)
    types = D.site_types(); tarr = np.array([types.get(i, "?") for i in ids])
    rng = np.random.default_rng(0); B = 3000
    bs = [rng.choice(n, n, replace=True) for _ in range(B)]; reg = np.unique(g)
    rb = [np.concatenate([np.where(g == x)[0] for x in rng.choice(reg, len(reg), replace=True)]) for _ in range(B)]
    def get(m, k): return np.nanmean([u[f"{m}__{k}"] for u in U], 0)
    def ci(v, idx): return np.percentile([np.nanmean(v[i]) for i in idx], [2.5, 97.5])
    rows = []
    print(f"{'Method':<24}{'ordinary bg':>22}{'matched natural':>22}{'prominent natural':>22}{'matched, HN-trained':>22}{'ordinary, HN-trained':>22}")
    for m in METHODS:
        cells = []
        for k in ["std", "A_matched", "A_prominent", "B_matched", "Bstd_matched"]:
            v = get(m, k); lo, hi = ci(v, rb); cells.append(f"{np.nanmean(v):.3f} [{lo:.2f}-{hi:.2f}]")
            rows.append(dict(method=m, kind=k, value=round(float(np.nanmean(v)), 4), lo_region=round(lo, 4), hi_region=round(hi, 4),
                             settlement=round(float(np.nanmean(v[tarr == "ancient_settlement"])), 4), burial=round(float(np.nanmean(v[tarr == "burial_mound"])), 4)))
        print(f"{m:<24}" + "".join(f"{c:>22}" for c in cells))
    print("\n(intervals: whole regions resampled)")
    print("\nBy site type (settlement / burial mound):")
    for m in METHODS:
        print(f"  {m:<22}" + "  ".join(f"{k}: {np.nanmean(get(m,k)[tarr=='ancient_settlement']):.3f}/{np.nanmean(get(m,k)[tarr=='burial_mound']):.3f}" for k in ["std", "A_matched", "A_prominent", "B_matched"]))
    print("\nPaired differences on MATCHED natural relief (region interval):")
    for a_, b_ in [("rf_1date_dem", "dem_only"), ("rf_1date_dem", "rf_1date"), ("rf_1date", "dem_only")]:
        v = get(a_, "A_matched") - get(b_, "A_matched"); lo, hi = ci(v, rb); print(f"  {a_} - {b_}: {np.nanmean(v):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for m in METHODS:
        v = get(m, "A_matched") - 0.5; lo, hi = ci(v, rb); print(f"  {m} vs chance: {np.nanmean(v)+0.5:.3f}, region interval of difference [{lo:+.3f}, {hi:+.3f}]")
    print("\nBy hard-negative type (main models, regime A): share of (site, negative) pairs ranked correctly")
    for s in SETS:
        cat = category(HN[s]); hs = np.array([ids.index(str(v)) for v in HN[s]["site_id"]])
        print(f"  {s}: " + ", ".join(f"{c} n={int((cat==c).sum())}" for c in ["bright_smooth", "rocky", "vegetated", "other"]))
        for m in METHODS:
            sc = np.mean([u[f"{m}__Asite"] for u in U], 0); ng = np.mean([u[f"{m}__Aneg_{s}"] for u in U], 0)
            out = []
            for c in ["bright_smooth", "rocky", "vegetated", "other"]:
                q = cat == c; p = sc[hs[q]]; nn = ng[q]
                out.append(f"{c} {np.mean((p > nn) + 0.5 * (p == nn)):.3f}")
                rows.append(dict(method=m, kind=f"type_{s}_{c}", value=round(float(np.mean((p > nn) + 0.5 * (p == nn))), 4)))
            print(f"    {m:<20}" + "  ".join(out))
    import csv
    with open("outputs/hard_negatives_results.csv", "w", newline="") as fh:
        keys = sorted({k for r_ in rows for k in r_}, key=lambda k: ["method", "kind", "value"].index(k) if k in ["method", "kind", "value"] else 9)
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=150); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report: return report()
    D.EXTRA_TAG = "_fabdem"; t0 = time.time()
    HN = {s: np.load(f"data/hard_negatives_{s}_fabdem.npz") for s in SETS}
    for name, path in [(n, p) for n, p in D.RUNS if os.path.exists(p)]:
        d = name.split()[1]; out = f"outputs/exp_cache/hneval_{d}.npz"
        if os.path.exists(out): continue
        if time.time() - t0 > a.budget: sys.exit(3)
        r = D.load_run(path)
        np.savez(out, **run_draw(r, HN)); print(f"draw {d} done ({time.time()-t0:.0f}s)", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()

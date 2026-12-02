# analyze_nested.py -- turns the nested-CV cache (pipeline/detect_nested.py) into
# Table 7 (yes/no balanced accuracy) and Table 8 (triage), old vs nested, per method.
# USAGE: python analyze_nested.py --extra-tag _fabdem
import argparse, glob, math, os
import numpy as np
import pipeline.detect_dem as D

ALPHAS = [0.05, 0.1, 0.2, 0.3]
GRID = np.linspace(0.02, 0.5, 25)

def conf(s, a):
    s = np.sort(s); k = math.floor(a * (len(s) + 1))
    return -np.inf if k < 1 else s[k - 1]

def wavg(l):
    return sum(n * a for n, a in l) / sum(n for n, _ in l)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--extra-tag", default="_fabdem")
    tag = ap.parse_args().extra_tag
    D.EXTRA_TAG = tag
    res = {m: dict(a05=[], old_raw=[], new_raw=[], old_norm=[], new_norm=[]) for m in D.NAMES}
    tri = {m: {a: dict(old=[], new=[]) for a in ALPHAS} for m in D.NAMES}
    curve = {m: dict(old=np.zeros((len(GRID), 2)), new=np.zeros((len(GRID), 2))) for m in D.NAMES}
    draws = [n.split()[1] for n, p in D.RUNS if os.path.exists(p)]
    done = 0
    for name, path in [(n, p) for n, p in D.RUNS if os.path.exists(p)]:
        d = name.split()[1]
        fs = [f"outputs/exp_cache/nested{tag}_{d}_f{f}.npz" for f in range(D.N_FOLDS)]
        if not all(os.path.exists(f) for f in fs):
            continue
        done += 1
        z = np.load(path); y = z["y"]
        U = [np.load(f) for f in fs]
        n = len(y)
        for m in D.NAMES:
            raw = np.zeros(n); norm = np.full(n, np.nan); fold_of = np.zeros(n, int)
            for f, u in enumerate(U):
                raw[u["te"]] = u[f"{m}_te"]; norm[u["te"]] = u[f"{m}_te_norm"]; fold_of[u["te"]] = f
            res[m]["a05"].append(D.balanced_acc(raw, y, 0.5))
            ro, rn, no, nn = [], [], [], []
            for f, u in enumerate(U):
                te, tr = u["te"], u["tr"]
                ot = fold_of != f
                # OLD: other folds' outer out-of-fold scores
                to = D.best_threshold(raw[ot], y[ot]); tn = D.best_threshold(u[f"{m}_in"], y[tr])
                ro.append((len(te), D.balanced_acc(raw[te], y[te], to)))
                rn.append((len(te), D.balanced_acc(raw[te], y[te], tn)))
                ok_o = ot & np.isfinite(norm); ok_t = np.isfinite(u[f"{m}_in_norm"]); tef = np.isfinite(norm[te])
                if tef.sum() and ok_o.sum() and ok_t.sum():
                    no.append((tef.sum(), D.balanced_acc(norm[te][tef], y[te][tef], D.best_threshold(norm[ok_o], y[ok_o]))))
                    nn.append((tef.sum(), D.balanced_acc(norm[te][tef], y[te][tef], D.best_threshold(u[f"{m}_in_norm"][ok_t], y[tr][ok_t]))))
            res[m]["old_raw"].append(wavg(ro)); res[m]["new_raw"].append(wavg(rn))
            res[m]["old_norm"].append(wavg(no)); res[m]["new_norm"].append(wavg(nn))
            for a, is_t in [(x, True) for x in ALPHAS] + [(g, False) for g in GRID]:
                ko = np.zeros(n, bool); kn = np.zeros(n, bool)
                for f, u in enumerate(U):
                    te, tr = u["te"], u["tr"]; ot = (fold_of != f) & (y == 1)
                    ko[te] = raw[te] >= conf(raw[ot], a)
                    kn[te] = raw[te] >= conf(u[f"{m}_in"][y[tr] == 1], a)
                if is_t:
                    tri[m][a]["old"].append((ko[y == 1].mean(), 1 - ko[y == 0].mean()))
                    tri[m][a]["new"].append((kn[y == 1].mean(), 1 - kn[y == 0].mean()))
                else:
                    i = int(np.argmin(abs(GRID - a)))
                    curve[m]["old"][i] += (ko[y == 1].mean(), 1 - ko[y == 0].mean())
                    curve[m]["new"][i] += (kn[y == 1].mean(), 1 - kn[y == 0].mean())
    print(f"draws complete: {done}")
    if not done: return
    print("\nYES/NO balanced accuracy (mean over draws)   thr0.5 | old raw -> nested raw | old norm -> nested norm")
    for m in D.NAMES:
        r = {k: np.mean(v) for k, v in res[m].items()}
        print(f"  {D.NAMES[m]:<38}{r['a05']:.3f} | {r['old_raw']:.3f} -> {r['new_raw']:.3f} | {r['old_norm']:.3f} -> {r['new_norm']:.3f}")
    print("\nTRIAGE (mean over draws): target | sites retained, background deprioritized  old -> nested")
    for m in D.NAMES:
        for a in ALPHAS:
            o = np.mean(tri[m][a]["old"], 0); nw = np.mean(tri[m][a]["new"], 0)
            rng = (min(v[1] for v in tri[m][a]["new"]), max(v[1] for v in tri[m][a]["new"]))
            print(f"  {D.NAMES[m]:<38}{1-a:>5.0%} | {o[0]:.3f}, {o[1]:.3f} -> {nw[0]:.3f}, {nw[1]:.3f}  (nested depri range {rng[0]:.3f}-{rng[1]:.3f})")
    import csv
    with open(f"outputs/nested_results{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "kind", "target", "old_a", "old_b", "nested_a", "nested_b"])
        for m in D.NAMES:
            r = {k: np.mean(v) for k, v in res[m].items()}
            w.writerow([m, "yesno_raw", "", r["old_raw"], "", r["new_raw"], ""]); w.writerow([m, "yesno_norm", "", r["old_norm"], "", r["new_norm"], ""])
            for a in ALPHAS:
                o = np.mean(tri[m][a]["old"], 0); nw = np.mean(tri[m][a]["new"], 0)
                w.writerow([m, "triage", 1 - a, o[0], o[1], nw[0], nw[1]])
            for i, a in enumerate(GRID):
                w.writerow([m, "curve", round(1 - a, 3), *(curve[m]["old"][i] / done), *(curve[m]["new"][i] / done)])

if __name__ == "__main__":
    main()

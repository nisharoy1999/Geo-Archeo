# build_hard_negatives.py
#
# PURPOSE:
#   Challenging negative samples for the question "does the model detect
#   archaeological mounds, or just raised ground?". For every site, find natural
#   mound-like relief in the SAME image that is not a recorded heritage place:
#     1. scan the image's bare-earth elevation (FABDEM, 10 m grid) for local maxima
#        of the 80 m centre-above-ring height (the feature that carries most of the
#        elevation signal, Table 10);
#     2. drop any maximum within MIN_KM of ANY recorded EAMENA place we retrieved
#        (248 places, all types), and any window not clean in all four seasons;
#     3. for each site, keep the K maxima whose mound-scale relief (centre and peak
#        height at 80 m and 160 m) is closest to the site's own.
#   The result is relief-matched hard negatives: hills, dunes, rock outcrops and other
#   raised ground with the same mound-scale relief as the site, but no recorded site.
#   Their type is assigned later (analysis) by a simple, stated rule; it is not verified.
#
# OUTPUT: data/hard_negatives_fabdem.npz (features, descriptors, thumbnails)
# USAGE:  python build_hard_negatives.py [--k 3] [--budget 150]   (exit 3 = run again)
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy.ndimage import uniform_filter, maximum_filter
from pipeline.features import dem_features, season_features, standardize
from utils.config import load_config

cfg = load_config()
RAW = Path(cfg['paths']['raw_data'])
SEASON_DIRS = [RAW, Path("data/raw_seasons/q2"), Path("data/raw_seasons/q3"), Path("data/raw_seasons/q4")]
DEM_DIR = Path("data/raw_fabdem")
SIZE = cfg['image']['size']; HALF = SIZE // 2
MIN_KM = 2.5; MAX_EMPTY = 0.05; TOPN = 1500
CACHE = Path("outputs/exp_cache"); CACHE.mkdir(parents=True, exist_ok=True)
_open = {}
JIT = True; JR = np.random.default_rng(7)   # shift each negative up to 10 px (~140 m) off its peak


def ds(p):
    if p not in _open:
        _open[p] = rasterio.open(p)
    return _open[p]


def read_all_seasons(tile, x, y, crs):
    frames = []
    for d in SEASON_DIRS:
        p = d / tile
        if not p.exists():
            return None
        src = ds(p); px, py = x, y
        if src.crs != crs:
            xs, ys = warp_transform(crs, src.crs, [x], [y]); px, py = xs[0], ys[0]
        r, c = src.index(px, py)
        if r - HALF < 0 or c - HALF < 0 or r + HALF > src.height or c + HALF > src.width:
            return None
        img = src.read(window=Window(c - HALF, r - HALF, SIZE, SIZE)).astype(np.float32)
        if img.shape != (len(cfg['image']['s2_bands']), SIZE, SIZE) or np.mean(~np.isfinite(img) | (img == 0)) > MAX_EMPTY:
            return None
        frames.append(np.clip(np.nan_to_num(img), 0, 32767).astype(np.int16))
    return np.stack(frames, axis=1)


def records():
    pts = {}
    for f in ("data/labels/eamena_sites_keyword_labels.geojson", cfg['paths']['eamena_geojson']):
        for ft in json.load(open(f))["features"]:
            lon, lat = ft["geometry"]["coordinates"][:2]
            pts[ft["properties"].get("site_id", ft["properties"].get("resource_id"))] = (lon, lat)
    return list(pts.values())


SIG = [0, 1, 2, 3, 8, 11]   # centre/peak height at 80 and 160 m, centre slope, centre roughness


def thumb(img):
    rgb = img[[2, 1, 0], 0].astype(np.float32)          # Jan-Feb, R G B
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    t = np.clip((rgb - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return t[:, ::2, ::2].transpose(1, 2, 0)            # 112 x 112 x 3


def descriptors(img):
    x = img[:, :, HALF - 16:HALF + 16, HALF - 16:HALF + 16].astype(np.float32) / 10000.0   # bands, seasons
    b, g, r, n = x[0], x[1], x[2], x[3]
    ndvi = ((n - r) / (n + r + 1e-6)).mean(axis=(1, 2))     # per season
    return float(ndvi.max()), float((b[0] + g[0] + r[0]).mean() / 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--budget", type=float, default=150)
    a = ap.parse_args(); t0 = time.time()
    e = np.load("data/season_patches_extra_fabdem.npz")
    y, site, ids, tiles, cx, cy = e["y"], e["site"], list(e["ids"]), e["tile"], e["cx"], e["cy"]
    dem_win = e["dem"].astype(np.float32)
    srow = np.where(y == 1)[0]                                   # one row per site
    sig_site = np.stack([dem_features(dem_win[i]) for i in srow])
    scale = np.nanmedian(np.abs(sig_site[:, SIG] - np.nanmedian(sig_site[:, SIG], 0)), 0) + 1e-3
    recs = records()
    by_tile = {}
    for j, i in enumerate(srow):
        by_tile.setdefault(str(tiles[i]), []).append(j)
    done_all = True
    for tile, js in sorted(by_tile.items()):
        out = CACHE / f"hnj_{tile}.npz"
        if out.exists():
            continue
        if time.time() - t0 > a.budget:
            done_all = False; break
        dp = DEM_DIR / tile
        res = dict(site_id=[], cx=[], cy=[], rf1=[], rf4=[], dem=[], ndvi=[], bright=[], dist=[], thumb=[])
        if dp.exists():
            src = ds(dp); d = src.read(1).astype(np.float32)
            if src.nodata is not None:
                d[d == src.nodata] = np.nan
            bad = ~np.isfinite(d); d0 = np.where(bad, np.nanmedian(d), d)
            inn = uniform_filter(d0, 8); out24 = uniform_filter(d0, 24)
            relief = inn - (out24 * 576 - inn * 64) / 512
            peak = (maximum_filter(relief, 31) == relief) & (relief > 0.0)
            peak[:HALF, :] = peak[-HALF:, :] = False; peak[:, :HALF] = peak[:, -HALF:] = False
            rr, cc = np.where(peak)
            order = np.random.default_rng(0).permutation(len(rr))[:TOPN * 2]; rr, cc = rr[order], cc[order]
            xs, ys = src.xy(rr, cc) if len(rr) else ([], [])
            xs, ys = np.array(xs), np.array(ys)
            lon = [p[0] for p in recs]; lat = [p[1] for p in recs]
            rx, ry = warp_transform("EPSG:4326", src.crs, lon, lat); rx, ry = np.array(rx), np.array(ry)
            near = np.zeros(len(xs), bool)
            for qx, qy in zip(rx, ry):
                near |= np.hypot(xs - qx, ys - qy) < MIN_KM * 1000
            keep = np.where(~near)[0][:TOPN]
            cand = []
            for q in keep:
                r0, c0 = rr[q], cc[q]
                w = d[r0 - HALF:r0 + HALF, c0 - HALF:c0 + HALF]
                f = dem_features(w)
                if np.isfinite(f).all():
                    cand.append((xs[q], ys[q], f, r0, c0))
            used = set()
            for j in js:
                s = sig_site[j]
                if not np.isfinite(s[SIG]).all() or not cand:
                    continue
                dist = [float(np.abs((z[2][SIG] - s[SIG]) / scale).sum()) for z in cand]
                got = 0
                for q in np.argsort(dist):
                    if got == a.k: break
                    if q in used: continue
                    x, yy, f, r0, c0 = cand[q]
                    if JIT:
                        dr, dc = JR.integers(-10, 11, 2); r1, c1 = r0 + dr, c0 + dc
                        w = d[r1 - HALF:r1 + HALF, c1 - HALF:c1 + HALF]
                        if w.shape != (SIZE, SIZE): used.add(q); continue
                        f = dem_features(w); x, yy = src.xy(r1, c1)
                        if not np.isfinite(f).all(): used.add(q); continue
                    img = read_all_seasons(tile, x, yy, src.crs)
                    if img is None:
                        used.add(q); continue
                    used.add(q); got += 1
                    f1, f4 = season_features(standardize(img, cfg['image']['mean'], cfg['image']['std']))
                    nd, br = descriptors(img)
                    for k, v in [("site_id", ids[site[srow[j]]]), ("cx", x), ("cy", yy), ("rf1", f1), ("rf4", f4),
                                 ("dem", f), ("ndvi", nd), ("bright", br), ("dist", dist[q]), ("thumb", thumb(img))]:
                        res[k].append(v)
        np.savez(out, **{k: np.array(v) for k, v in res.items()})
        print(f"{tile}: {len(js)} sites, {len(res['site_id'])} hard negatives ({time.time()-t0:.0f}s)", flush=True)
    if not done_all:
        sys.exit(3)
    parts = [np.load(CACHE / f"hnj_{t}.npz") for t in sorted(by_tile)]
    parts = [p for p in parts if len(p["site_id"])]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    # site thumbnails + descriptors for comparison
    st, sd = [], []
    for j, i in enumerate(srow):
        img = read_all_seasons(str(tiles[i]), cx[i], cy[i], ds(RAW / str(tiles[i])).crs)
        st.append(thumb(img) if img is not None else np.zeros((112, 112, 3), np.uint8))
        sd.append(descriptors(img) if img is not None else (np.nan, np.nan))
    np.savez_compressed("data/hard_negatives_jitter_fabdem.npz", **merged, site_thumb=np.array(st),
                        site_ids=np.array([ids[site[i]] for i in srow]), site_ndvi=np.array([v[0] for v in sd]),
                        site_bright=np.array([v[1] for v in sd]), site_dem=sig_site)
    print(f"Saved data/hard_negatives_jitter_fabdem.npz: {len(merged['site_id'])} hard negatives for "
          f"{len(set(merged['site_id']))} sites")


if __name__ == "__main__":
    main()

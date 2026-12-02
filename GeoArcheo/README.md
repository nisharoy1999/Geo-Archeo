# ArcheoZS

Detecting archaeological sites from Sentinel-2 imagery and bare-earth elevation, tested the hard way: whole regions held out from training.

**Paper:** [`docs/ArcheoZS_Research_Paper.pdf`](docs/ArcheoZS_Research_Paper.pdf) — *Evaluating Geographic Generalization in Archaeological Site Detection: Foundation Models, Satellite Imagery and Bare-Earth Elevation* (Nisha Roy, draft).

## What this project found

196 recorded sites from the EAMENA database (100 settlements, 96 burial mounds) across 14 regions of the Middle East and North Africa, each compared with background patches from the same image. Whole regions at least 300 km apart are held out from training. Every main result is averaged over five background draws and compared with paired bootstrap tests, with a region-level bootstrap as a robustness check.

| Question | Result (within-site AUC; 0.50 = chance) |
|---|---|
| Colour of the ground alone | about 0.60 (random forest, 1 date); 0.63 with 4 seasons |
| Frozen or LoRA-tuned Prithvi-EO-2.0 foundation model | 0.58–0.62, no better than a random forest |
| Four seasons instead of one date | +0.03 to +0.04, a consistent trend that is statistically inconclusive under region-aware resampling |
| **Bare-earth elevation (FABDEM)** | **0.68 alone; 0.69 [0.65–0.73] with one date of imagery** |
| Against natural mound-like terrain from the same images (relief-matched, Table 13) | the elevation advantage disappears: 0.39–0.58 for elevation alone and 0.47–0.58 with one date of imagery (against 0.68–0.69 on ordinary ground); colour with four seasons keeps about 0.60. Elevation detects raised ground, not archaeology |
| Survey triage at 90% of sites kept | about 32% of sampled background patches deprioritized while retaining about 93% of known sites; 90% was targeted, thresholds chosen by nested geographical cross-validation (chance: 10%; sampled patches, not area-wide coverage) |

The same elevation model scores an overall AUC of 0.78 when regions are mixed between training and test, against 0.66 when regions are held out. Easy test setups overstate how well these methods generalise.

**Limits, stated plainly.** Backgrounds may contain unrecorded sites; one background design was used (3 patches per site, at least 2.5 km from recorded sites); the skip figure is for sampled patches, not whole areas; only 14 regions exist, so even region-level intervals are approximate; elevation may partly separate raised terrain from flat terrain rather than archaeology. See Section 7 of the paper.

## Repository layout

```
download_seasons.py        seasonal Sentinel-2 composites (Copernicus openEO)
download_dem.py            Copernicus GLO-30 elevation on each tile's 10 m grid
download_fabdem.py         FABDEM bare-earth elevation on the same grid
build_season_patches.py    sites + background patches + reference patches
pipeline/features.py       spectral, seasonal and elevation features
pipeline/detect_crossval.py   region-held-out evaluation, Prithvi (frozen / LoRA)
pipeline/detect_seasons.py    1-date vs 4-season, random forest vs Prithvi
pipeline/detect_dem.py        elevation experiments, yes/no calibration
combine_seeds.py           pool the five background draws, paired tests
cluster_boot.py            region-level and two-stage bootstrap
analyze_triage.py          conformal survey triage (non-nested, kept for comparison)
pipeline/detect_nested.py  nested geographical CV: thresholds chosen without the test region
pipeline/region_sensitivity.py  main detection re-run with regions built at 50-500 km (Appendix C)
build_hard_negatives.py    natural mound-like negatives matched to each site's relief (+ _jitter, _prominent variants)
eval_hard_negatives.py     sites vs natural relief: main models and hard-negative training (Table 13)
analyze_nested.py          nested yes/no accuracy and survey triage (the reported numbers)
docker/                    container recipes
docs/                      the paper
```

## Reproducing

```bash
pip install -r requirements.txt
# 1. imagery and elevation (needs a free Copernicus Data Space account)
python download_seasons.py && python download_dem.py && python download_fabdem.py
# 2. patches
python build_season_patches.py
# 3. experiments
python pipeline/detect_seasons.py
python pipeline/detect_dem.py --extra-tag _fabdem
python combine_seeds.py && python analyze_triage.py --pred outputs/detect_predictions_dem_fabdem.csv
python -m pipeline.detect_nested --extra-tag _fabdem   # nested thresholds; re-run until exit code 0
python -m pipeline.region_sensitivity --km 50,100,150,200,250,300,400,500   # re-run until exit code 0
python -m pipeline.region_sensitivity --km 50,100,150,200,250,300,400,500 --report
python analyze_nested.py --extra-tag _fabdem
```

A GPU is needed for the Prithvi runs (developed on an A10G); the random-forest experiments run on a CPU.

## Data and ethics

- **Site coordinates and the EAMENA records are not included, and will not be.** Precise locations of archaeological sites can help looters. You must obtain site records from EAMENA (https://eamena.org) under its terms and apply for any access you need.
- The code expects labels under `data/labels/` (not provided) and writes downloaded imagery to `data/` (git-ignored).
- Sentinel-2 and Copernicus GLO-30 are open data. FABDEM (Hawker et al. 2022) is licensed CC BY-NC-SA 4.0: research use only, with attribution.
- Prithvi-EO-2.0 is used through TerraTorch; check its model card for its licence.

## Follow-up experiments

Three analyses requested in review were run on the real data (196 sites, 14 regions, 300 km regions held out). Summary tables and run logs are in `results/follow_up/`; they hold only summary numbers, no site coordinates. They are written up in Section 5.8 of the paper.

| Analysis | Script | Main finding |
|---|---|---|
| Background design (5 km and 10 km buffers, terrain-matched backgrounds) | `pipeline/exp_backgrounds.py`, `run_background_builds.sh` | The elevation gain stays at +0.07 to +0.10 in every design; matching lowers the elevation-only AUC by 0.03 to 0.05. The 10 km condition covers only 74 sites. Three background draws. |
| Held-out importance, SHAP and ablations for elevation | `pipeline/exp_importance.py` | The 80 m window carries most of the signal; no single feature is essential; selecting top features inside each fold does not help. |
| Seasons, cloud/snow, site type, redundancy | `pipeline/exp_seasons.py` | Four seasons beat winter alone by +0.03 to +0.04, not significant after correction; the 16 sites with an obscured winter image show a larger gain, too few to confirm. |

The scripts save finished work in `outputs/exp_cache/` and accept `--budget SECONDS` (exit code 3 means "run again"). `bg_build_notorch.py` runs `build_season_patches.py` on a machine without PyTorch installed. See `README_experiments.md`.

## Licence

Code and paper: © 2026 Nisha Roy, all rights reserved; published for review and reproducibility only, not for reuse or modification (see `LICENSE`). Contributions and pull requests are not accepted. The data sources above keep their own licences.

## Citation

See `CITATION.cff`.

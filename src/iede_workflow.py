"""IEDE reproducible workflow aligned to the Chapter 1 text supplied in chat.

The module intentionally reads only the source-like prepared tables from the
provided data archive. It does not reuse precomputed legacy model outputs.
"""
from __future__ import annotations
import json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KernelDensity, NearestNeighbors
from sklearn.metrics import roc_auc_score, adjusted_rand_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from pyproj import Transformer

BIO = [f"bio_{i}" for i in range(1, 20)]
SPECIES_FILES = {
    "mekong_giant_catfish": "mekong_giant_catfish_presence_env.csv",
    "eastern_sarus_crane": "eastern_sarus_crane_presence_env.csv",
    "asian_elephant": "asian_elephant_presence_env.csv",
}
SPECIES_NAMES = {
    "mekong_giant_catfish": "Pangasianodon gigas",
    "eastern_sarus_crane": "Grus antigone sharpii",
    "asian_elephant": "Elephas maximus",
}
EXTENT = {"west": 97.0, "east": 110.0, "south": 8.0, "north": 23.5}
SEED = 42


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_tables(data_dir: str | Path) -> dict:
    p = Path(data_dir)
    bg = pd.read_csv(p / "background_env.csv")
    bg = bg.rename(columns={"lng": "lon"})
    season = pd.read_csv(p / "seasonal_ndvi_ndwi_merged.csv").rename(columns={"lng": "lon"})
    occ = {}
    for sp, fn in SPECIES_FILES.items():
        occ[sp] = pd.read_csv(p / fn)
    boundary = p / "boundaries" / "clv_provinces.gpkg"
    if not boundary.exists():
        raise FileNotFoundError(f"Missing required province boundary file: {boundary}")
    return {"background": bg, "seasonal": season, "occurrences": occ, "boundary": boundary}


def assign_background_countries(background: pd.DataFrame, boundary_path: str | Path) -> pd.DataFrame:
    import geopandas as gpd
    from shapely.geometry import Point
    bg = background.copy()
    if "lon" not in bg and "lng" in bg:
        bg = bg.rename(columns={"lng": "lon"})
    polys = gpd.read_file(boundary_path)
    if polys.crs is None:
        raise ValueError("Province GeoPackage has no CRS metadata")
    polys = polys.to_crs("EPSG:4326").dissolve(by="country_code").reset_index()[["country_code", "geometry"]]
    pts = gpd.GeoDataFrame(bg[["h3_cell", "lon", "lat"]].copy(),
                           geometry=gpd.points_from_xy(bg.lon, bg.lat), crs="EPSG:4326")
    joined = gpd.sjoin(pts, polys, how="left", predicate="within")
    joined = joined.drop_duplicates("h3_cell").set_index("h3_cell")
    bg = bg.set_index("h3_cell")
    bg["country_code"] = joined["country_code"].reindex(bg.index)
    bg = bg.reset_index()
    return bg


def in_operational_extent(df: pd.DataFrame, lon="lon", lat="lat") -> pd.Series:
    return (df[lon].between(EXTENT["west"], EXTENT["east"]) &
            df[lat].between(EXTENT["south"], EXTENT["north"]))


def audit_data(tables: dict, data_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    bg = tables["background"]
    seas = tables["seasonal"]
    occ = tables["occurrences"]
    rows = []
    extent_mask = in_operational_extent(bg)
    rows.append({"dataset": "background_env", "records": len(bg), "unique_h3": bg.h3_cell.nunique(),
                 "inside_operational_extent": int(extent_mask.sum()), "outside_extent": int((~extent_mask).sum()),
                 "missing_bio_values": int(bg[BIO].isna().sum().sum())})
    for sp, d in occ.items():
        m = in_operational_extent(d, lon="decimalLongitude", lat="decimalLatitude")
        u = pd.to_numeric(d.get("coordinateUncertaintyInMeters"), errors="coerce")
        rows.append({"dataset": sp, "records": len(d), "unique_h3": d.h3_cell.nunique(),
                     "inside_operational_extent": int(m.sum()), "outside_extent": int((~m).sum()),
                     "missing_bio_values": int(d[BIO].isna().sum().sum()),
                     "coordinate_uncertainty_missing": int(u.isna().sum()),
                     "coordinate_uncertainty_le_5km": int((u <= 5000).sum()),
                     "coordinate_uncertainty_5_50km": int(((u > 5000) & (u <= 50000)).sum()),
                     "coordinate_uncertainty_gt_50km": int((u > 50000).sum()),
                     "unique_h3_le_5km": int(d.loc[u <= 5000, "h3_cell"].nunique())})
    ndwi_cols = ["NDWI_t1", "NDWI_t2"]
    invalid_ndwi = (~seas[ndwi_cols].apply(lambda s: s.between(-1, 1))).any(axis=1)
    invalid_ndvi = (~seas[["NDVI_t1", "NDVI_t2"]].apply(lambda s: s.between(-1, 1))).any(axis=1)
    rows.append({"dataset": "seasonal_indices", "records": len(seas), "unique_h3": seas.h3_cell.nunique(),
                 "inside_operational_extent": int(in_operational_extent(seas).sum()),
                 "outside_extent": int((~in_operational_extent(seas)).sum()),
                 "invalid_ndwi_rows_outside_minus1_plus1": int(invalid_ndwi.sum()),
                 "invalid_ndvi_rows_outside_minus1_plus1": int(invalid_ndvi.sum())})
    audit = pd.DataFrame(rows)
    details = {
        "background_rows_original": int(len(bg)),
        "background_rows_extent": int(extent_mask.sum()),
        "seasonal_rows_original": int(len(seas)),
        "seasonal_rows_invalid_ndwi": int(invalid_ndwi.sum()),
        "seasonal_rows_invalid_ndvi": int(invalid_ndvi.sum()),
        "species_input_table_row_counts": {sp: int(len(d)) for sp, d in occ.items()},
        "species_input_table_unique_h3_counts": {sp: int(d.h3_cell.nunique()) for sp, d in occ.items()},
        "species_input_tables_are_raw_source_exports": False,
    }
    return audit, details


def prepare_analysis_tables(tables: dict) -> tuple[pd.DataFrame, dict]:
    bg = assign_background_countries(tables["background"], tables["boundary"])
    bg = bg.loc[in_operational_extent(bg) & bg.country_code.isin(["TH", "LA", "KH", "VN"])].copy()
    bg = bg.dropna(subset=BIO).drop_duplicates("h3_cell").reset_index(drop=True)
    occ_out = {}
    valid_background_cells = set(bg.h3_cell)
    for sp, raw in tables["occurrences"].items():
        d = raw.copy()
        d["lon"] = d["decimalLongitude"]
        d["lat"] = d["decimalLatitude"]
        # Use the same H3-centroid/GADM assignment for occurrences and background.
        # Preserve the GBIF-reported country separately for a mismatch audit.
        d["gbif_country_code"] = d.get("countryCode")
        h3_country = bg.set_index("h3_cell")["country_code"]
        d["country_code"] = d["h3_cell"].map(h3_country)
        d = d.loc[in_operational_extent(d) & d.country_code.isin(["TH", "LA", "KH", "VN"])].copy()
        d = d.loc[d.h3_cell.isin(valid_background_cells)].copy()
        d = d.dropna(subset=BIO + ["h3_cell", "lon", "lat"])
        d["coordinateUncertaintyInMeters"] = pd.to_numeric(d.get("coordinateUncertaintyInMeters"), errors="coerce")
        # One modelling record per H3 cell; preserve the raw-record count separately.
        agg = {c: "median" for c in BIO + ["lon", "lat", "coordinateUncertaintyInMeters"]}
        agg.update({"country_code": "first"})
        u = d.groupby("h3_cell", as_index=False).agg(agg)
        mismatch = (d["gbif_country_code"].astype("string") != d["country_code"].astype("string"))
        mismatch_counts = d.assign(_country_mismatch=mismatch).groupby("h3_cell")['_country_mismatch'].sum()
        u["gbif_country_mismatch_records"] = u["h3_cell"].map(mismatch_counts).fillna(0).astype(int)
        mixed = d.groupby("h3_cell")["country_code"].nunique()
        mixed_cells = set(mixed[mixed > 1].index)
        u.loc[u.h3_cell.isin(mixed_cells), "country_code"] = "BORDER_MIXED"
        u["species"] = sp
        u["raw_records_in_cell"] = d.groupby("h3_cell").size().reindex(u.h3_cell).to_numpy()
        occ_out[sp] = u
    return bg, occ_out


def make_record_density_weights(background_sample: pd.DataFrame, occurrence_tables: dict,
                                bandwidth_m: float = 25000.0) -> np.ndarray:
    """Exploratory inverse focal-record-density proxy; NOT an observation-effort estimate."""
    occ_parts = []
    for d in occurrence_tables.values():
        q = d.copy()
        if "lon" not in q and "decimalLongitude" in q:
            q["lon"] = q["decimalLongitude"]
        if "lat" not in q and "decimalLatitude" in q:
            q["lat"] = q["decimalLatitude"]
        occ_parts.append(q[["lon", "lat"]].dropna())
    all_occ = pd.concat(occ_parts, ignore_index=True)
    all_occ = all_occ.loc[in_operational_extent(all_occ)].dropna(subset=["lon", "lat"])
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    ox, oy = transformer.transform(all_occ.lon.to_numpy(), all_occ.lat.to_numpy())
    bx, by = transformer.transform(background_sample.lon.to_numpy(), background_sample.lat.to_numpy())
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth_m).fit(np.column_stack([ox, oy]))
    log_density = kde.score_samples(np.column_stack([bx, by]))
    log_w = -log_density
    # Winsorise on the log scale before exponentiating; this prevents numerical
    # collapse when a large part of the domain lies far from all focal records.
    lo, hi = np.quantile(log_w, [0.01, 0.99])
    log_w = np.clip(log_w, lo, hi)
    w = np.exp(np.clip(log_w - np.median(log_w), -2.5, 2.5))
    return w / np.mean(w)


def spatial_block_ids(df: pd.DataFrame, block_km: float = 50.0) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    x, y = transformer.transform(df.lon.to_numpy(), df.lat.to_numpy())
    ix = np.floor(np.asarray(x) / (block_km * 1000)).astype(int)
    iy = np.floor(np.asarray(y) / (block_km * 1000)).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(ix, iy)])


def continuous_boyce_index(presence_scores, background_scores, n_windows=101, width_fraction=0.1):
    p = np.asarray(presence_scores, float); b = np.asarray(background_scores, float)
    p = p[np.isfinite(p)]; b = b[np.isfinite(b)]
    if len(p) < 5 or len(b) < 100 or np.ptp(b) == 0:
        return np.nan
    lo = min(np.min(p), np.min(b)); hi = max(np.max(p), np.max(b)); span = hi - lo
    width = width_fraction * span
    if width <= 0: return np.nan
    starts = np.linspace(lo, hi - width, n_windows)
    mids, ratios = [], []
    for s in starts:
        e = s + width
        p_share = np.mean((p >= s) & (p <= e))
        b_share = np.mean((b >= s) & (b <= e))
        if b_share > 0:
            mids.append(s + width / 2)
            ratios.append(p_share / b_share)
    if len(ratios) < 3 or len(np.unique(ratios)) < 2: return np.nan
    return float(spearmanr(mids, ratios).statistic)


def make_maxent_model(seed=SEED):
    import elapid
    return elapid.MaxentModel(
        feature_types=["linear", "quadratic", "hinge"],
        transform="cloglog", clamp=True, beta_multiplier=1.5,
        use_sklearn=True, random_state=int(seed),
    )


def fit_spatial_cv(species_df: pd.DataFrame, background: pd.DataFrame, variant="standard",
                   block_km=50.0, n_splits=5, seed=SEED, record_weights=None,
                   max_permutation_background=5000, compute_importance=True):
    """Spatially grouped presence-background CV; returns fold metrics and importance."""
    pres = species_df.copy()
    bg = background.loc[~background.h3_cell.isin(set(pres.h3_cell))].copy()
    if len(pres) < 8 or len(bg) < 1000:
        return pd.DataFrame(), pd.DataFrame(), {"status": "insufficient_data"}
    bg = bg.sample(min(30000, len(bg)), random_state=seed).reset_index(drop=True)
    if record_weights is not None:
        # Recalculate weights for the sampled background to keep alignment exact.
        bw = record_weights.reindex(bg.h3_cell).to_numpy(dtype=float)
        bw = np.where(np.isfinite(bw) & (bw > 0), bw, 1.0)
    else:
        bw = np.ones(len(bg), dtype=float)
    x = pd.concat([pres[BIO], bg[BIO]], ignore_index=True)
    y = np.r_[np.ones(len(pres), dtype=int), np.zeros(len(bg), dtype=int)]
    coords = pd.concat([pres[["lon", "lat"]], bg[["lon", "lat"]]], ignore_index=True)
    groups = spatial_block_ids(coords, block_km)
    positive_blocks = len(set(groups[:len(pres)]))
    k = min(int(n_splits), positive_blocks)
    if k < 2:
        return pd.DataFrame(), pd.DataFrame(), {"status": "insufficient_positive_spatial_blocks", "positive_blocks": positive_blocks}
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    sample_weight = np.r_[np.ones(len(pres)), bw] if variant == "record_density_weighted" else None
    metrics, importance = [], []
    for fold, (tr, te) in enumerate(splitter.split(x, y, groups), start=1):
        if y[te].sum() < 2 or y[tr].sum() < 5 or len(np.unique(y[te])) < 2:
            continue
        model = make_maxent_model(seed + fold)
        sw = sample_weight[tr] if sample_weight is not None else None
        model.fit(x.iloc[tr], y[tr], sample_weight=sw)
        scores = np.asarray(model.predict(x.iloc[te]), dtype=float)
        auc = float(roc_auc_score(y[te], scores))
        pscore = scores[y[te] == 1]; bscore = scores[y[te] == 0]
        cbi = continuous_boyce_index(pscore, bscore)
        metrics.append({"species": pres.species.iloc[0], "variant": variant, "block_km": block_km,
                        "fold": fold, "n_train_presence": int(y[tr].sum()),
                        "n_test_presence": int(y[te].sum()), "n_test_background": int((y[te] == 0).sum()),
                        "auc_presence_background": auc, "continuous_boyce": cbi})
        # One held-out-fold permutation analysis; cap background rows to control runtime.
        te_pos = np.where(y[te] == 1)[0]
        te_neg = np.where(y[te] == 0)[0]
        rng = np.random.default_rng(seed + fold)
        if len(te_neg) > max_permutation_background:
            te_neg = rng.choice(te_neg, max_permutation_background, replace=False)
        use = np.r_[te_pos, te_neg]
        x_eval = x.iloc[te].iloc[use].reset_index(drop=True)
        y_eval = y[te][use]
        if compute_importance and len(np.unique(y_eval)) == 2 and len(te_pos) >= 3:
            def scorer(est, xx, yy):
                return roc_auc_score(yy, est.predict(xx))
            pi = permutation_importance(model, x_eval, y_eval, scoring=scorer,
                                        n_repeats=3, random_state=seed + fold, n_jobs=1)
            importance.extend([{"species": pres.species.iloc[0], "variant": variant,
                                "block_km": block_km, "fold": fold, "feature": f,
                                "auc_drop_mean": float(v), "auc_drop_sd": float(s)}
                               for f, v, s in zip(BIO, pi.importances_mean, pi.importances_std)])
    mdf = pd.DataFrame(metrics); idf = pd.DataFrame(importance)
    status = "ok" if len(mdf) >= 3 else "limited_spatial_cv_folds"
    summary = {"status": status, "positive_spatial_blocks": positive_blocks,
               "valid_folds": int(len(mdf)), "auc_mean": float(mdf.auc_presence_background.mean()) if len(mdf) else np.nan,
               "auc_sd": float(mdf.auc_presence_background.std(ddof=1)) if len(mdf) > 1 else np.nan,
               "boyce_mean": float(mdf.continuous_boyce.mean()) if len(mdf) and mdf.continuous_boyce.notna().any() else np.nan}
    return mdf, idf, summary


def fit_final_species_models(occurrences: dict, background: pd.DataFrame, all_occurrences: dict,
                             max_background=30000, seed=SEED, block_sizes=(25.0, 50.0, 100.0)):
    if background.empty:
        raise ValueError("Cannot fit species models: background table is empty.")
    if not set(BIO).issubset(background.columns):
        missing = sorted(set(BIO) - set(background.columns))
        raise KeyError(f"Background table is missing BIO predictors: {missing}")
    bg_base = background.loc[background[BIO].notna().all(axis=1)].copy()
    if bg_base.empty:
        raise ValueError("Cannot fit species models: no background rows have complete BIO1–BIO19 values.")
    pred_frames, metrics, fold_frames, importance_frames, fitted = [], [], [], [], {}
    # One consistent exploratory record-density surface for all background cells.
    record_weights_by_cell = pd.Series(
        make_record_density_weights(bg_base, all_occurrences), index=bg_base.h3_cell
    )
    for sp, pres in occurrences.items():
        bg = bg_base.loc[~bg_base.h3_cell.isin(set(pres.h3_cell))].copy()
        bg = bg.sample(min(max_background, len(bg)), random_state=seed).reset_index(drop=True)
        # Primary spatial block size plus two scale sensitivities for the standard model.
        for block_km in block_sizes:
            cv, imp, summary = fit_spatial_cv(
                pres, bg_base, variant="standard", block_km=block_km, seed=seed,
                record_weights=record_weights_by_cell, compute_importance=(float(block_km) == 50.0)
            )
            fold_frames.append(cv); importance_frames.append(imp)
            summary.update({"species": sp, "variant": "standard", "block_km": float(block_km),
                            "n_presence_records_after_extent": int(pres.raw_records_in_cell.sum()),
                            "n_unique_presence_cells": int(len(pres)), "n_background_fit": int(len(bg))})
            metrics.append(summary)
        # Weighted branch is a single, explicitly exploratory sensitivity at the primary 50-km block size.
        cv, imp, summary = fit_spatial_cv(
            pres, bg_base, variant="record_density_weighted", block_km=50.0, seed=seed,
            record_weights=record_weights_by_cell, compute_importance=False
        )
        fold_frames.append(cv); importance_frames.append(imp)
        summary.update({"species": sp, "variant": "record_density_weighted", "block_km": 50.0,
                        "n_presence_records_after_extent": int(pres.raw_records_in_cell.sum()),
                        "n_unique_presence_cells": int(len(pres)), "n_background_fit": int(len(bg))})
        metrics.append(summary)
        # Fit full-domain models for projection, separately for the standard and weighted assumptions.
        for variant in ["standard", "record_density_weighted"]:
            model = make_maxent_model(seed)
            x_train = pd.concat([pres[BIO], bg[BIO]], ignore_index=True)
            y_train = np.r_[np.ones(len(pres), dtype=int), np.zeros(len(bg), dtype=int)]
            sw = None
            if variant == "record_density_weighted":
                sw = np.r_[np.ones(len(pres)), record_weights_by_cell.reindex(bg.h3_cell).to_numpy(dtype=float)]
            model.fit(x_train, y_train, sample_weight=sw)
            fitted[(sp, variant)] = model
            pred = model.predict(bg_base[BIO])
            pred_frames.append(pd.DataFrame({"h3_cell": bg_base.h3_cell,
                                             f"{sp}__{variant}__suitability": pred}))
    predictions = bg_base[["h3_cell", "lon", "lat", "country_code"]].copy()
    for p in pred_frames:
        predictions = predictions.merge(p, on="h3_cell", how="left")
    folds_df = pd.concat([x for x in fold_frames if len(x)], ignore_index=True) if any(len(x) for x in fold_frames) else pd.DataFrame()
    imp_df = pd.concat([x for x in importance_frames if len(x)], ignore_index=True) if any(len(x) for x in importance_frames) else pd.DataFrame()
    return predictions, pd.DataFrame(metrics), folds_df, imp_df, fitted


def mess_surface(calibration: pd.DataFrame, target: pd.DataFrame, predictors=BIO) -> np.ndarray:
    """MESS-style multivariate environmental similarity; negative values indicate novelty."""
    scores = []
    for col in predictors:
        v = calibration[col].dropna().to_numpy(float)
        x = target[col].to_numpy(float)
        if len(v) < 10:
            continue
        v_sorted = np.sort(v); lo, hi = float(v_sorted[0]), float(v_sorted[-1])
        span = max(hi - lo, 1e-12)
        q = np.searchsorted(v_sorted, x, side="right") / len(v_sorted)
        inside = 200.0 * np.minimum(q, 1.0 - q)
        outside = np.where(x < lo, -100.0 * (lo - x) / span,
                           np.where(x > hi, -100.0 * (x - hi) / span, inside))
        scores.append(outside)
    if not scores:
        return np.full(len(target), np.nan)
    return np.nanmin(np.vstack(scores), axis=0)


def run_elephant_transfer(occurrences: dict, background: pd.DataFrame, max_background=30000, seed=SEED):
    sp = "asian_elephant"; occ = occurrences[sp]
    source = occ[occ.country_code == "TH"].copy()
    target = background[background.country_code.isin(["KH", "LA"])].copy()
    source_bg = background[background.country_code == "TH"].copy()
    if len(source) < 20 or len(source_bg) < 1000:
        return pd.DataFrame(), pd.DataFrame([{"status": "insufficient_source_data"}])
    source_bg = source_bg.loc[~source_bg.h3_cell.isin(set(source.h3_cell))]
    source_bg = source_bg.sample(min(max_background, len(source_bg)), random_state=seed)
    model = make_maxent_model(seed)
    x = pd.concat([source[BIO], source_bg[BIO]], ignore_index=True)
    y = np.r_[np.ones(len(source)), np.zeros(len(source_bg))]
    model.fit(x, y)
    target["elephant_thailand_model_score"] = model.predict(target[BIO])
    target["MESS"] = mess_surface(source_bg, target, BIO)
    target["environmentally_novel"] = target.MESS < 0
    rows = []
    for cc in ["KH", "LA"]:
        p = occ[occ.country_code == cc]
        b = target[target.country_code == cc]
        auc = np.nan; status = "insufficient_target_presence_cells"
        # A target H3 cell containing a known presence must not also be used
        # as a background case in the same target-domain discrimination test.
        b_eval = b.loc[~b.h3_cell.isin(set(p.h3_cell))].copy()
        if p.h3_cell.nunique() >= 10 and len(b_eval) >= 100:
            # This remains an exploratory presence-background AUC, not an
            # estimate of population-level predictive accuracy.
            ps = model.predict(p[BIO])
            bs = model.predict(b_eval[BIO].sample(min(10000, len(b_eval)), random_state=seed)[BIO])
            auc = float(roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(bs))], np.r_[ps, bs]))
            status = "exploratory_target_presence_background_auc_excluding_presence_cells"
        rows.append({"country_code": cc, "source_presence_unique_cells": int(len(source)),
                     "target_presence_records": int(p.raw_records_in_cell.sum()),
                     "target_presence_unique_cells": int(len(p)),
                     "target_background_cells_domain": int(len(b)),
                     "target_background_cells": int(len(b_eval)),
                     "target_presence_background_auc": auc, "evaluation_status": status,
                     "MESS_negative_share": float((b.MESS < 0).mean()) if len(b) else np.nan})
    return target[["h3_cell", "lon", "lat", "country_code", "elephant_thailand_model_score", "MESS", "environmentally_novel"]], pd.DataFrame(rows)


def fuzzy_cmeans(X, k, m=2.0, seed=SEED, max_iter=250, tol=1e-5):
    rng = np.random.default_rng(seed)
    U = rng.dirichlet(np.ones(k), size=len(X))
    for it in range(max_iter):
        Um = U ** m
        centers = (Um.T @ X) / np.maximum(Um.sum(axis=0)[:, None], 1e-12)
        d = np.maximum(cdist(X, centers), 1e-10)
        inv = d ** (-2.0 / (m - 1.0))
        U_new = inv / inv.sum(axis=1, keepdims=True)
        shift = np.linalg.norm(U_new - U) / np.sqrt(U.size)
        U = U_new
        if shift < tol:
            break
    d2 = cdist(centers, centers) ** 2
    np.fill_diagonal(d2, np.inf)
    xb = float(np.sum((U ** m) * (cdist(X, centers) ** 2)) /
               (len(X) * max(float(np.min(d2)), 1e-12)))
    pc = float(np.mean(np.sum(U ** 2, axis=1)))
    return U, centers, {"xie_beni": xb, "partition_coefficient": pc, "iterations": it + 1}


def run_seasonal_fuzzy(seasonal: pd.DataFrame, k_values=range(2, 7), seeds=(11, 23, 42),
                       sample_cells=5000, spatial_lambda=0.25, seed=SEED,
                       max_iter=150, tolerance=1e-4):
    d = seasonal.loc[in_operational_extent(seasonal)].copy()
    extent_n = len(d)
    valid = d[["NDVI_t1", "NDWI_t1", "NDVI_t2", "NDWI_t2"]].apply(lambda s: s.between(-1, 1)).all(axis=1)
    invalid_n = int((~valid).sum())
    d = d.loc[valid].dropna(subset=["NDVI_t1", "NDWI_t1", "NDVI_t2", "NDWI_t2"]).reset_index(drop=True)
    if len(d) < 1000:
        return pd.DataFrame(), pd.DataFrame(), {"status": "insufficient_valid_seasonal_cells", "n": len(d)}
    k_values = sorted({int(k) for k in k_values if int(k) >= 2 and int(k) < 2 * min(sample_cells, len(d))})
    if not k_values:
        return pd.DataFrame(), pd.DataFrame(), {"status": "no_valid_cluster_counts", "n": len(d)}
    if not seeds:
        return pd.DataFrame(), pd.DataFrame(), {"status": "no_random_seeds_supplied", "n": len(d)}
    x1 = d[["NDVI_t1", "NDWI_t1"]].to_numpy(float)
    x2 = d[["NDVI_t2", "NDWI_t2"]].to_numpy(float)
    pooled = np.vstack([x1, x2])
    mu = pooled.mean(axis=0); sd = pooled.std(axis=0); sd[sd == 0] = 1
    z1 = (x1 - mu) / sd; z2 = (x2 - mu) / sd
    rng = np.random.default_rng(seed)
    take = rng.choice(len(d), min(sample_cells, len(d)), replace=False)
    z_eval = np.vstack([z1[take], z2[take]])
    diagnostics = []; best = None
    for k in k_values:
        runs = []
        for s in seeds:
            U, C, met = fuzzy_cmeans(z_eval, k, seed=s, max_iter=max_iter, tol=tolerance)
            runs.append((U, C, met, s))
        aris = []
        idx = rng.choice(len(z_eval), min(20000, len(z_eval)), replace=False)
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                aris.append(adjusted_rand_score(runs[i][0][idx].argmax(1), runs[j][0][idx].argmax(1)))
        xb = float(np.median([r[2]["xie_beni"] for r in runs]))
        stability = float(np.median(aris)) if aris else np.nan
        diagnostics.append({"k": int(k), "median_xie_beni": xb,
                            "median_partition_coefficient": float(np.median([r[2]["partition_coefficient"] for r in runs])),
                            "median_pairwise_ARI": stability})
        eligible = np.isfinite(stability) and stability >= 0.80
        score = xb if eligible else xb + 1e6
        if best is None or score < best[0]:
            best = (score, int(k), min(runs, key=lambda r: r[2]["xie_beni"]))
    if best is None or best[0] >= 1e6:
        # No k passed the stability screen: retain the lowest-XB candidate but flag it.
        k = min(diagnostics, key=lambda q: q["median_xie_beni"])["k"]
        chosen = next((r for r in []), None)
        runs = []
        for s in seeds:
            U, C, met = fuzzy_cmeans(z_eval, int(k), seed=s, max_iter=max_iter, tol=tolerance)
            runs.append((U, C, met, s))
        chosen = min(runs, key=lambda r: r[2]["xie_beni"])
        stability_status = "no_candidate_met_ARI_0.80"
    else:
        _, k, chosen = best
        stability_status = "selected_candidate_met_ARI_0.80"
    # Apply the selected shared prototypes from the diagnostic sample to the full grid.
    # This keeps the cluster definitions shared while avoiding an expensive full-grid refit.
    centers = chosen[1]
    def memberships_to_centers(X, C, fuzzifier=2.0):
        dist = np.maximum(cdist(X, C), 1e-10)
        inv = dist ** (-2.0 / (fuzzifier - 1.0))
        return inv / inv.sum(axis=1, keepdims=True)
    n = len(d)
    U_full = memberships_to_centers(np.vstack([z1, z2]), centers)
    u1 = U_full[:n]; u2 = U_full[n:]
    # Spatial regularisation is an explicit post-fit neighbour blend, not formal temporal coupling.
    coords = np.radians(d[["lat", "lon"]].to_numpy(float))
    nn = NearestNeighbors(n_neighbors=7, algorithm="ball_tree", metric="haversine").fit(coords)
    neigh = nn.kneighbors(return_distance=False)[:, 1:]
    def smooth(u, lam):
        nbr_mean = u[neigh].mean(axis=1)
        out = (1 - lam) * u + lam * nbr_mean
        return out / out.sum(axis=1, keepdims=True)
    u1s = smooth(u1, spatial_lambda); u2s = smooth(u2, spatial_lambda)
    def entropy(u):
        return -np.sum(u * np.log(np.maximum(u, 1e-12)), axis=1) / np.log(u.shape[1])
    out = d[["h3_cell", "lon", "lat"]].copy()
    out["dominant_state_t1"] = u1s.argmax(axis=1)
    out["dominant_state_t2"] = u2s.argmax(axis=1)
    out["dominant_state_changed"] = out.dominant_state_t1 != out.dominant_state_t2
    out["membership_shift_l1"] = np.abs(u1s - u2s).sum(axis=1) / 2
    out["entropy_t1"] = entropy(u1s); out["entropy_t2"] = entropy(u2s)
    for j in range(k):
        out[f"membership_t1_{j}"] = u1s[:, j]
        out[f"membership_t2_{j}"] = u2s[:, j]
    lam_rows = []
    for lam in [0.0, 0.25, 0.5]:
        a = smooth(u1, lam); b = smooth(u2, lam)
        lam_rows.append({"spatial_lambda": lam,
                         "dominant_state_change_pct": float((a.argmax(1) != b.argmax(1)).mean() * 100),
                         "mean_membership_shift_l1": float((np.abs(a - b).sum(1) / 2).mean())})
    diag = pd.DataFrame(diagnostics)
    diag["selected_k"] = int(k); diag["selection_status"] = stability_status
    meta = {"status": "completed_shared_prototype_seasonal_fuzzy_clustering",
            "n_valid_cells": int(len(d)), "n_outside_extent_or_invalid_rows_removed": int(len(seasonal) - len(d)),
            "prototype_fit_max_iter": int(max_iter), "prototype_fit_tolerance": float(tolerance),
            "n_invalid_index_rows_within_extent": invalid_n,
            "n_rows_after_extent_filter_before_index_QC": int(extent_n),
            "spatial_lambda_sensitivity": lam_rows,
            "selected_k": int(k), "prototype_fit_sample_cells": int(len(take)),
            "stability_status": stability_status,
            "spatial_lambda_primary": float(spatial_lambda), "seasonal_input_quality_note":
            "Legacy precomputed indices; raw MODIS QA layers were not included in supplied archive. Out-of-range index rows were excluded, not clipped.", "algorithm_note":
            "Shared-prototype seasonal fuzzy clustering with post-fit spatial neighbour regularisation; not formal temporally coupled ST-FCM."}
    return out, diag, meta


def run_tree_shap(occurrences: dict, background: pd.DataFrame, seed=SEED,
                  n_background=20000, n_explain=3000):
    """Explain a separate RF model on held-out presence/background samples."""
    import shap
    bg = background.sample(min(n_background, len(background)), random_state=seed)
    rows, meta = [], []
    for sp, pres in occurrences.items():
        if len(pres) < 20:
            meta.append({"species": sp, "status": "insufficient_presence_cells_for_holdout_explanation",
                         "n_presence": len(pres)}); continue
        b = bg.loc[~bg.h3_cell.isin(set(pres.h3_cell))]
        if len(b) < 100:
            meta.append({"species": sp, "status": "insufficient_background_cells", "n_presence": len(pres),
                         "n_background": len(b)}); continue
        x = pd.concat([pres[BIO], b[BIO]], ignore_index=True)
        y = np.r_[np.ones(len(pres), dtype=int), np.zeros(len(b), dtype=int)]
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.25, random_state=seed, stratify=y)
        if len(np.unique(y[te])) < 2:
            meta.append({"species": sp, "status": "holdout_lacks_both_classes", "n_presence": len(pres),
                         "n_background": len(b)}); continue
        rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                    class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
        rf.fit(x.iloc[tr], y[tr])
        test_x = x.iloc[te]
        sample_idx = np.random.default_rng(seed).choice(len(test_x), min(n_explain, len(test_x)), replace=False)
        sample = test_x.iloc[sample_idx]
        explainer = shap.TreeExplainer(rf)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            sv = np.asarray(values[1])
        else:
            arr = np.asarray(values)
            sv = arr[:, :, 1] if arr.ndim == 3 else arr
        imp = np.abs(sv).mean(axis=0)
        rows.extend([{"species": sp, "feature": f, "mean_abs_shap": float(v)} for f, v in zip(BIO, imp)])
        meta.append({"species": sp, "status": "completed_heldout_explanation", "n_presence_unique_cells": len(pres),
                     "n_background": len(b), "n_train": int(len(tr)), "n_holdout": int(len(te)),
                     "n_explained": int(len(sample)),
                     "model": "RandomForest presence-background classifier; SHAP evaluated on held-out samples"})
    return pd.DataFrame(rows), pd.DataFrame(meta)


def build_screening(predictions: pd.DataFrame, model_metrics: pd.DataFrame):
    """Build percentile composites and transparent internal reliability weights.

    Reliability is operationalised from spatial-CV discrimination skill,
    between-fold AUC variability, and the proportion of valid folds. These
    are internal model diagnostics, not externally calibrated probabilities
    that a species layer is correct. Equal-species aggregation is retained as
    a sensitivity baseline.
    """
    out = predictions.copy()
    species = list(SPECIES_FILES)
    pct_cols = []
    for sp in species:
        c = f"{sp}__standard__suitability"
        if c not in out:
            continue
        pc = f"{sp}__within_region_percentile"
        out[pc] = out[c].rank(pct=True, method="average")
        pct_cols.append(pc)

    out["species_evidence_count"] = out[pct_cols].notna().sum(axis=1) if pct_cols else 0
    out["equal_species_percentile_summary"] = out[pct_cols].mean(axis=1) if pct_cols else np.nan

    weight_rows = []
    for sp in species:
        mm = model_metrics[(model_metrics.species == sp) &
                           (model_metrics.variant == "standard") &
                           (model_metrics.block_km == 50.0)] if len(model_metrics) else pd.DataFrame()
        if len(mm):
            row = mm.iloc[0]
            auc = float(row.get("auc_mean", np.nan))
            auc_sd = float(row.get("auc_sd", np.nan))
            valid_folds = int(row.get("valid_folds", 0) or 0)
        else:
            auc, auc_sd, valid_folds = np.nan, np.nan, 0
        # Skill is zero at chance-level discrimination; fold instability
        # and incomplete five-fold support reduce the internal weight.
        skill = max(0.0, min(1.0, 2.0 * (auc - 0.5))) if np.isfinite(auc) else 0.0
        stability = float(np.exp(-max(0.0, auc_sd))) if np.isfinite(auc_sd) else 0.0
        fold_support = min(1.0, valid_folds / 5.0)
        raw_reliability = skill * stability * fold_support if valid_folds >= 3 else 0.0
        weight_rows.append({"species": sp, "spatial_cv_auc_mean": auc,
                            "spatial_cv_auc_sd": auc_sd, "valid_spatial_folds": valid_folds,
                            "auc_skill_component": skill, "fold_stability_component": stability,
                            "fold_support_component": fold_support,
                            "reliability_weight_raw": raw_reliability})

    weight_table = pd.DataFrame(weight_rows)
    total_weight = float(weight_table.reliability_weight_raw.sum()) if len(weight_table) else 0.0
    if total_weight > 0:
        weight_table["reliability_weight_normalized"] = weight_table.reliability_weight_raw / total_weight
    else:
        weight_table["reliability_weight_normalized"] = 0.0
    weight_lookup = dict(zip(weight_table.species, weight_table.reliability_weight_normalized))

    rel_cols = [f"{sp}__within_region_percentile" for sp in species
                if f"{sp}__within_region_percentile" in out]
    rel_w = np.array([weight_lookup.get(sp, 0.0) for sp in species
                      if f"{sp}__within_region_percentile" in out], dtype=float)
    vals = out[rel_cols].to_numpy(float) if rel_cols else np.empty((len(out), 0))
    valid = np.isfinite(vals)
    numerator = np.nansum(vals * rel_w[None, :], axis=1) if rel_cols else np.zeros(len(out))
    denominator = np.sum(valid * rel_w[None, :], axis=1) if rel_cols else np.zeros(len(out))
    out["reliability_weighted_composite"] = np.divide(
        numerator, denominator, out=np.full(len(out), np.nan), where=denominator > 0)
    out["reliability_weight_coverage"] = (valid & (rel_w[None, :] > 0)).sum(axis=1) if rel_cols else 0

    # Retain the simpler AUC-skill-only variant as a sensitivity scenario.
    auc_skill = np.array([max(0.0, 2.0 * (weight_table.loc[weight_table.species == sp,
                         "spatial_cv_auc_mean"].iloc[0] - 0.5))
                          if len(weight_table.loc[weight_table.species == sp]) and
                          np.isfinite(weight_table.loc[weight_table.species == sp,
                          "spatial_cv_auc_mean"].iloc[0]) else 0.0
                          for sp in species if f"{sp}__within_region_percentile" in out], dtype=float)
    auc_den = np.sum(valid * auc_skill[None, :], axis=1) if rel_cols else np.zeros(len(out))
    auc_num = np.nansum(vals * auc_skill[None, :], axis=1) if rel_cols else np.zeros(len(out))
    out["auc_skill_weighted_sensitivity"] = np.divide(
        auc_num, auc_den, out=np.full(len(out), np.nan), where=auc_den > 0)
    out["auc_skill_weight_coverage"] = (valid & (auc_skill[None, :] > 0)).sum(axis=1) if rel_cols else 0
    weight_table["weight_status"] = np.where(
        weight_table.reliability_weight_normalized > 0,
        "internal_spatial_cv_reliability_proxy_not_external_validation",
        "not_weighted_insufficient_or_no_positive_spatial_cv_skill")
    return out, weight_table


def jenks_classify(df: pd.DataFrame, field: str, n_classes=3):
    """Classify finite values with guarded Jenks breaks.

    The number of classes is reduced when the data contain fewer distinct
    values. Empty and constant inputs are returned without raising an error.
    """
    if field not in df.columns:
        raise KeyError(f"Jenks input field not found: {field}")
    if not isinstance(n_classes, int) or n_classes < 1:
        raise ValueError("n_classes must be a positive integer")

    out = df.copy()
    values = pd.to_numeric(out[field], errors="coerce")
    finite = values[np.isfinite(values)]
    out[field + "_class"] = pd.Series(pd.NA, index=out.index, dtype="object")
    if finite.empty:
        return out, []

    unique_n = int(finite.nunique())
    if unique_n == 1 or n_classes == 1:
        out.loc[finite.index, field + "_class"] = "Relative_Class_1"
        value = float(finite.iloc[0])
        return out, [value, value]

    effective_classes = min(n_classes, unique_n)
    try:
        import jenkspy
    except ImportError as exc:
        raise ImportError("Jenks classification requires the 'jenkspy' package for non-constant data.") from exc
    breaks = list(map(float, jenkspy.jenks_breaks(finite.to_numpy(float), n_classes=effective_classes)))
    # Jenks should return strictly increasing breakpoints, but guard against
    # duplicate edges from numerical precision or library-version changes.
    breaks = sorted(set(breaks))
    effective_classes = len(breaks) - 1
    if effective_classes < 1:
        out.loc[finite.index, field + "_class"] = "Relative_Class_1"
        return out, breaks

    labels = [f"Relative_Class_{i+1}" for i in range(effective_classes)]
    out[field + "_class"] = pd.cut(values, bins=breaks, labels=labels,
                                   include_lowest=True, duplicates="drop")
    return out, breaks


def save_run_manifest(output_dir: str | Path, metadata: dict):
    p = Path(output_dir); p.mkdir(parents=True, exist_ok=True)
    (p / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

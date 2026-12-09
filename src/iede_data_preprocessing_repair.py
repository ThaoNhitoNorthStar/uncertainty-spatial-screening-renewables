"""IEDE data-preprocessing repair utilities.

Run after mounting Drive and defining DATA_DIR. This script does NOT fabricate
missing raw WorldClim/MODIS inputs. It repairs occurrence metadata and H3/BIO
alignment, validates raster metadata, and supplies explicit MODIS QA masks.

Expected inputs in DATA_DIR:
  gbif_<species>_h3_utm.csv
  clv_h3_background_grid.csv
Raw WorldClim archive is downloaded from the official WorldClim 2.1 endpoint
when absent. Raw MODIS HDF granules must be downloaded separately via Earthdata.
"""
from pathlib import Path
import re, zipfile, hashlib, json
import numpy as np
import pandas as pd
import rasterio
from rasterio.sample import sample_gen
from pyproj import Transformer

SPECIES = {
    "mekong_giant_catfish": "Pangasianodon gigas",
    "eastern_sarus_crane": "Antigone antigone sharpii (working name; GBIF Backbone verification pending)",
    "asian_elephant": "Elephas maximus",
}
H3_RES = 7
WORLDCLIM_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_bio.zip"


def _h3_cell(lat, lon, resolution=H3_RES):
    import h3
    fn = h3.latlng_to_cell if hasattr(h3, "latlng_to_cell") else h3.geo_to_h3
    return fn(float(lat), float(lon), resolution)


def repair_occurrence_file(path, species_label, output_dir=None):
    """Preserve raw names/IDs, flag BOLD tokens, deduplicate by occurrenceID,
    and calculate per-point UTM zone plus regional equal-area coordinates.
    Coordinate/date collisions with different occurrenceIDs are retained but flagged.
    """
    path = Path(path); output_dir = Path(output_dir or path.parent); output_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(path)
    required = {"decimalLatitude", "decimalLongitude"}
    if not required.issubset(d.columns): raise ValueError(f"Missing columns: {required-set(d.columns)}")
    d["scientificName_raw"] = d.get("scientificName", pd.Series(index=d.index, dtype=object))
    d["species_raw"] = d.get("species", pd.Series(index=d.index, dtype=object))
    # A BOLD-prefixed token is retained as a source identifier, not treated as a taxon name.
    d["bold_identifier"] = d["scientificName_raw"].astype(str).str.extract(r"(?i)^(BOLD:[A-Z0-9]+)$", expand=False)
    # This is a working analysis label, not a claim that the name has been
    # verified as the currently accepted GBIF Backbone taxon.
    d["working_focal_name"] = SPECIES[species_label]
    d["taxonomy_status"] = "working_label_not_backbone_verified"
    d["taxonomic_name_review"] = np.where(d["bold_identifier"].notna(), "BOLD_token_preserved_check_source",
                                  np.where(d["scientificName_raw"].astype(str).str.contains(r"(?i)^(?:Grus antigone|Antigone antigone|Pangasianodon gigas|Elephas maximus)", regex=True), "candidate_name_matches_focal_group_review_backbone", "manual_taxonomic_review"))
    d["decimalLatitude"] = pd.to_numeric(d["decimalLatitude"], errors="coerce")
    d["decimalLongitude"] = pd.to_numeric(d["decimalLongitude"], errors="coerce")
    valid = d["decimalLatitude"].between(-90,90) & d["decimalLongitude"].between(-180,180)
    d["coordinate_valid"] = valid
    d = d.loc[valid].copy()
    # Recompute H3 directly from WGS84 coordinates; UTM never feeds H3 indexing.
    d["h3_cell"] = [_h3_cell(a,b) for a,b in zip(d.decimalLatitude,d.decimalLongitude)]
    # Select UTM zone from longitude: 47N for 96-102E, 48N for 102-108E, 49N for 108-114E.
    zones = np.where(d.decimalLongitude < 102, 47, np.where(d.decimalLongitude < 108, 48, 49))
    d["utm_zone"] = zones
    d["utm_epsg"] = 32600 + zones
    d["utm_x_m"] = np.nan; d["utm_y_m"] = np.nan
    for zone in sorted(set(zones)):
        m = zones == zone
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{32600+int(zone)}", always_xy=True)
        x,y = tr.transform(d.loc[m,"decimalLongitude"].to_numpy(), d.loc[m,"decimalLatitude"].to_numpy())
        d.loc[m,"utm_x_m"] = x; d.loc[m,"utm_y_m"] = y
    # A single regional equal-area CRS for cross-country area/distance operations.
    tr_eq = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    d["equal_area_x_m"], d["equal_area_y_m"] = tr_eq.transform(d.decimalLongitude.to_numpy(), d.decimalLatitude.to_numpy())
    # Exact row duplicates can be dropped. Repeated occurrenceIDs are reviewed and one
    # representative is retained, prioritising the smallest stated coordinate uncertainty.
    d = d.drop_duplicates().copy()
    if "coordinateUncertaintyInMeters" in d:
        d["coordinateUncertaintyInMeters"] = pd.to_numeric(d.coordinateUncertaintyInMeters, errors="coerce")
        d = d.sort_values(["coordinateUncertaintyInMeters"], na_position="last")
    if "occurrenceID" in d:
        id_text = d["occurrenceID"].astype("string").str.strip()
        has_id = d["occurrenceID"].notna() & id_text.ne("")
        d["duplicate_occurrenceID"] = False
        d.loc[has_id, "duplicate_occurrenceID"] = d.loc[has_id, "occurrenceID"].duplicated(keep=False)
        review = d.loc[d["duplicate_occurrenceID"]].copy()
        if len(review): review.to_csv(output_dir/f"{species_label}_duplicate_occurrenceID_review.csv", index=False)
        # Missing IDs are not treated as one shared identifier; retain those rows.
        identified = d.loc[has_id].drop_duplicates(subset=["occurrenceID"], keep="first")
        unidentified = d.loc[~has_id]
        d = pd.concat([identified, unidentified], ignore_index=True)
    else:
        d["duplicate_occurrenceID"] = False
    if {"decimalLatitude","decimalLongitude","eventDate"}.issubset(d.columns):
        d["same_coordinate_date_collision"] = d.duplicated(["decimalLatitude","decimalLongitude","eventDate"], keep=False)
    d.to_csv(output_dir/f"{species_label}_occurrence_repaired.csv", index=False)
    return d


def download_and_validate_worldclim(data_dir, scratch_dir):
    """Download if needed and validate all 19 WorldClim 2.1 BIO rasters."""
    import requests
    scratch = Path(scratch_dir); scratch.mkdir(parents=True, exist_ok=True)
    zpath = scratch/"wc2.1_5m_bio.zip"
    if not zpath.exists():
        r = requests.get(WORLDCLIM_URL, stream=True, timeout=300); r.raise_for_status()
        with open(zpath,"wb") as f:
            for chunk in r.iter_content(1024*1024):
                if chunk: f.write(chunk)
    bio_dir = scratch/"wc2.1_5m_bio"; bio_dir.mkdir(exist_ok=True)
    if not any(bio_dir.glob("*.tif")):
        with zipfile.ZipFile(zpath) as zz: zz.extractall(bio_dir)
    rasters = sorted(bio_dir.glob("*.tif"))
    expected = {f"bio_{i}" for i in range(1,20)}
    found = {p.stem.replace("wc2.1_5m_","") for p in rasters}
    if found != expected:
        raise RuntimeError(f"Expected 19 BIO layers; missing={sorted(expected-found)}, extra={sorted(found-expected)}")
    rows=[]; ref=None
    for p in rasters:
        with rasterio.open(p) as src:
            meta={"file":p.name,"crs":str(src.crs),"width":src.width,"height":src.height,
                  "res_x":src.res[0],"res_y":src.res[1],"nodata":src.nodata,
                  "bounds":str(src.bounds),"dtype":src.dtypes[0]}
            if src.crs is None: raise RuntimeError(f"Missing CRS: {p.name}")
            if ref is None: ref=(src.crs,src.transform,src.width,src.height)
            else:
                if (src.crs,src.transform,src.width,src.height) != ref:
                    raise RuntimeError(f"Raster grid mismatch: {p.name}")
            rows.append(meta)
    pd.DataFrame(rows).to_csv(Path(data_dir)/"worldclim_raster_manifest.csv",index=False)
    sha=hashlib.sha256(zpath.read_bytes()).hexdigest()
    (Path(data_dir)/"worldclim_source_manifest.json").write_text(json.dumps({"source_url":WORLDCLIM_URL,"sha256_zip":sha,"n_bio_layers":len(rasters)},indent=2))
    return bio_dir


def extract_bio_at_h3_centres(background_grid, bio_dir):
    """One BIO vector per H3 cell centre; use the same values for occurrences in that cell."""
    bg=background_grid[["h3_cell","lat","lng"]].drop_duplicates("h3_cell").copy()
    if bg.h3_cell.duplicated().any(): raise ValueError("H3 grid contains duplicate cell IDs")
    coords=list(zip(bg.lng.astype(float),bg.lat.astype(float)))
    for p in sorted(Path(bio_dir).glob("*.tif")):
        var=p.stem.replace("wc2.1_5m_","")
        with rasterio.open(p) as src:
            vals=[]
            for v in sample_gen(src,coords,masked=True):
                x=v[0]
                vals.append(np.nan if np.ma.is_masked(x) else float(x))
            bg[var]=vals
    bio=[f"bio_{i}" for i in range(1,20)]
    if not set(bio).issubset(bg.columns): raise RuntimeError("BIO extraction incomplete")
    bg["bio_complete"] = bg[bio].notna().all(axis=1)
    return bg


def join_occurrences_to_h3_bio(occurrence_df, h3_bio, species_label, data_dir):
    bio=[f"bio_{i}" for i in range(1,20)]
    joined=occurrence_df.merge(h3_bio[["h3_cell"]+bio],on="h3_cell",how="left",validate="many_to_one")
    unmatched=joined.loc[joined[bio].isna().any(axis=1)]
    if len(unmatched): unmatched.to_csv(Path(data_dir)/f"{species_label}_occurrences_without_bio.csv",index=False)
    joined=joined.dropna(subset=bio).copy()
    joined.to_csv(Path(data_dir)/f"{species_label}_presence_env_h3centre.csv",index=False)
    return joined


# ---- MODIS QA helpers: apply these to arrays read from the matching HDF subdatasets ----
def mod13q1_valid_mask(ndvi_raw, summary_qa):
    """Strict MOD13Q1: SummaryQA=0 (good), valid NDVI integer range -2000..10000."""
    return (summary_qa == 0) & (ndvi_raw >= -2000) & (ndvi_raw <= 10000) & (ndvi_raw != -3000)


def mod09ga_valid_mask(green_raw, nir_raw, state_1km, qc_500m):
    """Conservative clear-pixel mask for MOD09GA Green (band 4) and NIR (band 2).
    state_1km bits: cloud state 0-1=clear; shadow bit2=0; cirrus bits8-9=0;
    internal cloud bit10=0; snow bit12=0; adjacent cloud bit13=0.
    QC_500m 2-bit band quality: band2 bits2-3=00; band4 bits6-7=00.
    Reflectance valid range -100..16000; negative reflectance excluded for bounded NDWI.
    """
    st=state_1km.astype(np.uint16); qc=qc_500m.astype(np.uint16)
    cloud=(st & 0b11)==0
    no_shadow=((st>>2)&1)==0
    no_cirrus=((st>>8)&0b11)==0
    no_internal_cloud=((st>>10)&1)==0
    no_snow=((st>>12)&1)==0
    no_adjacent_cloud=((st>>13)&1)==0
    band2_good=((qc>>2)&0b11)==0
    band4_good=((qc>>6)&0b11)==0
    refl_valid=(green_raw>=0)&(green_raw<=16000)&(nir_raw>=0)&(nir_raw<=16000)
    not_fill=(green_raw!=-28672)&(nir_raw!=-28672)
    return cloud&no_shadow&no_cirrus&no_internal_cloud&no_snow&no_adjacent_cloud&band2_good&band4_good&refl_valid&not_fill


def calculate_green_nir_ndwi(green_raw, nir_raw, valid_mask):
    """Green-NIR NDWI (McFeeters-type), not NIR-SWIR vegetation-moisture NDWI."""
    green=green_raw.astype(float)*0.0001; nir=nir_raw.astype(float)*0.0001
    den=green+nir
    ok=valid_mask & np.isfinite(den) & (np.abs(den)>1e-6)
    out=np.full(den.shape,np.nan,dtype=float)
    out[ok]=(green[ok]-nir[ok])/den[ok]
    # No clipping: any remaining out-of-range result is flagged as a QA/processing failure.
    out[(out < -1)|(out > 1)] = np.nan
    return out


def validate_and_rebuild_seasonal(seasonal_csv, background_grid_csv, output_csv):
    """Validate H3 keys/ranges, remove invalid values (never clip), and reindex to grid."""
    s=pd.read_csv(seasonal_csv); bg=pd.read_csv(background_grid_csv)
    required={"h3_cell","NDVI_t1","NDWI_t1","NDVI_t2","NDWI_t2"}
    if not required.issubset(s.columns): raise ValueError(f"Missing seasonal columns: {required-set(s.columns)}")
    if s.h3_cell.duplicated().any(): raise ValueError("Seasonal file has duplicate H3 cells")
    if bg.h3_cell.duplicated().any(): raise ValueError("Background grid has duplicate H3 cells")
    s=s.merge(bg[["h3_cell","lat","lng"]],on="h3_cell",how="left",suffixes=("","_grid"),validate="one_to_one")
    if s.lat.isna().any(): raise ValueError("Seasonal rows contain H3 cells absent from background grid")
    # Use canonical grid-centre coordinates, not previously stored coordinates.
    s["lat"]=s["lat_grid"]; s["lng"]=s["lng_grid"]
    s=s.drop(columns=["lat_grid","lng_grid"])
    for c in ["NDVI_t1","NDVI_t2"]:
        s.loc[~s[c].between(-1,1),c]=np.nan
    for c in ["NDWI_t1","NDWI_t2"]:
        s.loc[~s[c].between(-1,1),c]=np.nan
    before=len(s)
    s=s.dropna(subset=["NDVI_t1","NDWI_t1","NDVI_t2","NDWI_t2"]).copy()
    s.to_csv(output_csv,index=False)
    return {"rows_before":before,"rows_after":len(s),"rows_removed":before-len(s),"coverage_of_grid":len(s)/len(bg)}

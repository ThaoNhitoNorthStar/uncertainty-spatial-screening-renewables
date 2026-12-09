# Data Dictionary — IEDE Source Code Release 1.0.0

This dictionary describes fields read or expected by the released source modules. It does not assert that the corresponding source data are included or independently verified.

## 1. Workflow input files

| File | Required fields | Meaning / constraints |
|---|---|---|
| `background_env.csv` | `h3_cell`, `lat`, `lng` or `lon`, `country_code`, `bio_1`…`bio_19` | Prepared spatial background table. One row per H3 cell is expected after preparation. Coordinates are geographic WGS84 for extent filtering and spatial operations. |
| `seasonal_ndvi_ndwi_merged.csv` | `h3_cell`, `lat`, `lng` or `lon`, `NDVI_t1`, `NDWI_t1`, `NDVI_t2`, `NDWI_t2` | Prepared two-window seasonal index table. Index values are expected within [-1, 1]; invalid values are flagged/excluded by workflow logic, not clipped. `t1` and `t2` correspond to flood and dry windows only when the source table metadata confirms that mapping. |
| `mekong_giant_catfish_presence_env.csv` | `h3_cell`, `decimalLongitude`, `decimalLatitude`, `bio_1`…`bio_19`; optional `coordinateUncertaintyInMeters`, `countryCode` | Prepared presence-environment records for *Pangasianodon gigas*. |
| `eastern_sarus_crane_presence_env.csv` | Same core fields as above | Prepared presence-environment records for *Antigone antigone sharpii*. Taxonomic backbone harmonisation remains a separate verification requirement. |
| `asian_elephant_presence_env.csv` | Same core fields as above | Prepared presence-environment records for *Elephas maximus*. |
| `boundaries/clv_provinces.gpkg` | polygon geometry, CRS metadata, `country_code` | Province-level administrative polygons used for country assignment. Required layer schema and geometry validity must be checked by the data provider. |

## 2. Field definitions

| Field | Type | Definition |
|---|---|---|
| `h3_cell` | string | H3 cell identifier. The code uses resolution 7 in preprocessing; this is a design setting, not proof that a canonical study-wide grid was validated. |
| `lat`, `lon` / `lng` | float | Latitude and longitude in decimal degrees (WGS84). The workflow renames `lng` to `lon` when loading tables. |
| `decimalLatitude`, `decimalLongitude` | float | Occurrence coordinates as supplied in source occurrence exports, in decimal degrees. |
| `country_code` | string | Country assigned from the administrative boundary overlay; expected codes include `TH`, `LA`, `KH`, `VN`. |
| `countryCode` | string | Original source-reported country code, retained separately for mismatch auditing where available. |
| `bio_1`…`bio_19` | numeric | WorldClim bioclimatic predictor fields. Units differ by variable; preserve source metadata and scaling. |
| `NDVI_t1`, `NDWI_t1` | float | First seasonal-window vegetation/water indices, expected in [-1, 1]. |
| `NDVI_t2`, `NDWI_t2` | float | Second seasonal-window vegetation/water indices, expected in [-1, 1]. |
| `coordinateUncertaintyInMeters` | numeric | Source-reported positional uncertainty in metres; missing values remain missing. |
| `occurrenceID` | string | Source occurrence identifier, used for duplicate-ID review when present. |
| `raw_records_in_cell` | integer | Number of occurrence rows aggregated to an H3 cell; not population abundance. |

## 3. Output fields (selected)

| Output field | Meaning |
|---|---|
| `*_suitability` | Model score from the fitted workflow; not confirmed habitat or species presence. |
| `MESS` | Multivariate environmental similarity surface diagnostic; negative values indicate at least one predictor outside the calibration range. |
| `environmentally_novel` | Boolean flag derived from `MESS < 0`. |
| `dominant_state_t1`, `dominant_state_t2` | Dominant fuzzy membership state labels for the two supplied windows. State numbers are arbitrary cluster identifiers, not ecological classes. |
| `dominant_state_changed` | Whether the dominant membership label differs between windows. |
| `membership_shift_l1` | Half the L1 distance between membership vectors for the two windows. |
| `entropy_t1`, `entropy_t2` | Entropy of fuzzy memberships for each window. |
| `score_class` | Relative Jenks class label; descriptive statistical partition only, not an ecological/legal threshold. |

## 4. Data handling rules

- No raw biodiversity, boundary, WorldClim or MODIS data are distributed in this release.
- Do not infer absence from missing occurrence records.
- Do not interpret occurrence-row counts as abundance or population size.
- Do not clip invalid NDVI/NDWI values to [-1, 1]; investigate scaling and QA provenance first.
- Keep raw source exports immutable and record provenance, retrieval date, licence and checksums separately.

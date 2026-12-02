"""Mekong Delta 13-province GeoJSON, login background SVG, and LPA deficit helpers (R1, R6, R8)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pandas as pd
from shapely import make_valid, voronoi_polygons
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.analytics.recommendations import get_agricultural_recommendation
from drought_prediction.data.forecasts import PROJECT_ROOT, load_forecasts
from drought_prediction.data.provinces import STANDARD_PROVINCES, normalize_province

VN_PROVINCES_GEOJSON_PATH = (
    PROJECT_ROOT / "data/silver/boundaries/mekong_delta_provinces_vn.geojson"
)
VN_CONTEXT_GEOJSON_PATH = (
    PROJECT_ROOT / "data/silver/boundaries/southern_vietnam_context.geojson"
)
BOUNDARY_GEOJSON_PATH = PROJECT_ROOT / "data/silver/boundaries/mekong_delta_boundary.geojson"
GOLD_FEATURES_PATH = PROJECT_ROOT / "data/gold/features/gold_drought_features.parquet"

_SEVERITY_CODE_MAP: dict[str, int] = {
    "Hạn nặng đến cực đoan": 0,
    "Hạn vừa": 1,
    "Hạn nhẹ": 2,
    "Bình thường": 3,
}


def _extract_feature_province(feature: dict[str, Any]) -> str | None:
    props = feature.get("properties") or {}
    for key in ("province", "NAME_1", "VARNAME_1", "name", "Ten_Tinh"):
        val = props.get(key)
        if val:
            norm = normalize_province(str(val))
            if norm is not None:
                return norm
    return None


def _partition_delta_into_13_provinces(
    raw_geojson: dict[str, Any],
    forecasts_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Partition a dissolved Mekong Delta GeoJSON into 13 canonical province polygons.

    Uses Voronoi tessellation of the 326 province-labeled grid points from the forecast
    dataset, clipped strictly to the real Mekong Delta coastline polygon from
    ``mekong_delta_boundary.geojson``.
    """
    features = raw_geojson.get("features") or []
    geoms = [make_valid(shape(f["geometry"])) for f in features if f.get("geometry")]
    if not geoms:
        return {"type": "FeatureCollection", "features": []}

    delta_boundary = make_valid(unary_union(geoms))

    df = forecasts_df if forecasts_df is not None else load_forecasts()
    pts = df[["lat_r", "lon_r", "province"]].dropna().drop_duplicates()
    if pts.empty:
        return {"type": "FeatureCollection", "features": []}

    envelope = delta_boundary.envelope.buffer(0.6)
    multipoint = MultiPoint([(float(r.lon_r), float(r.lat_r)) for r in pts.itertuples()])
    v_polys = list(voronoi_polygons(multipoint, extend_to=envelope).geoms)
    pt_records = [
        (Point(float(r.lon_r), float(r.lat_r)), normalize_province(r.province))
        for r in pts.itertuples()
    ]

    by_province: dict[str, list[Any]] = {prov: [] for prov in STANDARD_PROVINCES}
    for vpoly in v_polys:
        for pt, prov in pt_records:
            if prov is not None and vpoly.contains(pt):
                by_province[prov].append(vpoly)
                break

    out_features: list[dict[str, Any]] = []
    for prov in STANDARD_PROVINCES:
        cells = by_province.get(prov) or []
        if not cells:
            continue
        clipped = make_valid(unary_union(cells)).intersection(delta_boundary)
        if clipped.is_empty:
            continue
        simplified = clipped.simplify(0.003, preserve_topology=True)
        if simplified.is_empty:
            simplified = clipped
        out_features.append(
            {
                "type": "Feature",
                "id": prov,
                "properties": {"province": prov},
                "geometry": mapping(simplified),
            }
        )

    return {"type": "FeatureCollection", "features": out_features}


def load_mekong_geojson(
    geojson_path: str | Path | None = None,
    *,
    forecasts_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load a normalized 13-province GeoJSON FeatureCollection for the Mekong Delta.

    Prefers the smooth 13-province Vietnam administrative boundary file
    (``mekong_delta_provinces_vn.geojson``) and falls back to partitioning
    ``mekong_delta_boundary.geojson`` when unavailable.
    """
    if geojson_path is not None:
        path = Path(geojson_path)
    elif VN_PROVINCES_GEOJSON_PATH.is_file():
        path = VN_PROVINCES_GEOJSON_PATH
    else:
        path = BOUNDARY_GEOJSON_PATH

    if not path.is_file():
        raise FileNotFoundError(f"Mekong Delta boundary GeoJSON not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    features = raw.get("features") or []
    normalized_features: list[dict[str, Any]] = []
    seen_provinces: set[str] = set()

    for feat in features:
        prov = _extract_feature_province(feat)
        if prov is not None and feat.get("geometry"):
            seen_provinces.add(prov)
            props = dict(feat.get("properties") or {})
            props["province"] = prov
            normalized_features.append(
                {
                    "type": "Feature",
                    "id": prov,
                    "properties": props,
                    "geometry": feat["geometry"],
                }
            )

    if len(seen_provinces) >= len(STANDARD_PROVINCES):
        grouped: dict[str, list[Any]] = {p: [] for p in STANDARD_PROVINCES}
        for feat in normalized_features:
            prov = feat["properties"]["province"]
            grouped[prov].append(make_valid(shape(feat["geometry"])))
        canonical_features = []
        for prov in STANDARD_PROVINCES:
            if not grouped[prov]:
                continue
            geom = unary_union(grouped[prov]).simplify(0.002, preserve_topology=True)
            rp = geom.representative_point()
            canonical_features.append(
                {
                    "type": "Feature",
                    "id": prov,
                    "properties": {
                        "province": prov,
                        "label_lat": round(rp.y, 4),
                        "label_lon": round(rp.x, 4),
                        "source": "Ranh giới hành chính Việt Nam",
                    },
                    "geometry": mapping(geom),
                }
            )
        return {"type": "FeatureCollection", "features": canonical_features}

    return _partition_delta_into_13_provinces(raw, forecasts_df=forecasts_df)


def load_southern_vietnam_context_geojson(
    geojson_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load surrounding Southern Vietnam provinces for clean Vietnamese map context."""
    path = Path(geojson_path) if geojson_path is not None else VN_CONTEXT_GEOJSON_PATH
    if not path.is_file():
        return {"type": "FeatureCollection", "features": []}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("type") == "FeatureCollection":
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"type": "FeatureCollection", "features": []}


def _iter_exterior_rings(geom: Any) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    if isinstance(geom, Polygon):
        rings.append(list(geom.exterior.coords))
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            if poly.area >= 0.0004:
                rings.append(list(poly.exterior.coords))
        if not rings and geom.geoms:
            largest = max(geom.geoms, key=lambda p: p.area)
            rings.append(list(largest.exterior.coords))
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            rings.extend(_iter_exterior_rings(sub))
    return rings


def generate_mekong_svg(
    geojson_path: str | Path | None = None,
    *,
    forecasts_df: pd.DataFrame | None = None,
    width: int = 1200,
    height: int = 900,
) -> str | None:
    """Render a soft-gradient blurred SVG silhouette of all 13 Mekong Delta provinces.

    Returns ``None`` cleanly (never raises) if the GeoJSON file is missing or invalid so
    the login view can fall back to a pure CSS gradient background.
    """
    try:
        geojson = load_mekong_geojson(geojson_path=geojson_path, forecasts_df=forecasts_df)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return None

    features = geojson.get("features") or []
    if not features:
        return None

    geoms_by_prov: list[tuple[str, Any]] = []
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")

    for feat in features:
        prov = str(feat.get("properties", {}).get("province") or feat.get("id") or "")
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        bx0, by0, bx1, by1 = geom.bounds
        min_x = min(min_x, bx0)
        min_y = min(min_y, by0)
        max_x = max(max_x, bx1)
        max_y = max(max_y, by1)
        geoms_by_prov.append((prov, geom))

    if not geoms_by_prov or max_x <= min_x or max_y <= min_y:
        return None

    pad = 48.0
    span_x = max_x - min_x
    span_y = max_y - min_y
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    offset_x = (width - span_x * scale) / 2.0
    offset_y = (height - span_y * scale) / 2.0

    def _project(lon: float, lat: float) -> tuple[float, float]:
        x = offset_x + (lon - min_x) * scale
        y = offset_y + (max_y - lat) * scale
        return x, y

    fills = (
        "url(#dlGradA)",
        "url(#dlGradB)",
        "url(#dlGradC)",
    )
    path_elements: list[str] = []
    for idx, (prov, geom) in enumerate(geoms_by_prov):
        rings = _iter_exterior_rings(geom)
        d_parts: list[str] = []
        for ring in rings:
            if len(ring) < 3:
                continue
            pts_str = [f"{_project(lon, lat)[0]:.1f},{_project(lon, lat)[1]:.1f}" for lon, lat in ring]
            d_parts.append("M " + " L ".join(pts_str) + " Z")
        if not d_parts:
            continue
        safe_prov = prov.replace('"', "&quot;")
        fill = fills[idx % len(fills)]
        path_elements.append(
            f'    <path data-province="{safe_prov}" d="{" ".join(d_parts)}" '
            f'fill="{fill}" fill-opacity="0.48" stroke="#ffffff" '
            f'stroke-width="2.2" stroke-opacity="0.72" />'
        )

    if not path_elements:
        return None

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="xMidYMid slice">\n'
        "  <defs>\n"
        '    <linearGradient id="dlBg" x1="0%" y1="0%" x2="100%" y2="100%">\n'
        '      <stop offset="0%" stop-color="#ecfdf5" />\n'
        '      <stop offset="50%" stop-color="#e0f2fe" />\n'
        '      <stop offset="100%" stop-color="#f0fdf4" />\n'
        "    </linearGradient>\n"
        '    <linearGradient id="dlGradA" x1="0%" y1="0%" x2="100%" y2="100%">\n'
        '      <stop offset="0%" stop-color="#4ade80" />\n'
        '      <stop offset="100%" stop-color="#38bdf8" />\n'
        "    </linearGradient>\n"
        '    <linearGradient id="dlGradB" x1="0%" y1="100%" x2="100%" y2="0%">\n'
        '      <stop offset="0%" stop-color="#22c55e" />\n'
        '      <stop offset="100%" stop-color="#0ea5e9" />\n'
        "    </linearGradient>\n"
        '    <linearGradient id="dlGradC" x1="100%" y1="0%" x2="0%" y2="100%">\n'
        '      <stop offset="0%" stop-color="#34d399" />\n'
        '      <stop offset="100%" stop-color="#0284c7" />\n'
        "    </linearGradient>\n"
        '    <filter id="dlSoftBlur" x="-10%" y="-10%" width="120%" height="120%">\n'
        '      <feGaussianBlur stdDeviation="2.4" />\n'
        "    </filter>\n"
        "  </defs>\n"
        f'  <rect width="{width}" height="{height}" fill="url(#dlBg)" />\n'
        '  <g filter="url(#dlSoftBlur)">\n'
        + "\n".join(path_elements)
        + "\n  </g>\n"
        "</svg>"
    )
    return svg


def svg_to_data_uri(svg_markup: str | None) -> str | None:
    """Encode an SVG string as a base64 data URI suitable for CSS ``background-image``."""
    if not svg_markup:
        return None
    b64 = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def load_monthly_lpa_deficit_table(
    parquet_path: str | Path | None = None,
    *,
    forecasts_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute monthly precipitation % anomaly vs long-term average (LPA) per province.

    Returns a DataFrame with columns ``['year_month', 'province', 'precip_mm',
    'lpa_precip_mm', 'lpa_deficit_pct']``. Returns an empty DataFrame if source files
    are unavailable.
    """
    empty_cols = ["year_month", "province", "precip_mm", "lpa_precip_mm", "lpa_deficit_pct"]
    pq_path = Path(parquet_path) if parquet_path is not None else GOLD_FEATURES_PATH
    if not pq_path.is_file():
        return pd.DataFrame(columns=empty_cols)

    try:
        pq = pd.read_parquet(
            pq_path,
            columns=["valid_time", "latitude", "longitude", "precip_monthly_mm"],
        )
        fc = forecasts_df if forecasts_df is not None else load_forecasts()
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return pd.DataFrame(columns=empty_cols)

    if pq.empty or fc.empty:
        return pd.DataFrame(columns=empty_cols)

    cell_map = fc[["lat_r", "lon_r", "province"]].dropna().drop_duplicates()
    pq = pq.copy()
    pq["lat_r"] = pd.to_numeric(pq["latitude"], errors="coerce").round(1)
    pq["lon_r"] = pd.to_numeric(pq["longitude"], errors="coerce").round(1)
    merged = pq.merge(cell_map, on=["lat_r", "lon_r"], how="inner")
    if merged.empty:
        return pd.DataFrame(columns=empty_cols)

    vt = pd.to_datetime(merged["valid_time"], errors="coerce")
    merged["year_month"] = vt.dt.strftime("%Y-%m")
    merged["cal_month"] = vt.dt.month
    merged["precip_monthly_mm"] = pd.to_numeric(merged["precip_monthly_mm"], errors="coerce")
    merged = merged.dropna(subset=["year_month", "cal_month", "province", "precip_monthly_mm"])

    prov_month = (
        merged.groupby(["year_month", "cal_month", "province"], as_index=False)["precip_monthly_mm"]
        .mean()
        .rename(columns={"precip_monthly_mm": "precip_mm"})
    )
    lpa = (
        prov_month.groupby(["province", "cal_month"], as_index=False)["precip_mm"]
        .mean()
        .rename(columns={"precip_mm": "lpa_precip_mm"})
    )
    out = prov_month.merge(lpa, on=["province", "cal_month"], how="left")
    out["lpa_deficit_pct"] = (
        (out["precip_mm"] - out["lpa_precip_mm"]) / out["lpa_precip_mm"].replace(0, pd.NA) * 100.0
    ).astype(float)
    return out[empty_cols].sort_values(["year_month", "province"]).reset_index(drop=True)


def build_choropleth_province_df(
    df_month: pd.DataFrame,
    *,
    model: str = "weighted_ensemble",
    lpa_df: pd.DataFrame | None = None,
    year_month: str | None = None,
) -> pd.DataFrame:
    """Build a 13-province DataFrame for choropleth mapping and Top-5 risk cards."""
    cols = [
        "province",
        "spei3",
        "severity",
        "severity_code",
        "lpa_deficit_pct",
        "lpa_label",
        "grid_points",
        "recommendation",
        "short_recommendation",
    ]
    if df_month is None or df_month.empty or model not in df_month.columns:
        return pd.DataFrame(columns=cols)

    valid = df_month.dropna(subset=["province", model]).copy()
    if valid.empty:
        return pd.DataFrame(columns=cols)

    lpa_map: dict[str, float] = {}
    if lpa_df is not None and not lpa_df.empty:
        sub_lpa = lpa_df
        if year_month is not None:
            sub_lpa = lpa_df[lpa_df["year_month"] == year_month]
        if not sub_lpa.empty:
            lpa_map = (
                sub_lpa.groupby("province")["lpa_deficit_pct"]
                .mean()
                .dropna()
                .to_dict()
            )

    rows: list[dict[str, Any]] = []
    for prov, grp in valid.groupby("province", sort=True):
        mean_spei = float(grp[model].mean())
        severity, _ = classify_spei3(mean_spei)
        rec = get_agricultural_recommendation(severity, prov)
        short_rec = rec.split(".")[0].strip()
        if len(short_rec) > 105:
            short_rec = short_rec[:102].rstrip() + "..."
        lpa_val = lpa_map.get(prov)
        lpa_lbl = f"{lpa_val:+.1f}%" if lpa_val is not None and pd.notna(lpa_val) else "N/A"
        grid_n = (
            int(grp[["lat_r", "lon_r"]].drop_duplicates().shape[0])
            if {"lat_r", "lon_r"}.issubset(grp.columns)
            else len(grp)
        )
        rows.append(
            {
                "province": prov,
                "spei3": round(mean_spei, 3),
                "severity": severity,
                "severity_code": _SEVERITY_CODE_MAP.get(severity, 3),
                "lpa_deficit_pct": round(float(lpa_val), 1) if lpa_val is not None and pd.notna(lpa_val) else None,
                "lpa_label": lpa_lbl,
                "grid_points": grid_n,
                "recommendation": rec,
                "short_recommendation": short_rec,
            }
        )

    return pd.DataFrame(rows).sort_values("spei3", ascending=True).reset_index(drop=True)


def select_top5_risk_provinces(
    province_df: pd.DataFrame,
    *,
    limit: int = 5,
) -> pd.DataFrame:
    """Return up to ``limit`` unique provinces sorted ascending by SPEI-3 (highest risk first).

    Deduplicates provinces (keeping the lowest SPEI-3 entry if duplicates exist) and
    adds a 1-based ``rank`` column.
    """
    if province_df is None or province_df.empty or "province" not in province_df.columns:
        return pd.DataFrame(columns=["rank", "province", "spei3", "severity"])

    work = province_df.copy()
    spei_col = "spei3" if "spei3" in work.columns else "SPEI-3 TB"
    if spei_col not in work.columns:
        return pd.DataFrame(columns=["rank", "province", "spei3", "severity"])

    work["_norm_prov"] = work["province"].map(lambda p: normalize_province(p) or str(p))
    work["_spei_num"] = pd.to_numeric(work[spei_col], errors="coerce")
    work = work.dropna(subset=["_norm_prov", "_spei_num"])
    if work.empty:
        return pd.DataFrame(columns=["rank", "province", "spei3", "severity"])

    work = work.sort_values(["_spei_num", "_norm_prov"], ascending=[True, True], kind="mergesort")
    dedup = work.drop_duplicates(subset=["_norm_prov"], keep="first").head(max(1, int(limit))).copy()
    dedup["province"] = dedup["_norm_prov"]
    dedup = dedup.drop(columns=["_norm_prov", "_spei_num"]).reset_index(drop=True)
    dedup.insert(0, "rank", range(1, len(dedup) + 1))
    return dedup

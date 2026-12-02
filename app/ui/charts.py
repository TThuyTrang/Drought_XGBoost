"""Shared Plotly chart builders with unified DroughtLens design tokens (Steps A, D, E)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.ui.theme import MODEL_PALETTE, SEVERITY_COLORS, TOKENS
from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.data.forecasts import MODEL_LABELS, SEVERITY_ORDER

_PLOTLY_FONT = {"family": TOKENS["font_family"], "color": TOKENS["text_primary"], "size": 12}
_GRID_COLOR = "rgba(15, 23, 42, 0.08)"


def resolve_vietnam_map_style() -> tuple[str, str]:
    """Resolve Vietnamese basemap style without ever falling back to foreign OSM tiles.

    Priority:
    1. ``VIETMAP_API_KEY`` -> VietMap Light vector style (Việt Nam).
    2. ``GOONG_API_KEY`` -> Goong Maps vector style (Việt Nam).
    3. Default offline Vietnamese administrative vector map (``white-bg`` + VN GeoJSON).
    """
    vietmap_key = (os.environ.get("VIETMAP_API_KEY") or "").strip()
    if vietmap_key:
        return (
            f"https://maps.vietmap.vn/maps/styles/lm/style.json?apikey={vietmap_key}",
            "VietMap (Việt Nam)",
        )
    goong_key = (os.environ.get("GOONG_API_KEY") or "").strip()
    if goong_key:
        return (
            f"https://tiles.goong.io/assets/goong_map_web.json?api_key={goong_key}",
            "Goong Maps (Việt Nam)",
        )
    return "white-bg", "Ranh giới hành chính Việt Nam"


def _apply_clean_layout(fig: go.Figure, *, height: int = 400, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.55)",
        font=_PLOTLY_FONT,
        title_font={"family": TOKENS["font_family"], "size": 15, "color": TOKENS["text_primary"]},
        height=height,
        margin=margin or {"l": 44, "r": 22, "t": 62, "b": 42},
        xaxis={
            "gridcolor": _GRID_COLOR,
            "zerolinecolor": "rgba(15, 23, 42, 0.14)",
            "linecolor": "rgba(15, 23, 42, 0.12)",
        },
        yaxis={
            "gridcolor": _GRID_COLOR,
            "zerolinecolor": "rgba(15, 23, 42, 0.14)",
            "linecolor": "rgba(15, 23, 42, 0.12)",
        },
    )
    return fig


def _empty_figure(message: str, *, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": TOKENS["text_muted"], "family": TOKENS["font_family"]},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.4)",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=height,
        margin={"l": 20, "r": 20, "t": 36, "b": 20},
    )
    return fig


def build_choropleth_map(
    province_df: pd.DataFrame,
    geojson: dict,
    *,
    context_geojson: dict[str, Any] | None = None,
    title: str = "",
    height: int = 500,
    show_colorbar: bool = False,
) -> go.Figure:
    """Build a 13-province polygon-filled choropleth using Vietnamese map sources.

    - Uses ``VIETMAP_API_KEY`` (VietMap) or ``GOONG_API_KEY`` (Goong) when configured.
    - Otherwise renders a clean 100% Vietnamese vector map (``white-bg`` + surrounding
      Southern Vietnam context + smooth 13 Mekong Delta administrative polygons +
      Vietnamese province labels).
    """
    if province_df is None or province_df.empty or not geojson or not geojson.get("features"):
        return _empty_figure("Không có dữ liệu ranh giới tỉnh để hiển thị bản đồ choropleth.", height=height)

    map_style, source_label = resolve_vietnam_map_style()
    is_offline_vn = map_style == "white-bg"

    discrete_scale = [
        [0.00, SEVERITY_COLORS["Hạn nặng đến cực đoan"]],
        [0.25, SEVERITY_COLORS["Hạn nặng đến cực đoan"]],
        [0.25, SEVERITY_COLORS["Hạn vừa"]],
        [0.50, SEVERITY_COLORS["Hạn vừa"]],
        [0.50, SEVERITY_COLORS["Hạn nhẹ"]],
        [0.75, SEVERITY_COLORS["Hạn nhẹ"]],
        [0.75, SEVERITY_COLORS["Bình thường"]],
        [1.00, SEVERITY_COLORS["Bình thường"]],
    ]

    customdata = list(
        zip(
            province_df["province"],
            province_df["spei3"],
            province_df["severity"],
            province_df["lpa_label"],
        )
    )

    fig = go.Figure(
        go.Choroplethmap(
            geojson=geojson,
            locations=province_df["province"],
            featureidkey="properties.province",
            z=province_df["severity_code"],
            zmin=0,
            zmax=3,
            colorscale=discrete_scale,
            marker_opacity=0.88 if is_offline_vn else 0.78,
            marker_line_width=1.6,
            marker_line_color="#FFFFFF",
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "SPEI-3: <b>%{customdata[1]:.2f}</b><br>"
                "Mức hạn: <b>%{customdata[2]}</b><br>"
                "Lệch mưa so với LPA: <b>%{customdata[3]}</b>"
                "<extra></extra>"
            ),
            showscale=show_colorbar,
            colorbar={
                "title": {"text": "Mức hạn", "font": {"size": 11}},
                "tickvals": [0.375, 1.125, 1.875, 2.625],
                "ticktext": ["Hạn nặng", "Hạn vừa", "Hạn nhẹ", "Bình thường"],
                "thickness": 12,
                "len": 0.58,
                "bgcolor": "rgba(255,255,255,0.88)",
                "bordercolor": "rgba(15,23,42,0.08)",
                "borderwidth": 1,
                "x": 0.99,
                "xanchor": "right",
            },
        )
    )

    # Overlay crisp Vietnamese province labels at each province's representative point
    label_lats: list[float] = []
    label_lons: list[float] = []
    label_texts: list[str] = []
    shown_provs = set(province_df["province"].tolist())
    for feat in geojson.get("features", []):
        props = feat.get("properties") or {}
        prov = props.get("province")
        if prov in shown_provs and props.get("label_lat") is not None and props.get("label_lon") is not None:
            label_lats.append(float(props["label_lat"]))
            label_lons.append(float(props["label_lon"]))
            label_texts.append(str(prov))

    if label_lats:
        fig.add_trace(
            go.Scattermap(
                lat=label_lats,
                lon=label_lons,
                mode="text",
                text=label_texts,
                textfont={
                    "size": 11,
                    "color": "#0F172A",
                    "family": TOKENS["font_family"],
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

    map_layers: list[dict[str, Any]] = []
    if is_offline_vn:
        # Soft Vietnamese coastal sea backdrop polygon
        sea_geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [100.0, 6.0],
                                [111.0, 6.0],
                                [111.0, 14.0],
                                [100.0, 14.0],
                                [100.0, 6.0],
                            ]
                        ],
                    },
                    "properties": {},
                }
            ],
        }
        map_layers.append(
            {
                "sourcetype": "geojson",
                "source": sea_geojson,
                "type": "fill",
                "color": "#E0F2FE",
                "below": "traces",
            }
        )
        if context_geojson and context_geojson.get("features"):
            map_layers.append(
                {
                    "sourcetype": "geojson",
                    "source": context_geojson,
                    "type": "fill",
                    "color": "#F1F5F9",
                    "below": "traces",
                }
            )
            map_layers.append(
                {
                    "sourcetype": "geojson",
                    "source": context_geojson,
                    "type": "line",
                    "color": "#CBD5E1",
                    "line": {"width": 1},
                    "below": "traces",
                }
            )

    map_cfg: dict[str, Any] = {
        "style": map_style,
        "center": {"lat": 9.82, "lon": 105.55},
        "zoom": 7.05,
    }
    if map_layers:
        map_cfg["layers"] = map_layers

    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": _PLOTLY_FONT,
        "map": map_cfg,
        "height": height,
        "margin": {"l": 4, "r": 4, "t": 38 if title else 8, "b": 24},
        "annotations": [
            {
                "text": f"Nguồn bản đồ: {source_label}",
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": -0.04,
                "showarrow": False,
                "font": {"size": 10.5, "color": TOKENS["text_muted"], "family": TOKENS["font_family"]},
            }
        ],
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"family": TOKENS["font_family"], "size": 14, "color": TOKENS["text_primary"]},
            "x": 0.01,
        }
    fig.update_layout(**layout_kwargs)
    return fig


def build_accuracy_gauge(accuracy: float | None, *, title: str = "Field Accuracy") -> go.Figure:
    """Build a crisp transparent radial gauge for Field Accuracy (0–100%)."""
    if accuracy is None:
        return _empty_figure("Chưa đủ dữ liệu để vẽ đồng hồ Field Accuracy.", height=240)

    pct = round(float(accuracy) * 100.0, 1)
    bar_color = (
        SEVERITY_COLORS["Bình thường"]
        if pct >= 70.0
        else (SEVERITY_COLORS["Hạn nhẹ"] if pct >= 45.0 else SEVERITY_COLORS["Hạn nặng đến cực đoan"])
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 30, "family": TOKENS["font_family"], "color": TOKENS["text_primary"]}},
            title={"text": title, "font": {"size": 13, "color": TOKENS["text_muted"], "family": TOKENS["font_family"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CBD5E1"},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(255,255,255,0.65)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 45], "color": "rgba(220, 38, 38, 0.12)"},
                    {"range": [45, 70], "color": "rgba(234, 179, 8, 0.16)"},
                    {"range": [70, 100], "color": "rgba(22, 163, 74, 0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=_PLOTLY_FONT,
        height=230,
        margin={"l": 18, "r": 18, "t": 40, "b": 10},
    )
    return fig


def build_timeseries_chart(
    df: pd.DataFrame,
    model_col: str = "weighted_ensemble",
    scope_label: str = "ĐBSCL",
) -> go.Figure:
    """Build monthly mean SPEI-3 time series chart with thresholds and optional 95% PI."""
    if df is None or df.empty or model_col not in df.columns:
        return _empty_figure("Không có dữ liệu chuỗi thời gian cho bộ lọc hiện tại.")

    agg_cols: dict[str, str] = {model_col: "mean"}
    if "actual_spei_3m" in df.columns and df["actual_spei_3m"].notna().any():
        agg_cols["actual_spei_3m"] = "mean"
    has_pi = (
        model_col == "weighted_ensemble"
        and "weighted_ensemble_pi95_lower" in df.columns
        and "weighted_ensemble_pi95_upper" in df.columns
        and df["weighted_ensemble_pi95_lower"].notna().any()
    )
    if has_pi:
        agg_cols["weighted_ensemble_pi95_lower"] = "mean"
        agg_cols["weighted_ensemble_pi95_upper"] = "mean"

    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(agg_cols)
        .sort_values("year_month")
    )
    if monthly.empty:
        return _empty_figure("Không có dữ liệu chuỗi thời gian cho bộ lọc hiện tại.")

    fig = go.Figure()

    if has_pi:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["weighted_ensemble_pi95_upper"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["weighted_ensemble_pi95_lower"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(2, 132, 199, 0.14)",
                name="Khoảng tin cậy 95%",
                hoverinfo="skip",
            )
        )

    model_label = MODEL_LABELS.get(model_col, model_col)
    fig.add_trace(
        go.Scatter(
            x=monthly["year_month"],
            y=monthly[model_col],
            mode="lines+markers",
            name=f"Dự báo ({model_label})",
            line={"color": TOKENS["primary_blue"], "width": 2.8},
            marker={"size": 5, "color": TOKENS["primary_green"]},
            hovertemplate="Tháng %{x}<br>SPEI-3 dự báo: %{y:.3f}<extra></extra>",
        )
    )

    if "actual_spei_3m" in monthly.columns:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["actual_spei_3m"],
                mode="lines",
                name="Thực tế (SPEI-3)",
                line={"color": "#334155", "width": 2, "dash": "dash"},
                hovertemplate="Tháng %{x}<br>SPEI-3 thực tế: %{y:.3f}<extra></extra>",
            )
        )

    for level, label, color in (
        (-0.5, "Hạn nhẹ (-0.5)", SEVERITY_COLORS["Hạn nhẹ"]),
        (-1.0, "Hạn vừa (-1.0)", SEVERITY_COLORS["Hạn vừa"]),
        (-1.5, "Hạn nặng (-1.5)", SEVERITY_COLORS["Hạn nặng đến cực đoan"]),
    ):
        fig.add_hline(
            y=level,
            line_dash="dot",
            line_color=color,
            annotation_text=label,
            annotation_position="bottom right",
            annotation_font={"color": color, "size": 10},
            annotation_bgcolor="rgba(255,255,255,0.78)",
        )

    fig.update_layout(
        xaxis_title="Tháng (YYYY-MM)",
        yaxis_title="Chỉ số SPEI-3",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return _apply_clean_layout(fig, height=400, margin={"l": 46, "r": 18, "t": 16, "b": 86})


def build_grid_map(
    df_month: pd.DataFrame,
    model_col: str = "weighted_ensemble",
    title: str = "Bản đồ điểm lưới SPEI-3 ĐBSCL",
    *,
    geojson: dict[str, Any] | None = None,
    context_geojson: dict[str, Any] | None = None,
) -> go.Figure:
    """Build interactive Scattermap of grid-cell SPEI-3 values on Vietnamese map sources."""
    if df_month is None or df_month.empty or model_col not in df_month.columns:
        return _empty_figure("Không có điểm lưới để hiển thị trên bản đồ.")

    plot_df = df_month.dropna(subset=["lat_r", "lon_r", model_col]).copy()
    if plot_df.empty:
        return _empty_figure("Không có điểm lưới hợp lệ để hiển thị trên bản đồ.")

    classified = plot_df[model_col].apply(classify_spei3)
    plot_df["_severity"] = [c[0] for c in classified]

    fig = go.Figure()
    for severity in SEVERITY_ORDER:
        sub = plot_df[plot_df["_severity"] == severity]
        if sub.empty:
            continue
        customdata = list(
            zip(
                sub["province"].fillna("Chưa xác định"),
                sub["year_month"].fillna(""),
                sub[model_col].round(3),
                sub["_severity"],
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=sub["lat_r"],
                lon=sub["lon_r"],
                mode="markers",
                name=f"{severity} ({len(sub)})",
                marker={"size": 11, "color": SEVERITY_COLORS[severity], "opacity": 0.9},
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Tháng: %{customdata[1]}<br>"
                    "SPEI-3: %{customdata[2]:.3f}<br>"
                    "Cấp độ: %{customdata[3]}<br>"
                    "Tọa độ: (%{lat:.1f}, %{lon:.1f})<extra></extra>"
                ),
            )
        )

    map_style, source_label = resolve_vietnam_map_style()
    map_layers: list[dict[str, Any]] = []
    if map_style == "white-bg":
        map_layers.append(
            {
                "sourcetype": "geojson",
                "source": {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [
                                    [
                                        [100.0, 6.0],
                                        [111.0, 6.0],
                                        [111.0, 14.0],
                                        [100.0, 14.0],
                                        [100.0, 6.0],
                                    ]
                                ],
                            },
                            "properties": {},
                        }
                    ],
                },
                "type": "fill",
                "color": "#E0F2FE",
                "below": "traces",
            }
        )
        if context_geojson and context_geojson.get("features"):
            map_layers.append(
                {
                    "sourcetype": "geojson",
                    "source": context_geojson,
                    "type": "fill",
                    "color": "#F1F5F9",
                    "below": "traces",
                }
            )
        if geojson and geojson.get("features"):
            map_layers.append(
                {
                    "sourcetype": "geojson",
                    "source": geojson,
                    "type": "fill",
                    "color": "#FFFFFF",
                    "below": "traces",
                }
            )
            map_layers.append(
                {
                    "sourcetype": "geojson",
                    "source": geojson,
                    "type": "line",
                    "color": "#94A3B8",
                    "line": {"width": 1.2},
                    "below": "traces",
                }
            )

    center_lat = float(plot_df["lat_r"].mean())
    center_lon = float(plot_df["lon_r"].mean())
    map_cfg: dict[str, Any] = {
        "style": map_style,
        "center": {"lat": center_lat, "lon": center_lon},
        "zoom": 7.05,
    }
    if map_layers:
        map_cfg["layers"] = map_layers

    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        font=_PLOTLY_FONT,
        map=map_cfg,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
        height=500,
        margin={"l": 6, "r": 6, "t": 54, "b": 24},
        annotations=[
            {
                "text": f"Nguồn bản đồ: {source_label}",
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": -0.04,
                "showarrow": False,
                "font": {"size": 10.5, "color": TOKENS["text_muted"], "family": TOKENS["font_family"]},
            }
        ],
    )
    return fig


def build_severity_distribution_chart(
    df: pd.DataFrame,
    model_col: str = "weighted_ensemble",
) -> go.Figure:
    """Build horizontal bar chart of grid-month observations by drought severity level."""
    if df is None or df.empty or model_col not in df.columns:
        return _empty_figure("Không có dữ liệu phân bố cấp độ hạn.")

    values = pd.to_numeric(df[model_col], errors="coerce").dropna()
    if values.empty:
        return _empty_figure("Không có dữ liệu phân bố cấp độ hạn.")

    severities = pd.Series([classify_spei3(v)[0] for v in values])
    counts = severities.value_counts()
    total = int(len(severities))

    labels = list(reversed(SEVERITY_ORDER))
    x_vals = [int(counts.get(lbl, 0)) for lbl in labels]
    pct_text = [f"{v:,} ({(v / total * 100):.1f}%)" for v in x_vals]
    colors = [SEVERITY_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=x_vals,
            orientation="h",
            marker_color=colors,
            marker_line_width=0,
            text=pct_text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Số quan sát: %{x:,}<extra></extra>",
        )
    )
    max_x = max(x_vals) if x_vals else 1
    fig.update_layout(
        xaxis_title="Số quan sát (ô lưới × tháng)",
        yaxis_title="",
        xaxis={"range": [0, max_x * 1.48]},
    )
    return _apply_clean_layout(fig, height=400, margin={"l": 16, "r": 32, "t": 16, "b": 48})


def build_province_bar_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart ranking provinces by mean SPEI-3."""
    if summary_df is None or summary_df.empty:
        return _empty_figure("Không có dữ liệu xếp hạng tỉnh.")

    plot_df = summary_df.sort_values("SPEI-3 TB", ascending=True)
    bar_colors = [
        SEVERITY_COLORS.get(sev, SEVERITY_COLORS["Không có dữ liệu"])
        for sev in plot_df["Mức độ hạn"]
    ]
    fig = go.Figure(
        go.Bar(
            x=plot_df["SPEI-3 TB"],
            y=plot_df["Tỉnh"],
            orientation="h",
            marker_color=bar_colors,
            text=plot_df["SPEI-3 TB"].map(lambda v: f"{v:.2f}"),
            textposition="outside",
            customdata=plot_df["Mức độ hạn"],
            hovertemplate="<b>%{y}</b><br>SPEI-3 TB: %{x:.3f}<br>Cấp độ: %{customdata}<extra></extra>",
        )
    )
    fig.add_vline(x=-0.5, line_dash="dot", line_color=SEVERITY_COLORS["Hạn nhẹ"])
    fig.add_vline(x=-1.0, line_dash="dot", line_color=SEVERITY_COLORS["Hạn vừa"])
    fig.add_vline(x=-1.5, line_dash="dot", line_color=SEVERITY_COLORS["Hạn nặng đến cực đoan"])
    fig.update_layout(
        title="SPEI-3 trung bình theo tỉnh",
        xaxis_title="SPEI-3 trung bình",
        yaxis_title="",
    )
    return _apply_clean_layout(fig, height=380, margin={"l": 20, "r": 36, "t": 60, "b": 42})


def build_model_comparison_chart(
    df: pd.DataFrame,
    model_cols: list[str],
    scope_label: str = "Toàn ĐBSCL",
) -> go.Figure:
    """Compare monthly mean SPEI-3 trajectories across multiple models vs observed SPEI-3."""
    if df is None or df.empty or not model_cols:
        return _empty_figure("Không có dữ liệu so sánh mô hình cho bộ lọc hiện tại.")

    cols = [c for c in model_cols if c in df.columns]
    if not cols:
        return _empty_figure("Không có cột mô hình hợp lệ để so sánh.")

    agg_cols = {c: "mean" for c in cols}
    if "actual_spei_3m" in df.columns and df["actual_spei_3m"].notna().any():
        agg_cols["actual_spei_3m"] = "mean"

    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(agg_cols)
        .sort_values("year_month")
    )
    if monthly.empty:
        return _empty_figure("Không có dữ liệu so sánh mô hình cho bộ lọc hiện tại.")

    fig = go.Figure()
    if "actual_spei_3m" in monthly.columns:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["actual_spei_3m"],
                mode="lines",
                name="SPEI-3 Thực tế",
                line={"color": MODEL_PALETTE["actual_spei_3m"], "width": 2.4, "dash": "dash"},
            )
        )

    for col in cols:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly[col],
                mode="lines",
                name=MODEL_LABELS.get(col, col),
                line={"color": MODEL_PALETTE.get(col, TOKENS["primary_blue"]), "width": 2.2},
            )
        )

    fig.add_hline(
        y=-1.5,
        line_dash="dot",
        line_color=SEVERITY_COLORS["Hạn nặng đến cực đoan"],
        annotation_text="Hạn nặng (-1.5)",
        annotation_font={"color": SEVERITY_COLORS["Hạn nặng đến cực đoan"], "size": 10},
        annotation_bgcolor="rgba(255,255,255,0.78)",
    )
    fig.update_layout(
        xaxis_title="Tháng (YYYY-MM)",
        yaxis_title="SPEI-3 trung bình",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return _apply_clean_layout(fig, height=410, margin={"l": 46, "r": 18, "t": 16, "b": 92})


def build_residual_distribution_chart(
    df: pd.DataFrame,
    model_col: str = "weighted_ensemble",
    scope_label: str = "Toàn ĐBSCL",
) -> go.Figure:
    """Build residual distribution histogram (actual - predicted SPEI-3)."""
    if (
        df is None
        or df.empty
        or model_col not in df.columns
        or "actual_spei_3m" not in df.columns
    ):
        return _empty_figure("Không có dữ liệu phần dư để hiển thị.")

    pair = df[["actual_spei_3m", model_col]].dropna()
    if pair.empty:
        return _empty_figure("Không có cặp giá trị thực tế/dự báo hợp lệ.")

    residuals = pair["actual_spei_3m"] - pair[model_col]
    mean_res = float(residuals.mean())

    fig = go.Figure(
        go.Histogram(
            x=residuals,
            nbinsx=32,
            marker_color=TOKENS["primary_blue"],
            opacity=0.82,
            name="Phần dư (Thực tế - Dự báo)",
            hovertemplate="Phần dư: %{x:.2f}<br>Số quan sát: %{y:,}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color=TOKENS["text_primary"],
        annotation_text="0",
    )
    fig.add_vline(
        x=mean_res,
        line_dash="dot",
        line_color=TOKENS["primary_green"],
        annotation_text=f"TB: {mean_res:+.3f}",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis_title="Phần dư (SPEI-3 thực tế − dự báo)",
        yaxis_title="Số quan sát",
    )
    return _apply_clean_layout(fig, height=370, margin={"l": 46, "r": 18, "t": 24, "b": 48})


def build_feature_importance_chart(fi_df: pd.DataFrame) -> go.Figure:
    """Build horizontal grouped bar chart of XGBoost & Random Forest feature importances (%)."""
    if fi_df is None or fi_df.empty:
        return _empty_figure("Chưa nạp được độ quan trọng đặc trưng từ mô hình.")

    plot_df = fi_df.iloc[::-1].copy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=plot_df["label"],
            x=plot_df["XGBoost"],
            name="XGBoost",
            orientation="h",
            marker_color=MODEL_PALETTE["xgboost"],
            hovertemplate="%{y}<br>XGBoost: %{x:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=plot_df["label"],
            x=plot_df["Random Forest"],
            name="Random Forest",
            orientation="h",
            marker_color=MODEL_PALETTE["random_forest"],
            hovertemplate="%{y}<br>Random Forest: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis_title="Tỉ trọng quan trọng (%)",
        yaxis_title="",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return _apply_clean_layout(fig, height=380, margin={"l": 16, "r": 20, "t": 16, "b": 82})


def build_lag_correlation_chart(lag_df: pd.DataFrame, scope_label: str = "Toàn ĐBSCL") -> go.Figure:
    """Build lag 0/1/2-month correlation bar chart between rainfall deficit and root-zone soil moisture."""
    if lag_df is None or lag_df.empty:
        return _empty_figure("Không có dữ liệu tương quan trễ mưa – độ ẩm đất tầng rễ.")

    colors = [
        SEVERITY_COLORS["Hạn vừa"] if v < 0 else TOKENS["primary_blue"]
        for v in lag_df["Tương quan (r)"]
    ]
    fig = go.Figure(
        go.Bar(
            x=lag_df["Độ trễ"],
            y=lag_df["Tương quan (r)"],
            marker_color=colors,
            text=lag_df["Tương quan (r)"].map(lambda v: f"{v:+.3f}"),
            textposition="outside",
            hovertemplate="%{x}<br>Hệ số tương quan r: %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_color="#64748B", line_width=1)
    fig.update_layout(
        xaxis_title="Độ trễ của thiếu hụt mưa",
        yaxis_title="Hệ số tương quan Pearson (r)",
        yaxis={"range": [-1.12, 1.12]},
    )
    return _apply_clean_layout(fig, height=370, margin={"l": 46, "r": 18, "t": 20, "b": 48})

"""Shared Plotly chart builders for the drought monitoring dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from drought_prediction.analytics.drought_classifier import classify_spei3
from drought_prediction.data.forecasts import MODEL_LABELS, SEVERITY_ORDER

SEVERITY_COLORS: dict[str, str] = {
    "Bình thường": "#2E7D32",
    "Hạn nhẹ": "#F9A825",
    "Hạn vừa": "#EF6C00",
    "Hạn nặng đến cực đoan": "#B71C1C",
    "Không có dữ liệu": "#9E9E9E",
}


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": "#52606D"},
    )
    fig.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=320,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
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
                fillcolor="rgba(21, 101, 192, 0.14)",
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
            line={"color": "#1565C0", "width": 2.5},
            marker={"size": 5},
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
                line={"color": "#37474F", "width": 2, "dash": "dash"},
                hovertemplate="Tháng %{x}<br>SPEI-3 thực tế: %{y:.3f}<extra></extra>",
            )
        )

    for level, label, color in (
        (-0.5, "Hạn nhẹ (-0.5)", "#F9A825"),
        (-1.0, "Hạn vừa (-1.0)", "#EF6C00"),
        (-1.5, "Hạn nặng (-1.5)", "#B71C1C"),
    ):
        fig.add_hline(
            y=level,
            line_dash="dot",
            line_color=color,
            annotation_text=label,
            annotation_position="bottom right",
            annotation_font_color=color,
        )

    fig.update_layout(
        title=f"Diễn biến SPEI-3 trung bình theo tháng — {scope_label}",
        xaxis_title="Tháng (YYYY-MM)",
        yaxis_title="Chỉ số SPEI-3",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=420,
        margin={"l": 40, "r": 20, "t": 70, "b": 40},
    )
    return fig


def build_grid_map(
    df_month: pd.DataFrame,
    model_col: str = "weighted_ensemble",
    title: str = "Bản đồ điểm lưới SPEI-3 ĐBSCL",
) -> go.Figure:
    """Build interactive Scattermap of grid-cell SPEI-3 values for a selected month."""
    if df_month is None or df_month.empty or model_col not in df_month.columns:
        return _empty_figure("Không có điểm lưới để hiển thị trên bản đồ.")

    plot_df = df_month.dropna(subset=["lat_r", "lon_r", model_col]).copy()
    if plot_df.empty:
        return _empty_figure("Không có điểm lưới hợp lệ để hiển thị trên bản đồ.")

    classified = plot_df[model_col].apply(classify_spei3)
    plot_df["_severity"] = [c[0] for c in classified]
    plot_df["_color"] = [c[1] for c in classified]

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

    center_lat = float(plot_df["lat_r"].mean())
    center_lon = float(plot_df["lon_r"].mean())
    fig.update_layout(
        title=title,
        map={
            "style": "carto-positron",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 7.1,
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
        height=540,
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
    )
    return fig


def build_severity_distribution_chart(
    df: pd.DataFrame,
    model_col: str = "weighted_ensemble",
) -> go.Figure:
    """Build bar chart of grid-month observations by drought severity level."""
    if df is None or df.empty or model_col not in df.columns:
        return _empty_figure("Không có dữ liệu phân bố cấp độ hạn.")

    values = pd.to_numeric(df[model_col], errors="coerce").dropna()
    if values.empty:
        return _empty_figure("Không có dữ liệu phân bố cấp độ hạn.")

    severities = pd.Series([classify_spei3(v)[0] for v in values])
    counts = severities.value_counts()
    total = int(len(severities))

    labels = list(SEVERITY_ORDER)
    y_vals = [int(counts.get(lbl, 0)) for lbl in labels]
    pct_text = [f"{v:,} ({(v / total * 100):.1f}%)" for v in y_vals]
    colors = [SEVERITY_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=y_vals,
            marker_color=colors,
            text=pct_text,
            textposition="outside",
            hovertemplate="%{x}<br>Số quan sát: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Phân bố cấp độ hạn hán (số ô lưới × tháng)",
        xaxis_title="Cấp độ hạn",
        yaxis_title="Số điểm lưới",
        height=380,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )
    return fig


def build_province_bar_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart ranking provinces by mean SPEI-3."""
    if summary_df is None or summary_df.empty:
        return _empty_figure("Không có dữ liệu xếp hạng tỉnh.")

    plot_df = summary_df.sort_values("SPEI-3 TB", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["SPEI-3 TB"],
            y=plot_df["Tỉnh"],
            orientation="h",
            marker_color=plot_df["Màu"],
            text=plot_df["SPEI-3 TB"].map(lambda v: f"{v:.2f}"),
            textposition="outside",
            customdata=plot_df["Mức độ hạn"],
            hovertemplate="<b>%{y}</b><br>SPEI-3 TB: %{x:.3f}<br>Cấp độ: %{customdata}<extra></extra>",
        )
    )
    fig.add_vline(x=-0.5, line_dash="dot", line_color="#F9A825")
    fig.add_vline(x=-1.0, line_dash="dot", line_color="#EF6C00")
    fig.add_vline(x=-1.5, line_dash="dot", line_color="#B71C1C")
    fig.update_layout(
        title="SPEI-3 trung bình theo tỉnh",
        xaxis_title="SPEI-3 trung bình",
        yaxis_title="",
        height=380,
        margin={"l": 20, "r": 30, "t": 60, "b": 40},
    )
    return fig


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

    palette = {
        "weighted_ensemble": "#1565C0",
        "xgboost": "#2E7D32",
        "lstm": "#6A1B9A",
        "random_forest": "#EF6C00",
        "seasonal_persistence": "#78909C",
    }

    fig = go.Figure()
    if "actual_spei_3m" in monthly.columns:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["actual_spei_3m"],
                mode="lines",
                name="SPEI-3 Thực tế",
                line={"color": "#263238", "width": 2.5, "dash": "dash"},
            )
        )

    for col in cols:
        fig.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly[col],
                mode="lines",
                name=MODEL_LABELS.get(col, col),
                line={"color": palette.get(col, "#0277BD"), "width": 2},
            )
        )

    fig.add_hline(y=-1.5, line_dash="dot", line_color="#B71C1C", annotation_text="Hạn nặng (-1.5)")
    fig.update_layout(
        title=f"So sánh chuỗi dự báo SPEI-3 giữa các mô hình — {scope_label}",
        xaxis_title="Tháng (YYYY-MM)",
        yaxis_title="SPEI-3 trung bình",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=440,
        margin={"l": 40, "r": 20, "t": 70, "b": 40},
    )
    return fig

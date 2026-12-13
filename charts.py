"""Plotly chart helpers with one consistent, colorblind-validated palette.

Series colors use a validated categorical order (blue, orange, aqua); KB yellow/gray are kept for
UI chrome (buttons, headers) rather than data marks, because gray reads as "no color" and yellow
has low contrast on white.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#26282C"
MUTED = "#6B6B6B"
GRID = "#ECEAE6"
FONT = "Pretendard, 'Noto Sans KR', 'Malgun Gothic', sans-serif"


def _layout(fig: go.Figure, title: str = "", height: int = 300, yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family=FONT, size=12, color=TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        hovermode="x unified", bargap=0.35, bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), title_text=yaxis_title)
    return fig


def cashflow_bars(cf: pd.DataFrame, title: str = "월별 입금·지출 (가상 데이터)") -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=cf["month"], y=cf["inflow"] / 10_000, name="입금", marker_color=SERIES[0],
                marker_line_color="#ffffff", marker_line_width=2, hovertemplate="%{y:,.0f}만 원")
    fig.add_bar(x=cf["month"], y=cf["outflow"] / 10_000, name="지출", marker_color=SERIES[1],
                marker_line_color="#ffffff", marker_line_width=2, hovertemplate="%{y:,.0f}만 원")
    fig.update_traces(marker_cornerradius=4)
    return _layout(fig, title, yaxis_title="만 원")


def rate_lines(index_df: pd.DataFrame, best_df: pd.DataFrame | None = None, threshold: float | None = None,
               title: str = "가상 금리 경로", planned_df: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()
    if planned_df is not None and not planned_df.empty:
        fig.add_scatter(x=planned_df["sim_date"], y=planned_df["index_rate"], name="시나리오 예정 경로", mode="lines",
                        line=dict(color="#B8B4AC", width=1.5, dash="dot"), hovertemplate="%{y:.2f}%")
    fig.add_scatter(x=index_df["sim_date"], y=index_df["index_rate"], name="가상 지표금리 (진행)", mode="lines+markers",
                    line=dict(color=SERIES[0], width=2), marker=dict(size=4), hovertemplate="%{y:.2f}%")
    if best_df is not None and not best_df.empty:
        fig.add_scatter(x=best_df["sim_date"], y=best_df["base_rate"], name="12개월 최고 기본금리", mode="lines",
                        line=dict(color=SERIES[1], width=2), hovertemplate="%{y:.2f}%")
    if threshold:
        fig.add_hline(y=threshold, line=dict(color=MUTED, width=1, dash="dash"),
                      annotation_text=f"알림 기준 {threshold:.2f}%", annotation_font=dict(size=11, color=MUTED))
    fig = _layout(fig, title, height=280, yaxis_title="연 %")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0))
    fig.update_xaxes(type="date", tickformat="%y.%m.%d")
    return fig


def score_components(components: dict[str, float], title: str = "점수 구성 (규칙 기반)") -> go.Figure:
    labels = list(components.keys())
    values = list(components.values())
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=SERIES[0],
                           marker_cornerradius=4, hovertemplate="%{x:.1f}점<extra></extra>",
                           text=[f"{v:.1f}" for v in values], textposition="outside"))
    fig = _layout(fig, title, height=220)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig

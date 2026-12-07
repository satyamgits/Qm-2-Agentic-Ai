from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import format_inr

PRIMARY_NAVY = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"
LIGHT_GRID = "#E2E8F0"


def _base_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1E293B"),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=LIGHT_GRID, zerolinecolor="#94A3B8")
    return fig


def chart_profit_bridge(bridge_rows: list[dict]) -> go.Figure:
    """Waterfall chart from Gross Sales down to Net Contribution Profit."""
    labels = [r["label"] for r in bridge_rows]
    values = [r["value"] for r in bridge_rows]
    measures = [r["measure"] for r in bridge_rows]
    texts = [format_inr(v, compact=True) for v in values]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            connector={"line": {"color": "#CBD5E1", "width": 1.5}},
            increasing={"marker": {"color": TEAL}},
            decreasing={"marker": {"color": CORAL}},
            totals={"marker": {"color": PRIMARY_NAVY}},
        )
    )
    fig.update_yaxes(title_text="Amount (₹)")
    return _base_layout(fig, "Profitability Bridge: From Gross Sales to Contribution Profit", height=430)


def chart_dimension_sales_vs_profit(
    summary_df: pd.DataFrame, dim_col: str, title: str
) -> go.Figure:
    """Grouped bar + margin % line chart for Campaign, Channel, Category, or City."""
    df = summary_df.sort_values("Net_Sales_INR", ascending=False)
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=df[dim_col],
            y=df["Net_Sales_INR"],
            name="Net Sales (₹)",
            marker_color="#93C5FD",
            hovertemplate="%{x}<br>Net Sales: ₹%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df[dim_col],
            y=df["Contribution_Profit_INR"],
            name="Contribution Profit (₹)",
            marker_color=[TEAL if v >= 0 else CORAL for v in df["Contribution_Profit_INR"]],
            hovertemplate="%{x}<br>Profit: ₹%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df[dim_col],
            y=df["Margin_Pct"],
            name="Margin %",
            mode="lines+markers+text",
            text=[f"{m:.1f}%" for m in df["Margin_Pct"]],
            textposition="top center",
            line=dict(color=PRIMARY_NAVY, width=2.5),
            marker=dict(size=8, color=PRIMARY_NAVY),
            hovertemplate="%{x}<br>Margin: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Amount (₹)", secondary_y=False, gridcolor=LIGHT_GRID)
    fig.update_yaxes(title_text="Margin %", secondary_y=True, showgrid=False)
    return _base_layout(fig, title, height=420)


def chart_discount_curve(discount_df: pd.DataFrame) -> go.Figure:
    """Show how Margin % (All vs Non-Returned) and Return Rate % shift across discount bands."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=discount_df["Discount_Band"].astype(str),
            y=discount_df["Contribution_Profit_INR"],
            name="Total Profit (₹)",
            marker_color=[
                TEAL if v >= 0 else CORAL for v in discount_df["Contribution_Profit_INR"]
            ],
            opacity=0.82,
            hovertemplate="%{x}<br>Profit: ₹%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=discount_df["Discount_Band"].astype(str),
            y=discount_df["Margin_Pct"],
            name="All-Order Margin %",
            mode="lines+markers",
            line=dict(color=PRIMARY_NAVY, width=3),
            marker=dict(size=8),
            hovertemplate="%{x}<br>All-Order Margin: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=discount_df["Discount_Band"].astype(str),
            y=discount_df["NonRet_Margin_Pct"],
            name="Non-Returned Margin %",
            mode="lines+markers",
            line=dict(color=AMBER, width=2.5, dash="dot"),
            marker=dict(size=7),
            hovertemplate="%{x}<br>Non-Returned Margin: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=discount_df["Discount_Band"].astype(str),
            y=discount_df["Return_Rate_Pct"],
            name="Return Rate %",
            mode="lines+markers",
            line=dict(color=CORAL, width=2, dash="dash"),
            marker=dict(size=7),
            hovertemplate="%{x}<br>Return Rate: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_yaxes(title_text="Contribution Profit (₹)", secondary_y=False, gridcolor=LIGHT_GRID)
    fig.update_yaxes(title_text="Rate / Margin (%)", secondary_y=True, showgrid=False)
    return _base_layout(fig, "The Discount Cliff: Profit, Margin % & Return Rate by Discount Band", height=430)


def chart_campaign_category_heatmap(margin_pv: pd.DataFrame, profit_pv: pd.DataFrame) -> go.Figure:
    """Heatmap of Margin % across Category x Campaign with profit labels."""
    text_matrix = []
    for r in margin_pv.index:
        row_texts = []
        for c in margin_pv.columns:
            m = margin_pv.loc[r, c]
            p = profit_pv.loc[r, c]
            row_texts.append(f"{m:.1f}%<br>({format_inr(p, compact=True)})")
        text_matrix.append(row_texts)

    fig = go.Figure(
        go.Heatmap(
            z=margin_pv.values,
            x=margin_pv.columns.tolist(),
            y=margin_pv.index.tolist(),
            text=text_matrix,
            texttemplate="%{text}",
            colorscale=[[0.0, "#DC2626"], [0.45, "#FEF3C7"], [1.0, "#0F766E"]],
            zmid=12.0,
            colorbar=dict(title="Margin %"),
            hovertemplate="Category: %{y}<br>Campaign: %{x}<br>Margin: %{z:.2f}%<extra></extra>",
        )
    )
    return _base_layout(fig, "Profitability Hotspot Matrix: Category × Campaign (Margin % & Profit)", height=390)


def chart_product_quadrant(prod_df: pd.DataFrame) -> go.Figure:
    """Scatter quadrant of Product Net Sales vs Margin %, sized by Gross Loss ₹."""
    fig = px.scatter(
        prod_df,
        x="Net_Sales_INR",
        y="Margin_Pct",
        size="Gross_Loss_INR",
        color="Return_Rate_Pct",
        text="Product",
        color_continuous_scale="RdYlGn_r",
        hover_data={
            "Orders": ":,",
            "Net_Sales_INR": ":,.0f",
            "Contribution_Profit_INR": ":,.0f",
            "Margin_Pct": ":.2f",
            "Return_Rate_Pct": ":.1f",
            "Gross_Loss_INR": ":,.0f",
        },
        labels={
            "Net_Sales_INR": "Net Sales (₹)",
            "Margin_Pct": "Contribution Margin (%)",
            "Return_Rate_Pct": "Return Rate %",
        },
    )
    fig.update_traces(textposition="top center", marker=dict(line=dict(width=1, color="#334155")))
    avg_margin = (
        prod_df["Contribution_Profit_INR"].sum() / prod_df["Net_Sales_INR"].sum() * 100.0
        if prod_df["Net_Sales_INR"].sum() > 0
        else 0.0
    )
    fig.add_hline(y=avg_margin, line_dash="dash", line_color=SLATE, annotation_text=f"Avg Margin ({avg_margin:.1f}%)")
    return _base_layout(fig, "SKU Profitability Map: Net Sales vs Margin % (Bubble = Gross Loss ₹)", height=460)


def chart_return_reasons(ret_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar of Return Reasons ranked by negative profit impact."""
    df = ret_df.sort_values("Contribution_Profit_INR", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=df["Return_Reason"],
            x=df["Contribution_Profit_INR"].abs(),
            orientation="h",
            marker_color=CORAL,
            text=[
                f"{format_inr(abs(p), compact=True)} ({o:,} orders)"
                for p, o in zip(df["Contribution_Profit_INR"], df["Orders"])
            ],
            textposition="auto",
            hovertemplate="%{y}<br>Profit Drain: ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Profit Drain from Returns (₹)")
    return _base_layout(fig, "Profit Drain by Return Reason", height=380)


def chart_sla_return_by_category(df: pd.DataFrame) -> go.Figure:
    """Compare return rates On-Time vs Late Delivery across categories."""
    grouped = (
        df.groupby(["Category", "Delivery_Status"], observed=False)["is_returned"]
        .mean()
        .mul(100.0)
        .reset_index(name="Return_Rate_Pct")
    )
    fig = px.bar(
        grouped,
        x="Category",
        y="Return_Rate_Pct",
        color="Delivery_Status",
        barmode="group",
        color_discrete_map={"On-Time": TEAL, "Late Delivery": CORAL},
        text_auto=".1f",
        labels={"Return_Rate_Pct": "Return Rate (%)"},
    )
    return _base_layout(fig, "Return Rate by Category: On-Time vs Late Delivery", height=380)


def chart_daily_trend(daily_df: pd.DataFrame) -> go.Figure:
    """Daily Net Sales, Contribution Profit, and Margin % timeline."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=daily_df["Order_Day"],
            y=daily_df["Net_Sales_INR"],
            name="Net Sales (₹)",
            marker_color="#BFDBFE",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["Order_Day"],
            y=daily_df["Contribution_Profit_INR"],
            name="Contribution Profit (₹)",
            mode="lines+markers",
            line=dict(color=TEAL, width=2.5),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["Order_Day"],
            y=daily_df["Margin_Pct"],
            name="Margin %",
            mode="lines",
            line=dict(color=CORAL, width=2, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Amount (₹)", secondary_y=False, gridcolor=LIGHT_GRID)
    fig.update_yaxes(title_text="Margin %", secondary_y=True, showgrid=False)
    return _base_layout(fig, "Daily Sales vs Profit & Margin % Trend", height=390)


def chart_simulation_waterfall(sim_result: dict) -> go.Figure:
    """Waterfall showing Baseline Profit -> Intervention Levers -> Simulated Profit vs Target."""
    labels = [
        "Baseline Profit",
        "Discount Cap",
        f"{sim_result['top_return_category']} Return Reduction",
        "Delivery SLA Recovery",
        "Projected Profit",
    ]
    values = [
        sim_result["base_profit"],
        sim_result["lever_discount_profit"],
        sim_result["lever_return_category_profit"],
        sim_result["lever_sla_profit"],
        sim_result["sim_profit"],
    ]
    measures = ["absolute", "relative", "relative", "relative", "total"]
    texts = [format_inr(v, compact=True) for v in values]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            increasing={"marker": {"color": TEAL}},
            decreasing={"marker": {"color": CORAL}},
            totals={"marker": {"color": PRIMARY_NAVY}},
        )
    )
    fig.add_hline(
        y=sim_result["target_profit"],
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Target Profit ({sim_result['target_margin_pct']:.0f}% margin): {format_inr(sim_result['target_profit'], compact=True)}",
    )
    fig.update_yaxes(title_text="Contribution Profit (₹)")
    return _base_layout(fig, "Action Impact Bridge: Baseline to Target Profitability", height=420)

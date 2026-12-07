from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_prep import DISCOUNT_LABELS


def format_inr(value: float, compact: bool = False) -> str:
    """Format INR currency clearly using Indian/compact notation when requested."""
    if pd.isna(value):
        return "₹0"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if compact:
        if abs_val >= 1e7:
            return f"{sign}₹{abs_val / 1e7:.2f} Cr"
        if abs_val >= 1e5:
            return f"{sign}₹{abs_val / 1e5:.2f} L"
        if abs_val >= 1e3:
            return f"{sign}₹{abs_val / 1e3:.1f} K"
    return f"{sign}₹{abs_val:,.0f}"


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute core profitability, volume, return, and operational KPIs."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "net_sales": 0.0,
            "realized_net_sales": 0.0,
            "refunded_sales": 0.0,
            "contribution_profit": 0.0,
            "margin_pct": 0.0,
            "realized_margin_pct": 0.0,
            "non_returned_profit": 0.0,
            "non_returned_margin_pct": 0.0,
            "returned_orders": 0,
            "return_rate_pct": 0.0,
            "return_profit_impact": 0.0,
            "loss_orders": 0,
            "loss_order_pct": 0.0,
            "gross_loss_inr": 0.0,
            "non_returned_loss_inr": 0.0,
            "late_rate_pct": 0.0,
            "avg_rating": float("nan"),
        }

    orders = len(df)
    units = int(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    avg_discount_pct = float(df["Discount_Pct"].mean())
    net_sales = float(df["Net_Sales_INR"].sum())
    realized_net_sales = float(df["Realized_Net_Sales_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())

    non_ret_mask = ~df["is_returned"]
    ret_mask = df["is_returned"]
    non_returned_profit = float(df.loc[non_ret_mask, "Contribution_Profit_INR"].sum())
    return_profit_impact = float(df.loc[ret_mask, "Contribution_Profit_INR"].sum())

    margin_pct = (contribution_profit / net_sales * 100.0) if net_sales > 0 else 0.0
    realized_margin_pct = (
        contribution_profit / realized_net_sales * 100.0
        if realized_net_sales > 0
        else 0.0
    )
    non_returned_margin_pct = (
        non_returned_profit / realized_net_sales * 100.0
        if realized_net_sales > 0
        else 0.0
    )

    returned_orders = int(ret_mask.sum())
    return_rate_pct = returned_orders / orders * 100.0

    loss_orders = int(df["Is_Loss_Order"].sum())
    loss_order_pct = loss_orders / orders * 100.0
    gross_loss_inr = float(df["Loss_Amount_INR"].sum())
    non_returned_loss_inr = float(df.loc[non_ret_mask, "Loss_Amount_INR"].sum())

    late_rate_pct = float(df["Is_Late_Delivery"].mean() * 100.0)
    avg_rating = float(df["Customer_Rating"].mean())

    return {
        "orders": orders,
        "units": units,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": avg_discount_pct,
        "net_sales": net_sales,
        "realized_net_sales": realized_net_sales,
        "refunded_sales": refunded_sales,
        "contribution_profit": contribution_profit,
        "margin_pct": margin_pct,
        "realized_margin_pct": realized_margin_pct,
        "non_returned_profit": non_returned_profit,
        "non_returned_margin_pct": non_returned_margin_pct,
        "returned_orders": returned_orders,
        "return_rate_pct": return_rate_pct,
        "return_profit_impact": return_profit_impact,
        "loss_orders": loss_orders,
        "loss_order_pct": loss_order_pct,
        "gross_loss_inr": gross_loss_inr,
        "non_returned_loss_inr": non_returned_loss_inr,
        "late_rate_pct": late_rate_pct,
        "avg_rating": avg_rating,
    }


def summarize_by_dimension(
    df: pd.DataFrame,
    group_col: str,
    sort_by: str = "Contribution_Profit_INR",
    ascending: bool = True,
) -> pd.DataFrame:
    """Aggregate sales, profit, margin, returns, late SLA, and ratings by a column."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, observed=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Gross_Loss_INR=("Loss_Amount_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("is_returned", lambda s: float(s.mean() * 100.0)),
            Late_Rate_Pct=("Is_Late_Delivery", lambda s: float(s.mean() * 100.0)),
            Loss_Order_Pct=("Is_Loss_Order", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Margin_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Sales_Share_Pct"] = np.where(
        grouped["Net_Sales_INR"].sum() > 0,
        grouped["Net_Sales_INR"] / grouped["Net_Sales_INR"].sum() * 100.0,
        0.0,
    )
    if sort_by in grouped.columns:
        grouped = grouped.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return grouped


def compute_discount_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Compare all-order vs non-returned profitability across discount bands."""
    if df.empty:
        return pd.DataFrame()

    all_bands = summarize_by_dimension(df, "Discount_Band", sort_by="Discount_Band", ascending=True)
    non_ret = df.loc[~df["is_returned"]]
    nr_bands = (
        non_ret.groupby("Discount_Band", observed=False)
        .agg(
            NonRet_Orders=("Order_ID", "count"),
            NonRet_Net_Sales=("Net_Sales_INR", "sum"),
            NonRet_Profit=("Contribution_Profit_INR", "sum"),
            NonRet_Loss_Order_Pct=("Is_Loss_Order", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
    )
    nr_bands["NonRet_Margin_Pct"] = np.where(
        nr_bands["NonRet_Net_Sales"] > 0,
        nr_bands["NonRet_Profit"] / nr_bands["NonRet_Net_Sales"] * 100.0,
        0.0,
    )
    merged = all_bands.merge(nr_bands, on="Discount_Band", how="left")
    merged["Discount_Band"] = pd.Categorical(
        merged["Discount_Band"], categories=DISCOUNT_LABELS, ordered=True
    )
    return merged.sort_values("Discount_Band").reset_index(drop=True)


def compute_profit_bridge(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build step-by-step revenue-to-profit bridge components."""
    if df.empty:
        return []
    gross = float(df["Gross_Sales_INR"].sum())
    discounts = float(df["Discount_Amount_INR"].sum())
    refunds = float(df["Refunded_Sales_INR"].sum())
    cogs_fulfilled = float(df.loc[~df["is_returned"], "COGS_INR"].sum())
    delivery_fulfilled = float(df.loc[~df["is_returned"], "Delivery_Cost_INR"].sum())
    return_loss = float(-df.loc[df["is_returned"], "Contribution_Profit_INR"].sum())
    net_profit = float(df["Contribution_Profit_INR"].sum())

    return [
        {"label": "Gross Sales", "value": gross, "measure": "absolute"},
        {"label": "Discounts", "value": -discounts, "measure": "relative"},
        {"label": "Returned Refunds", "value": -refunds, "measure": "relative"},
        {"label": "Fulfilled COGS", "value": -cogs_fulfilled, "measure": "relative"},
        {"label": "Fulfilled Delivery", "value": -delivery_fulfilled, "measure": "relative"},
        {"label": "Return Cost Drain", "value": -return_loss, "measure": "relative"},
        {"label": "Contribution Profit", "value": net_profit, "measure": "total"},
    ]


def compute_campaign_category_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return profit and margin % pivot matrices for Category x Campaign."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    profit_pv = df.pivot_table(
        index="Category",
        columns="Campaign",
        values="Contribution_Profit_INR",
        aggfunc="sum",
        fill_value=0.0,
    )
    sales_pv = df.pivot_table(
        index="Category",
        columns="Campaign",
        values="Net_Sales_INR",
        aggfunc="sum",
        fill_value=0.0,
    )
    margin_pv = profit_pv.div(sales_pv.replace(0, np.nan)).mul(100.0).fillna(0.0)
    return profit_pv, margin_pv


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily sales, profit, margin %, discount %, and return rate trends."""
    if df.empty:
        return pd.DataFrame()
    daily = (
        df.groupby("Order_Day")
        .agg(
            Orders=("Order_ID", "count"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("is_returned", lambda s: float(s.mean() * 100.0)),
            Late_Rate_Pct=("Is_Late_Delivery", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
        .sort_values("Order_Day")
    )
    daily["Margin_Pct"] = np.where(
        daily["Net_Sales_INR"] > 0,
        daily["Contribution_Profit_INR"] / daily["Net_Sales_INR"] * 100.0,
        0.0,
    )
    return daily


def generate_diagnostic_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate ranked, data-backed diagnostic findings from the active dataset."""
    if df.empty:
        return []

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Return profit wipeout
    non_ret_profit = float(kpis["non_returned_profit"])
    ret_loss = abs(float(kpis["return_profit_impact"]))
    wipeout_pct = (ret_loss / non_ret_profit * 100.0) if non_ret_profit > 0 else 0.0
    gross_loss = float(kpis["gross_loss_inr"])
    ret_share_of_losses = (ret_loss / gross_loss * 100.0) if gross_loss > 0 else 0.0
    insights.append(
        {
            "severity": "Critical",
            "title": "Returns are the #1 direct profit drain",
            "detail": (
                f"{kpis['returned_orders']:,} returned orders ({kpis['return_rate_pct']:.1f}% of volume) "
                f"wipe out {format_inr(ret_loss, compact=True)} ({wipeout_pct:.1f}% of pre-return profit) "
                f"and account for {ret_share_of_losses:.1f}% of all gross order losses. "
                f"Without returns, margin on fulfilled orders is {kpis['non_returned_margin_pct']:.1f}%."
            ),
        }
    )

    # 2. Worst vs best Campaign
    camp = summarize_by_dimension(df, "Campaign", sort_by="Contribution_Profit_INR", ascending=True)
    if not camp.empty:
        worst_c = camp.iloc[0]
        best_c = camp.iloc[-1]
        insights.append(
            {
                "severity": "High",
                "title": f"Campaign '{worst_c['Campaign']}' destroys margin despite high volume",
                "detail": (
                    f"'{worst_c['Campaign']}' drives {worst_c['Sales_Share_Pct']:.1f}% of net sales "
                    f"({format_inr(worst_c['Net_Sales_INR'], compact=True)}) at {worst_c['Avg_Discount_Pct']:.1f}% avg discount, "
                    f"yielding {format_inr(worst_c['Contribution_Profit_INR'], compact=True)} profit ({worst_c['Margin_Pct']:.2f}% margin) "
                    f"with {worst_c['Return_Rate_Pct']:.1f}% returns and {worst_c['Late_Rate_Pct']:.1f}% late deliveries. "
                    f"By contrast, '{best_c['Campaign']}' delivers {best_c['Margin_Pct']:.1f}% margin."
                ),
            }
        )

    # 3. Category hotspot (highest return / worst margin)
    cat = summarize_by_dimension(df, "Category", sort_by="Margin_Pct", ascending=True)
    if not cat.empty:
        worst_cat = cat.iloc[0]
        high_ret_cat = cat.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "severity": "High",
                "title": f"'{high_ret_cat['Category']}' leads return losses; '{worst_cat['Category']}' has lowest margin",
                "detail": (
                    f"'{high_ret_cat['Category']}' has a {high_ret_cat['Return_Rate_Pct']:.1f}% return rate "
                    f"and {high_ret_cat['Loss_Order_Pct']:.1f}% loss-making orders. "
                    f"'{worst_cat['Category']}' earns only {worst_cat['Margin_Pct']:.2f}% margin on "
                    f"{format_inr(worst_cat['Net_Sales_INR'], compact=True)} net sales."
                ),
            }
        )

    # 4. Deep-discount cliff (>30%)
    high_disc = df[df["Discount_Pct"] > 30.0]
    low_disc = df[df["Discount_Pct"] <= 20.0]
    if not high_disc.empty and not low_disc.empty:
        hd_margin = high_disc["Contribution_Profit_INR"].sum() / high_disc["Net_Sales_INR"].sum() * 100.0
        ld_margin = low_disc["Contribution_Profit_INR"].sum() / low_disc["Net_Sales_INR"].sum() * 100.0
        insights.append(
            {
                "severity": "High",
                "title": "Discounts above 30% collapse unit economics",
                "detail": (
                    f"Orders discounted >30% ({len(high_disc):,} orders) earn {hd_margin:.2f}% margin "
                    f"({format_inr(high_disc['Contribution_Profit_INR'].sum(), compact=True)} total profit, "
                    f"{high_disc['is_returned'].mean()*100:.1f}% return rate), compared to {ld_margin:.1f}% margin "
                    f"on orders discounted ≤20%."
                ),
            }
        )

    # 5. Delivery SLA & Channel drag
    late = df[df["Is_Late_Delivery"]]
    ontime = df[~df["Is_Late_Delivery"]]
    if not late.empty and not ontime.empty:
        insights.append(
            {
                "severity": "Medium",
                "title": f"Late deliveries ({kpis['late_rate_pct']:.1f}% of orders) erode ratings and fuel returns",
                "detail": (
                    f"Late orders average {late['Customer_Rating'].mean():.2f}★ vs {ontime['Customer_Rating'].mean():.2f}★ on-time, "
                    f"with a {late['is_returned'].mean()*100:.1f}% return rate (vs {ontime['is_returned'].mean()*100:.1f}% on-time) "
                    f"and {late['Contribution_Profit_INR'].sum()/late['Net_Sales_INR'].sum()*100:.1f}% margin "
                    f"(vs {ontime['Contribution_Profit_INR'].sum()/ontime['Net_Sales_INR'].sum()*100:.1f}% on-time)."
                ),
            }
        )

    chan = summarize_by_dimension(df, "Sales_Channel", sort_by="Margin_Pct", ascending=True)
    if len(chan) > 1:
        worst_ch = chan.iloc[0]
        best_ch = chan.iloc[-1]
        insights.append(
            {
                "severity": "Medium",
                "title": f"'{worst_ch['Sales_Channel']}' lags '{best_ch['Sales_Channel']}' in margin",
                "detail": (
                    f"'{worst_ch['Sales_Channel']}' produces {worst_ch['Margin_Pct']:.1f}% margin "
                    f"with {worst_ch['Return_Rate_Pct']:.1f}% returns and {worst_ch['Loss_Order_Pct']:.1f}% loss orders, "
                    f"trailing '{best_ch['Sales_Channel']}' at {best_ch['Margin_Pct']:.1f}% margin."
                ),
            }
        )

    return insights


def simulate_profitability_actions(
    df: pd.DataFrame,
    max_discount_pct: float = 25.0,
    capped_volume_drop_pct: float = 10.0,
    fashion_return_reduction_pct: float = 35.0,
    sla_return_reduction_pct: float = 25.0,
    target_margin_pct: float = 22.0,
) -> dict[str, Any]:
    """Simulate order-level financial impact of management interventions.

    Methodology (transparent unit economics, computed strictly in memory):
    1. Discount Cap: For orders above ``max_discount_pct``, cap discount at
       ``max_discount_pct`` and apply ``capped_volume_drop_pct`` churn on those
       orders. Retained orders earn higher net sales; churned orders zero out
       both revenue and profit/loss.
    2. Category Return Reduction: Reduce return probability in the highest-return
       category (typically Fashion) by ``fashion_return_reduction_pct``. Each
       prevented return converts from (-COGS - Delivery - ReturnHandling) to
       (NetSales - COGS - Delivery), recovering NetSales + ReturnHandling.
    3. Delivery SLA Return Reduction: On remaining late-delivered returned orders
       outside that category, reduce returns by ``sla_return_reduction_pct`` using
       the same exact kept-order conversion recovery.
    """
    if df.empty:
        return {}

    base_net_sales = float(df["Net_Sales_INR"].sum())
    base_profit = float(df["Contribution_Profit_INR"].sum())
    base_margin = (base_profit / base_net_sales * 100.0) if base_net_sales > 0 else 0.0

    sim = df[
        [
            "Category",
            "Gross_Sales_INR",
            "Discount_Pct",
            "Net_Sales_INR",
            "Return_Handling_Cost_INR",
            "Contribution_Profit_INR",
            "is_returned",
            "Is_Late_Delivery",
        ]
    ].copy()

    # Step 1: Discount Cap + Volume Elasticity on capped orders
    capped_mask = sim["Discount_Pct"] > max_discount_pct
    retention = max(0.0, 1.0 - capped_volume_drop_pct / 100.0)

    new_net = sim["Net_Sales_INR"].to_numpy(dtype=float).copy()
    new_profit = sim["Contribution_Profit_INR"].to_numpy(dtype=float).copy()

    capped_idx = capped_mask.to_numpy()
    if capped_idx.any():
        capped_new_net = (
            sim.loc[capped_mask, "Gross_Sales_INR"].to_numpy(dtype=float)
            * (1.0 - max_discount_pct / 100.0)
        )
        old_net_capped = sim.loc[capped_mask, "Net_Sales_INR"].to_numpy(dtype=float)
        old_profit_capped = sim.loc[capped_mask, "Contribution_Profit_INR"].to_numpy(dtype=float)
        is_ret_capped = sim.loc[capped_mask, "is_returned"].to_numpy(dtype=bool)

        # For non-returned capped orders, higher net sales flows directly to profit;
        # for returned capped orders, net sales is refunded so unit profit stays same if retained.
        retained_profit_capped = np.where(
            is_ret_capped,
            old_profit_capped,
            old_profit_capped + (capped_new_net - old_net_capped),
        )
        new_net[capped_idx] = capped_new_net * retention
        new_profit[capped_idx] = retained_profit_capped * retention

    after_disc_net = float(new_net.sum())
    after_disc_profit = float(new_profit.sum())
    lever_disc_profit = after_disc_profit - base_profit

    # Step 2: Top Return-Category Reduction (e.g. Fashion Size/Fit & Quality fixes)
    cat_ret_rates = df.groupby("Category")["is_returned"].mean()
    top_ret_cat = str(cat_ret_rates.idxmax()) if not cat_ret_rates.empty else "Fashion"

    cat_ret_mask = (sim["Category"] == top_ret_cat).to_numpy() & sim["is_returned"].to_numpy()
    f_red = np.clip(fashion_return_reduction_pct / 100.0, 0.0, 1.0)

    # Note: if an order was both capped & returned, scale expected recovery by retention
    effective_weight = np.where(capped_idx, retention, 1.0)
    ret_handling = sim["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    effective_net_for_ret = np.where(
        capped_idx,
        sim["Gross_Sales_INR"].to_numpy(dtype=float) * (1.0 - max_discount_pct / 100.0),
        sim["Net_Sales_INR"].to_numpy(dtype=float),
    )

    cat_recovery = np.where(
        cat_ret_mask,
        f_red * effective_weight * (effective_net_for_ret + ret_handling),
        0.0,
    )
    lever_cat_profit = float(cat_recovery.sum())
    # Realized net sales increases by the kept orders' net sales
    cat_sales_recovery = np.where(
        cat_ret_mask,
        f_red * effective_weight * effective_net_for_ret,
        0.0,
    )

    # Step 3: Late-Delivery SLA Return Reduction (all late returns not already prevented in Step 2)
    sla_red = np.clip(sla_return_reduction_pct / 100.0, 0.0, 1.0)
    late_ret_mask = sim["is_returned"].to_numpy() & sim["Is_Late_Delivery"].to_numpy()
    # Remaining un-prevented share on each order: (1 - f_red) if in top_ret_cat else 1.0
    remaining_share = np.where(cat_ret_mask, 1.0 - f_red, 1.0)
    sla_recovery = np.where(
        late_ret_mask,
        sla_red * remaining_share * effective_weight * (effective_net_for_ret + ret_handling),
        0.0,
    )
    lever_sla_profit = float(sla_recovery.sum())

    sim_profit = after_disc_profit + lever_cat_profit + lever_sla_profit
    sim_booked_net_sales = after_disc_net
    sim_margin_pct = (sim_profit / sim_booked_net_sales * 100.0) if sim_booked_net_sales > 0 else 0.0

    target_profit = sim_booked_net_sales * (target_margin_pct / 100.0)
    profit_lift = sim_profit - base_profit
    margin_lift_pts = sim_margin_pct - base_margin
    remaining_gap = target_profit - sim_profit

    return {
        "top_return_category": top_ret_cat,
        "base_net_sales": base_net_sales,
        "base_profit": base_profit,
        "base_margin_pct": base_margin,
        "sim_net_sales": sim_booked_net_sales,
        "sim_profit": sim_profit,
        "sim_margin_pct": sim_margin_pct,
        "profit_lift": profit_lift,
        "margin_lift_pts": margin_lift_pts,
        "target_margin_pct": target_margin_pct,
        "target_profit": target_profit,
        "remaining_gap_to_target": remaining_gap,
        "lever_discount_profit": lever_disc_profit,
        "lever_return_category_profit": lever_cat_profit,
        "lever_sla_profit": lever_sla_profit,
        "capped_orders_count": int(capped_mask.sum()),
        "cat_sales_recovered": float(cat_sales_recovery.sum()),
    }

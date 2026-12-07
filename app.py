from __future__ import annotations

from collections.abc import MutableMapping
import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from src.analytics import (
    compute_campaign_category_matrix,
    compute_daily_trends,
    compute_discount_curve,
    compute_kpis,
    compute_profit_bridge,
    format_inr,
    generate_diagnostic_insights,
    simulate_profitability_actions,
    summarize_by_dimension,
)
from src.charts import (
    chart_campaign_category_heatmap,
    chart_daily_trend,
    chart_dimension_sales_vs_profit,
    chart_discount_curve,
    chart_product_quadrant,
    chart_profit_bridge,
    chart_return_reasons,
    chart_simulation_waterfall,
    chart_sla_return_by_category,
)
from src.data_prep import (
    REQUIRED_COLUMNS,
    DatasetValidationError,
    clean_and_enrich_orders,
    parse_uploaded_csv,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .notice-banner {
        background-color: #FEF3C7;
        border-left: 4px solid #D97706;
        padding: 0.75rem 1rem;
        border-radius: 0.375rem;
        color: #78350F;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .insight-card {
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1E3A5F;
        border-radius: 0.5rem;
        padding: 0.85rem 1rem;
        background-color: #F8FAFC;
        margin-bottom: 0.65rem;
    }
    .insight-critical { border-left-color: #DC2626; background-color: #FEF2F2; }
    .insight-high { border-left-color: #D97706; background-color: #FFFBEB; }
    .insight-medium { border-left-color: #0F766E; background-color: #F0FDFA; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATASET_STATE_KEYS: tuple[str, ...] = (
    "upload_signature",
    "clean_df",
    "quality_report",
    "upload_error",
    "filter_dates",
    "filter_categories",
    "filter_campaigns",
    "filter_channels",
    "filter_cities",
    "filter_returned",
)


def _reset_upload_state(state: MutableMapping[str, Any] | None = None) -> None:
    """Clear all session-specific uploaded data, derived analytics, and filter state."""
    target = st.session_state if state is None else state
    for key in DATASET_STATE_KEYS:
        target.pop(key, None)


def _sync_uploaded_dataset(
    uploaded_file: Any, state: MutableMapping[str, Any] | None = None
) -> None:
    """Process an uploaded CSV strictly in session memory and reset on removal/replacement."""
    target = st.session_state if state is None else state
    if uploaded_file is None:
        _reset_upload_state(target)
        return

    file_bytes = uploaded_file.getvalue()
    signature = (
        uploaded_file.name,
        len(file_bytes),
        hashlib.sha256(file_bytes).hexdigest(),
    )
    if target.get("upload_signature") == signature:
        return

    _reset_upload_state(target)
    target["upload_signature"] = signature
    try:
        raw_df = parse_uploaded_csv(file_bytes)
        clean_df, report = clean_and_enrich_orders(raw_df)
        target["clean_df"] = clean_df
        target["quality_report"] = report
    except DatasetValidationError as exc:
        target["upload_error"] = str(exc)
    except Exception as exc:
        target["upload_error"] = f"Unexpected error processing CSV: {exc}"


def _render_privacy_notice() -> None:
    st.markdown(
        """
        <div class="notice-banner">
            <strong>Classroom Data Notice:</strong> Please do <strong>not</strong> upload confidential,
            proprietary, or personal customer data to this public classroom application. Uploaded CSVs are
            processed strictly in server memory for your current session and are cleared when removed or replaced.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_upload_instructions() -> None:
    st.info(
        "Upload a compatible e-commerce orders CSV using the **Upload Orders CSV** control in the sidebar "
        "(or below) to launch the profitability analysis."
    )
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("What This Decision-Support App Answers")
        st.markdown(
            """
            - **Where profit is leaking:** Separates pre-return operating margins from return refunds,
              logistics/handling drag, and deep-discount erosion.
            - **Where management should intervene:** Pinpoints loss-making combinations of campaigns,
              categories, SKUs, sales channels, and delivery SLA breaches.
            - **How to hit profitability targets:** Simulates order-level impact of discount caps,
              return-rate reductions, and delivery SLA improvements against your margin target.
            """
        )
    with col2:
        st.subheader("Required CSV Columns")
        req_df = pd.DataFrame(
            {"Column Name": list(REQUIRED_COLUMNS)}
        )
        st.dataframe(req_df, width="stretch", height=320, hide_index=True)


def _apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Analysis Filters")

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_selection = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="filter_dates",
    )

    categories = sorted(df["Category"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect(
        "Category", options=categories, default=categories, key="filter_categories"
    )

    campaigns = sorted(df["Campaign"].dropna().unique().tolist())
    sel_camps = st.sidebar.multiselect(
        "Campaign", options=campaigns, default=campaigns, key="filter_campaigns"
    )

    channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
    sel_chans = st.sidebar.multiselect(
        "Sales Channel", options=channels, default=channels, key="filter_channels"
    )

    cities = sorted(df["City"].dropna().unique().tolist())
    sel_cities = st.sidebar.multiselect(
        "City", options=cities, default=cities, key="filter_cities"
    )

    ret_filter = st.sidebar.selectbox(
        "Return Status",
        options=["All Orders", "Fulfilled Only (Not Returned)", "Returned Only"],
        key="filter_returned",
    )

    mask = pd.Series(True, index=df.index)
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_d, end_d = date_selection
        mask &= (df["Order_Date"].dt.date >= start_d) & (df["Order_Date"].dt.date <= end_d)
    elif not isinstance(date_selection, tuple):
        mask &= df["Order_Date"].dt.date == date_selection

    if sel_cats:
        mask &= df["Category"].isin(sel_cats)
    else:
        mask &= False

    if sel_camps:
        mask &= df["Campaign"].isin(sel_camps)
    else:
        mask &= False

    if sel_chans:
        mask &= df["Sales_Channel"].isin(sel_chans)
    else:
        mask &= False

    if sel_cities:
        mask &= df["City"].isin(sel_cities)
    else:
        mask &= False

    if ret_filter == "Fulfilled Only (Not Returned)":
        mask &= ~df["is_returned"]
    elif ret_filter == "Returned Only":
        mask &= df["is_returned"]

    return df.loc[mask].copy()


def _format_summary_table(df: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    display = df.copy()
    ordered_cols = [
        dim_col,
        "Orders",
        "Net_Sales_INR",
        "Contribution_Profit_INR",
        "Margin_Pct",
        "Avg_Discount_Pct",
        "Return_Rate_Pct",
        "Late_Rate_Pct",
        "Loss_Order_Pct",
        "Gross_Loss_INR",
        "Avg_Rating",
    ]
    available = [c for c in ordered_cols if c in display.columns]
    display = display[available]
    return display.rename(
        columns={
            "Net_Sales_INR": "Net Sales (₹)",
            "Contribution_Profit_INR": "Profit (₹)",
            "Margin_Pct": "Margin %",
            "Avg_Discount_Pct": "Avg Disc %",
            "Return_Rate_Pct": "Return Rate %",
            "Late_Rate_Pct": "Late SLA %",
            "Loss_Order_Pct": "Loss Orders %",
            "Gross_Loss_INR": "Gross Loss (₹)",
            "Avg_Rating": "Avg Rating",
        }
    )


def main() -> None:
    st.title("E-Commerce Profitability Decision Support")
    st.caption(
        "Diagnostic & management decision-support workbench to isolate margin leaks, "
        "prioritize interventions, and test recovery scenarios."
    )
    _render_privacy_notice()

    with st.sidebar:
        st.header("Data Upload")
        uploaded_file = st.file_uploader(
            "Upload Orders CSV",
            type=["csv"],
            help="Any compatible CSV matching the order schema. Processed in memory only.",
        )

    _sync_uploaded_dataset(uploaded_file)

    if st.session_state.get("upload_error"):
        st.error(f"Validation failed: {st.session_state['upload_error']}")
        _render_upload_instructions()
        return

    clean_df: pd.DataFrame | None = st.session_state.get("clean_df")
    report = st.session_state.get("quality_report")

    if clean_df is None or report is None:
        _render_upload_instructions()
        return

    filtered_df = _apply_sidebar_filters(clean_df)
    st.sidebar.caption(
        f"Showing **{len(filtered_df):,}** of **{len(clean_df):,}** cleaned orders "
        f"({report.date_min} to {report.date_max})."
    )

    if filtered_df.empty:
        st.warning("No orders match the current sidebar filters. Broaden your selection to view analytics.")
        return

    kpis = compute_kpis(filtered_df)

    tab_exec, tab_camp, tab_mix, tab_returns, tab_sim, tab_dq = st.tabs(
        [
            "Executive Overview",
            "Discounts & Campaigns",
            "Category, SKU & Channel",
            "Returns & Delivery SLA",
            "Action Simulator",
            "Data Quality & Audit",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW
    # ------------------------------------------------------------------
    with tab_exec:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Booked Net Sales",
            format_inr(kpis["net_sales"], compact=True),
            delta=f"{kpis['orders']:,} orders | {kpis['avg_discount_pct']:.1f}% avg disc",
            delta_color="off",
        )
        c2.metric(
            "Contribution Profit",
            format_inr(kpis["contribution_profit"], compact=True),
            delta=f"{kpis['margin_pct']:.2f}% net margin",
            delta_color="normal" if kpis["contribution_profit"] >= 0 else "inverse",
        )
        c3.metric(
            "Fulfilled (Pre-Return) Margin",
            f"{kpis['non_returned_margin_pct']:.2f}%",
            delta=f"{format_inr(kpis['non_returned_profit'], compact=True)} before returns",
            delta_color="off",
        )
        c4.metric(
            "Return Drain",
            format_inr(kpis["return_profit_impact"], compact=True),
            delta=f"{kpis['return_rate_pct']:.1f}% return rate ({kpis['returned_orders']:,})",
            delta_color="inverse",
        )
        c5.metric(
            "Loss-Making Orders",
            f"{kpis['loss_order_pct']:.1f}%",
            delta=f"{kpis['loss_orders']:,} orders | {format_inr(-kpis['gross_loss_inr'], compact=True)} gross loss",
            delta_color="inverse",
        )

        st.markdown("### Where Is the Profit Going?")
        left, right = st.columns([1.35, 1])
        with left:
            bridge = compute_profit_bridge(filtered_df)
            st.plotly_chart(chart_profit_bridge(bridge), width="stretch")
        with right:
            st.markdown("#### Key Diagnostic Findings")
            for item in generate_diagnostic_insights(filtered_df):
                sev_class = f"insight-{item['severity'].lower()}"
                st.markdown(
                    f"""
                    <div class="insight-card {sev_class}">
                        <strong>[{item['severity']}] {item['title']}</strong><br/>
                        <span>{item['detail']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        daily_df = compute_daily_trends(filtered_df)
        st.plotly_chart(chart_daily_trend(daily_df), width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: DISCOUNTS & CAMPAIGNS
    # ------------------------------------------------------------------
    with tab_camp:
        camp_df = summarize_by_dimension(filtered_df, "Campaign", sort_by="Contribution_Profit_INR", ascending=True)
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.plotly_chart(
                chart_dimension_sales_vs_profit(
                    camp_df, "Campaign", "Campaign Performance: Net Sales vs Profit & Margin %"
                ),
                width="stretch",
            )
        with col_b:
            profit_pv, margin_pv = compute_campaign_category_matrix(filtered_df)
            st.plotly_chart(
                chart_campaign_category_heatmap(margin_pv, profit_pv),
                width="stretch",
            )

        disc_df = compute_discount_curve(filtered_df)
        st.plotly_chart(chart_discount_curve(disc_df), width="stretch")

        st.markdown("#### Campaign Breakdown")
        st.dataframe(
            _format_summary_table(camp_df, "Campaign"),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Discount Band Breakdown (All Orders vs Fulfilled-Only)")
        disc_display = disc_df[
            [
                "Discount_Band",
                "Orders",
                "Net_Sales_INR",
                "Contribution_Profit_INR",
                "Margin_Pct",
                "Return_Rate_Pct",
                "NonRet_Margin_Pct",
                "NonRet_Loss_Order_Pct",
            ]
        ].rename(
            columns={
                "Discount_Band": "Discount Band",
                "Net_Sales_INR": "Net Sales (₹)",
                "Contribution_Profit_INR": "Profit (₹)",
                "Margin_Pct": "All Margin %",
                "Return_Rate_Pct": "Return Rate %",
                "NonRet_Margin_Pct": "Fulfilled-Only Margin %",
                "NonRet_Loss_Order_Pct": "Fulfilled-Only Loss %",
            }
        )
        st.dataframe(disc_display, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: CATEGORY, SKU & CHANNEL
    # ------------------------------------------------------------------
    with tab_mix:
        cat_df = summarize_by_dimension(filtered_df, "Category", sort_by="Contribution_Profit_INR", ascending=True)
        chan_df = summarize_by_dimension(filtered_df, "Sales_Channel", sort_by="Contribution_Profit_INR", ascending=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                chart_dimension_sales_vs_profit(cat_df, "Category", "Category Sales vs Profit & Margin %"),
                width="stretch",
            )
        with c_right:
            st.plotly_chart(
                chart_dimension_sales_vs_profit(chan_df, "Sales_Channel", "Sales Channel Performance"),
                width="stretch",
            )

        prod_df = summarize_by_dimension(filtered_df, "Product", sort_by="Margin_Pct", ascending=True)
        st.plotly_chart(chart_product_quadrant(prod_df), width="stretch")

        st.markdown("#### Product (SKU) Scoreboard")
        st.dataframe(
            _format_summary_table(prod_df, "Product"),
            width="stretch",
            hide_index=True,
        )

        city_df = summarize_by_dimension(filtered_df, "City", sort_by="Margin_Pct", ascending=True)
        with st.expander("City-Level Breakdown (After City Name Standardization)", expanded=False):
            st.plotly_chart(
                chart_dimension_sales_vs_profit(city_df, "City", "City Performance: Sales, Profit & Margin %"),
                width="stretch",
            )
            st.dataframe(
                _format_summary_table(city_df, "City"),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: RETURNS & DELIVERY SLA
    # ------------------------------------------------------------------
    with tab_returns:
        sla_df = summarize_by_dimension(filtered_df, "Delivery_Status", sort_by="Margin_Pct", ascending=True)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Late Delivery Rate", f"{kpis['late_rate_pct']:.1f}%")
        r2.metric(
            "Avg Rating",
            f"{kpis['avg_rating']:.2f} ★" if pd.notna(kpis["avg_rating"]) else "N/A",
        )
        r3.metric("Refunded Sales (Returned)", format_inr(kpis["refunded_sales"], compact=True))
        r4.metric("Non-Returned Loss Orders", format_inr(-kpis["non_returned_loss_inr"], compact=True))

        returned_only = filtered_df[filtered_df["is_returned"]]
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if not returned_only.empty:
                reason_df = summarize_by_dimension(
                    returned_only, "Return_Reason", sort_by="Contribution_Profit_INR", ascending=True
                )
                st.plotly_chart(chart_return_reasons(reason_df), width="stretch")
            else:
                st.info("No returned orders in the current filter selection.")
        with col_r2:
            st.plotly_chart(chart_sla_return_by_category(filtered_df), width="stretch")

        st.markdown("#### On-Time vs Late Delivery Performance")
        st.dataframe(
            _format_summary_table(sla_df, "Delivery_Status"),
            width="stretch",
            hide_index=True,
        )

        if not returned_only.empty:
            st.markdown("#### Return Reason Breakdown")
            st.dataframe(
                _format_summary_table(reason_df, "Return_Reason"),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 5: ACTION SIMULATOR
    # ------------------------------------------------------------------
    with tab_sim:
        st.markdown(
            "Model practical management levers against your profitability target using the filtered dataset's "
            "order-level unit economics."
        )
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            max_disc = st.slider(
                "Cap Maximum Discount (%)",
                min_value=10,
                max_value=50,
                value=25,
                step=1,
                help="Orders above this discount are capped here.",
            )
            vol_drop = st.slider(
                "Assumed Volume Drop on Capped Orders (%)",
                min_value=0,
                max_value=40,
                value=10,
                step=2,
                help="Stress-tests potential demand loss from cutting deep discounts.",
            )
        with ctrl2:
            cat_ret_red = st.slider(
                "Top-Return Category Return Reduction (%)",
                min_value=0,
                max_value=75,
                value=35,
                step=5,
                help="Target Size/Fit & Quality interventions on the highest-return category.",
            )
            sla_ret_red = st.slider(
                "Late-Delivery Return Reduction (%)",
                min_value=0,
                max_value=75,
                value=25,
                step=5,
                help="Fixing SLA capacity spikes during peak campaigns.",
            )
        with ctrl3:
            target_margin = st.slider(
                "Management Target Margin (%)",
                min_value=10.0,
                max_value=35.0,
                value=22.0,
                step=0.5,
            )

        sim = simulate_profitability_actions(
            filtered_df,
            max_discount_pct=float(max_disc),
            capped_volume_drop_pct=float(vol_drop),
            fashion_return_reduction_pct=float(cat_ret_red),
            sla_return_reduction_pct=float(sla_ret_red),
            target_margin_pct=float(target_margin),
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Baseline Profit",
            format_inr(sim["base_profit"], compact=True),
            delta=f"{sim['base_margin_pct']:.2f}% margin",
            delta_color="off",
        )
        m2.metric(
            "Projected Profit",
            format_inr(sim["sim_profit"], compact=True),
            delta=f"+{format_inr(sim['profit_lift'], compact=True)} lift",
        )
        m3.metric(
            "Projected Margin %",
            f"{sim['sim_margin_pct']:.2f}%",
            delta=f"{sim['margin_lift_pts']:+.2f} pts",
        )
        gap = sim["remaining_gap_to_target"]
        m4.metric(
            f"Target ({sim['target_margin_pct']:.1f}%)",
            format_inr(sim["target_profit"], compact=True),
            delta=(
                f"Exceeds target by {format_inr(abs(gap), compact=True)}"
                if gap <= 0
                else f"Shortfall: {format_inr(gap, compact=True)}"
            ),
            delta_color="normal" if gap <= 0 else "inverse",
        )

        st.plotly_chart(chart_simulation_waterfall(sim), width="stretch")

        st.markdown("#### Recommended Management Intervention Plan")
        st.markdown(
            f"""
            1. **Enforce a Discount Guardrail ({max_disc}% cap) & Redesign MegaFest / Flash Deals:**
               Capping {sim['capped_orders_count']:,} heavily discounted orders (even assuming a {vol_drop}% demand drop on capped orders)
               delivers **{format_inr(sim['lever_discount_profit'], compact=True)}** in incremental profit by eliminating negative-margin volume.
               Protect low-gross-margin Electronics SKUs (e.g., Smartwatches, Mixer Grinders) from >25% promotional markdowns.
            2. **Tackle Returns in `{sim['top_return_category']}` First:**
               Reducing returns in `{sim['top_return_category']}` by {cat_ret_red}% (via fit guides, sizing feedback, and pre-dispatch QC)
               recovers **{format_inr(sim['lever_return_category_profit'], compact=True)}** directly to contribution profit.
            3. **Fix Campaign Delivery Capacity & SLA Breaches:**
               Cutting late-delivery returns by {sla_ret_red}% recovers an additional **{format_inr(sim['lever_sla_profit'], compact=True)}**
               while protecting customer ratings.
            4. **Tighten Marketplace Promotions & Return Policies:**
               Shift promotional spend toward owned channels (App/Website) where margins and return rates outperform Marketplace.
            """
        )

    # ------------------------------------------------------------------
    # TAB 6: DATA QUALITY & AUDIT
    # ------------------------------------------------------------------
    with tab_dq:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Rows", f"{report.raw_rows:,}")
        q2.metric("Valid Cleaned Rows", f"{report.clean_rows:,}")
        q3.metric("Cities Standardized", f"{report.city_aliases_normalized:,}")
        q4.metric("Missing Ratings (Preserved NaN)", f"{report.missing_ratings:,}")

        st.markdown("#### Automated Data-Quality & Accounting Checks")
        st.dataframe(pd.DataFrame(report.checks), width="stretch", hide_index=True)

        st.markdown(
            """
            **Processing & Privacy Guarantees:**
            - Original CSV files on disk are never modified or overwritten.
            - Uploaded CSV bytes are validated and analyzed strictly in server memory for your active browser session.
            - No shared cross-user cache is used for uploaded or derived user data.
            - Removing or replacing the uploaded file immediately clears all stored session state.
            """
        )


if __name__ == "__main__":
    main()

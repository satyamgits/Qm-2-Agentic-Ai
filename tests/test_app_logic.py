from __future__ import annotations

import pathlib
import unittest

import pandas as pd

from src.analytics import (
    compute_campaign_category_matrix,
    compute_daily_trends,
    compute_discount_curve,
    compute_kpis,
    compute_profit_bridge,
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
    DatasetValidationError,
    clean_and_enrich_orders,
    parse_uploaded_csv,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class ValidationAndCleaningTests(unittest.TestCase):
    def test_empty_bytes_raises_validation_error(self) -> None:
        with self.assertRaises(DatasetValidationError):
            parse_uploaded_csv(b"")

    def test_missing_columns_raises_validation_error(self) -> None:
        with self.assertRaises(DatasetValidationError) as ctx:
            parse_uploaded_csv(b"Order_ID,City\nA1,Delhi\n")
        self.assertIn("Missing required columns", str(ctx.exception))

    def test_header_only_raises_validation_error(self) -> None:
        cols = (
            "Order_ID,Order_Date,Order_Hour,City,Category,Product,Sales_Channel,"
            "Campaign,Units,List_Price_INR,Discount_Pct,Gross_Sales_INR,Net_Sales_INR,"
            "Unit_Cost_INR,Delivery_Cost_INR,Return_Handling_Cost_INR,Delivery_Distance_km,"
            "Promised_Delivery_Hours,Actual_Delivery_Hours,Returned,Return_Reason,"
            "Customer_Rating,Contribution_Profit_INR\n"
        ).encode("utf-8")
        with self.assertRaises(DatasetValidationError):
            parse_uploaded_csv(cols)

    def test_city_normalization_and_missing_values(self) -> None:
        csv_text = (
            "Order_ID,Order_Date,Order_Hour,City,Category,Product,Sales_Channel,"
            "Campaign,Units,List_Price_INR,Discount_Pct,Gross_Sales_INR,Net_Sales_INR,"
            "Unit_Cost_INR,Delivery_Cost_INR,Return_Handling_Cost_INR,Delivery_Distance_km,"
            "Promised_Delivery_Hours,Actual_Delivery_Hours,Returned,Return_Reason,"
            "Customer_Rating,Contribution_Profit_INR\n"
            "O1,2025-11-01,10, Bangalore ,Fashion,T-Shirt,App,MegaFest,1,1000,10,1000,900,400,50,0,5,24,20,No,,,450\n"
            "O2,2025-11-02,12,Bengaluru,Fashion,Jeans,App,MegaFest,1,1000,40,1000,600,400,50,100,5,24,30,Yes,Size/Fit,3.5,-550\n"
        ).encode("utf-8")
        raw = parse_uploaded_csv(csv_text)
        clean, report = clean_and_enrich_orders(raw)
        self.assertEqual(report.clean_rows, 2)
        self.assertEqual(report.city_aliases_normalized, 1)
        self.assertTrue((clean["City"] == "Bengaluru").all())
        self.assertEqual(clean.loc[clean["Order_ID"] == "O1", "Return_Reason"].iloc[0], "Not Returned")
        self.assertTrue(pd.isna(clean.loc[clean["Order_ID"] == "O1", "Customer_Rating"].iloc[0]))


class PrivacyAndArchitectureTests(unittest.TestCase):
    def test_no_shared_cache_or_hardcoded_orders_csv_in_app(self) -> None:
        for path in [REPO_ROOT / "app.py", *(REPO_ROOT / "src").glob("*.py")]:
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("@st.cache_data", source)
            self.assertNotIn("@st.cache_resource", source)
            self.assertNotIn("st.cache_data(", source)
            self.assertNotIn("st.cache_resource(", source)
            self.assertNotIn("orders.csv", source)
            self.assertNotIn(".to_csv(", source)
            self.assertNotIn(".to_parquet(", source)
            self.assertNotIn("requests.", source)

    def test_upload_state_resets_on_replace_and_removal(self) -> None:
        import app as app_module

        class DummyUpload:
            def __init__(self, name: str, data: bytes) -> None:
                self.name = name
                self._data = data

            def getvalue(self) -> bytes:
                return self._data

        sample_a = (
            "Order_ID,Order_Date,Order_Hour,City,Category,Product,Sales_Channel,"
            "Campaign,Units,List_Price_INR,Discount_Pct,Gross_Sales_INR,Net_Sales_INR,"
            "Unit_Cost_INR,Delivery_Cost_INR,Return_Handling_Cost_INR,Delivery_Distance_km,"
            "Promised_Delivery_Hours,Actual_Delivery_Hours,Returned,Return_Reason,"
            "Customer_Rating,Contribution_Profit_INR\n"
            "O1,2025-11-01,10,Delhi,Fashion,T-Shirt,App,MegaFest,1,1000,10,1000,900,400,50,0,5,24,20,No,,4.5,450\n"
        ).encode("utf-8")

        session_state: dict = {}
        app_module._sync_uploaded_dataset(
            DummyUpload("custom_sales_export_2025.csv", sample_a), state=session_state
        )
        self.assertIn("clean_df", session_state)
        self.assertEqual(len(session_state["clean_df"]), 1)
        session_state["filter_categories"] = ["Fashion"]

        # Replace with invalid file -> old clean_df and filter state must be cleared
        app_module._sync_uploaded_dataset(DummyUpload("bad.csv", b"Order_ID\n1\n"), state=session_state)
        self.assertNotIn("clean_df", session_state)
        self.assertNotIn("filter_categories", session_state)
        self.assertIn("upload_error", session_state)
        self.assertIn("Missing required columns", session_state["upload_error"])

        # Remove upload -> all upload state must be cleared
        app_module._sync_uploaded_dataset(None, state=session_state)
        self.assertNotIn("clean_df", session_state)
        self.assertNotIn("upload_error", session_state)
        self.assertNotIn("upload_signature", session_state)


class FullDatasetEndToEndTests(unittest.TestCase):
    def test_orders_csv_pipeline_and_charts(self) -> None:
        orders_path = REPO_ROOT / "orders.csv"
        if not orders_path.exists():
            self.skipTest("Local orders.csv not present")

        raw = parse_uploaded_csv(orders_path.read_bytes())
        clean, report = clean_and_enrich_orders(raw)
        self.assertEqual(report.raw_rows, 30000)
        self.assertEqual(report.clean_rows, 30000)
        self.assertEqual(report.city_aliases_normalized, 529)

        kpis = compute_kpis(clean)
        self.assertAlmostEqual(kpis["contribution_profit"], 9478347.42, places=2)
        self.assertEqual(kpis["returned_orders"], 3795)

        camp_df = summarize_by_dimension(clean, "Campaign")
        cat_df = summarize_by_dimension(clean, "Category")
        prod_df = summarize_by_dimension(clean, "Product")
        disc_df = compute_discount_curve(clean)
        bridge = compute_profit_bridge(clean)
        profit_pv, margin_pv = compute_campaign_category_matrix(clean)
        daily_df = compute_daily_trends(clean)
        insights = generate_diagnostic_insights(clean)
        sim = simulate_profitability_actions(clean)

        self.assertGreaterEqual(len(insights), 4)
        self.assertGreater(sim["sim_profit"], sim["base_profit"])

        # Smoke-test every Plotly figure builder
        chart_profit_bridge(bridge)
        chart_dimension_sales_vs_profit(camp_df, "Campaign", "Campaign")
        chart_discount_curve(disc_df)
        chart_campaign_category_heatmap(margin_pv, profit_pv)
        chart_product_quadrant(prod_df)
        chart_return_reasons(summarize_by_dimension(clean[clean["is_returned"]], "Return_Reason"))
        chart_sla_return_by_category(clean)
        chart_daily_trend(daily_df)
        chart_simulation_waterfall(sim)
        self.assertEqual(len(cat_df), 4)


if __name__ == "__main__":
    unittest.main()

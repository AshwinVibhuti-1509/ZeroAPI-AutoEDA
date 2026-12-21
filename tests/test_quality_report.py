"""
Regression Suite for Local Quality Report Exporters (EDA-M03 / v0.4.0-dev).
Uses Python's built-in unittest framework (fully collectible by pytest as well).
"""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from src.dataset_comparison import ComparisonConfig, compare_datasets
from src.dataset_identity import build_in_memory_identity, load_sample_with_identity
from src.quality_report import (
    PRIVACY_NOTICE_DEFAULT,
    PRIVACY_NOTICE_WITH_DETAILS,
    QUALITY_REPORT_SCHEMA_VERSION,
    build_quality_report_dict,
    export_quality_report_json,
    export_quality_report_markdown,
)
from src.transformation_engine import TransformationSession


class TestQualityReportExporters(unittest.TestCase):
    def test_deterministic_json_and_markdown_exports(self) -> None:
        df, identity = load_sample_with_identity("Metro Housing Market", seed=42)
        sess = TransformationSession(df, identity)
        sess.apply_operation("apply_recommended_fixes", {"cap_outliers": True})
        comp = compare_datasets(
            sess.original_df,
            sess.current_df,
            identity=sess.identity,
            active_records=sess.active_records,
        )

        json_a = export_quality_report_json(comp)
        json_b = export_quality_report_json(comp)
        self.assertEqual(json_a, json_b)

        md_a = export_quality_report_markdown(comp)
        md_b = export_quality_report_markdown(comp)
        self.assertEqual(md_a, md_b)

        parsed = json.loads(json_a)
        self.assertEqual(parsed["report_schema_version"], QUALITY_REPORT_SCHEMA_VERSION)
        self.assertEqual(parsed["app_version"], "1.0.0-rc.1")
        self.assertEqual(parsed["dataset_identity"]["fingerprint_schema_version"], 3)
        self.assertTrue(parsed["privacy_and_scope"]["deterministic_payload"])
        self.assertFalse(parsed["privacy_and_scope"]["raw_rows_included"])

    def test_strict_finite_json_and_explicit_null_for_unavailable(self) -> None:
        df = pd.DataFrame({
            "all_na": [np.nan, np.nan, np.nan],
            "const": [5.0, 5.0, 5.0],
            "ext": [-1e308, 1e308, 0.0],
        })
        comp = compare_datasets(df, df)
        raw_json = export_quality_report_json(comp)
        self.assertNotIn("NaN", raw_json)
        self.assertNotIn("Infinity", raw_json)
        parsed = json.loads(raw_json)
        by_col = {n["column"]: n for n in parsed["numerical_distributions"]}
        self.assertIsNone(by_col["all_na"]["ks_distance"]["value"])
        self.assertEqual(by_col["all_na"]["ks_distance"]["status"], "unavailable")
        self.assertIsNone(by_col["all_na"]["mean"]["original"])

    def test_default_privacy_omits_raw_rows_category_labels_and_fitted_params(self) -> None:
        df = pd.DataFrame({
            "secret_id": ["USER_SENSITIVE_991", "USER_SENSITIVE_992", "USER_SENSITIVE_993", "USER_SENSITIVE_994"],
            "segment": ["VIP_PRIVATE_GROUP_ALPHA", "VIP_PRIVATE_GROUP_BETA", "VIP_PRIVATE_GROUP_ALPHA", None],
            "amount": [10.0, np.nan, 30.0, 40.0],
        })
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="privacy_test"))
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        comp = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records)

        default_json = export_quality_report_json(comp)
        default_md = export_quality_report_markdown(comp)
        for text in (default_json, default_md):
            self.assertNotIn("USER_SENSITIVE_991", text)
            self.assertNotIn("VIP_PRIVATE_GROUP_ALPHA", text)

        parsed_default = json.loads(default_json)
        self.assertEqual(parsed_default["privacy_and_scope"]["privacy_notice"], PRIVACY_NOTICE_DEFAULT)
        self.assertFalse(parsed_default["privacy_and_scope"]["category_labels_included"])
        self.assertFalse(parsed_default["privacy_and_scope"]["fitted_parameters_included"])
        for cat in parsed_default["categorical_summaries"]:
            self.assertNotIn("top_category_changes", cat)
        for step in parsed_default["transformation_impact"]["steps"]:
            self.assertNotIn("fitted_parameters", step)

        # Opting in adds explicit sensitivity disclosure
        opt_json = export_quality_report_json(comp, include_category_labels=True, include_fitted_parameters=True)
        parsed_opt = json.loads(opt_json)
        self.assertEqual(parsed_opt["privacy_and_scope"]["privacy_notice"], PRIVACY_NOTICE_WITH_DETAILS)
        self.assertTrue(parsed_opt["privacy_and_scope"]["category_labels_included"])
        self.assertTrue(parsed_opt["privacy_and_scope"]["fitted_parameters_included"])
        self.assertIn("VIP_PRIVATE_GROUP_ALPHA", opt_json)

    def test_malicious_column_name_and_dataset_name_escaping_in_markdown(self) -> None:
        evil_col = '<script>alert("xss")</script>|pipe|[click](https://evil.example)|![img](https://evil.example/a.png)\n# Injected'
        df = pd.DataFrame({
            evil_col: [1.0, 2.0, 3.0, 4.0],
            "normal": [2.0, 4.0, 6.0, 8.0],
        })
        comp = compare_datasets(df, df, dataset_name="<b>EvilDataset</b>\n|break|")
        md = export_quality_report_markdown(comp)
        self.assertNotIn("<script>", md)
        self.assertNotIn("<b>EvilDataset</b>", md)
        self.assertNotIn("\n# Injected", md)
        self.assertNotIn("![img](https://evil.example/a.png)", md)
        self.assertIn("&lt;script&gt;", md)

    def test_bounded_report_generation_for_high_cardinality(self) -> None:
        df = pd.DataFrame({"hc": [f"val_{i}" for i in range(100)]})
        comp = compare_datasets(df, df, config=ComparisonConfig(max_categorical_display_items=5))
        parsed = build_quality_report_dict(comp, include_category_labels=True)
        cat_entry = parsed["categorical_summaries"][0]
        self.assertEqual(len(cat_entry["top_category_changes"]), 5)
        self.assertEqual(cat_entry["omitted_category_count"], 95)

    def test_unsupported_comparison_exports_cleanly(self) -> None:
        df_dup = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
        comp = compare_datasets(df_dup, df_dup)
        raw_json = export_quality_report_json(comp)
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["status"], "unsupported")
        self.assertIsNotNone(parsed["unsupported_reason"])
        md = export_quality_report_markdown(comp)
        self.assertIn("Unsupported Comparison State", md)


    def test_eda_065_and_066_typed_column_ids_and_nullable_shares_in_reports(self) -> None:
        df_coll = pd.DataFrame({1: [1, 2, 3, 4, 5], "1 (int)": [5, 4, 3, 2, 1]})
        comp_coll = compare_datasets(df_coll, df_coll)
        parsed = json.loads(export_quality_report_json(comp_coll))
        col_ids = [d["column_id"] for d in parsed["schema_differences"]["column_details"]]
        self.assertEqual(len(set(col_ids)), 2)
        md_coll = export_quality_report_markdown(comp_coll)
        self.assertIn("int:1", md_coll)
        self.assertIn("str:1 (int)", md_coll)

        df_o = pd.DataFrame({"x": ["a", "b"]})
        df_c = pd.DataFrame({"x": pd.Series([None, None], dtype=object)})
        comp_null = compare_datasets(df_o, df_c)
        parsed_null = json.loads(export_quality_report_json(comp_null, include_category_labels=True))
        for ch in parsed_null["categorical_summaries"][0]["top_category_changes"]:
            self.assertIsNone(ch["current_share"])
            self.assertIsNone(ch["share_delta"])
        md_null = export_quality_report_markdown(comp_null, include_category_labels=True)
        self.assertIn("| N/A | N/A |", md_null)


    def test_eda_070_ambiguous_typed_column_uncertainty_preserved_in_reports(self) -> None:
        df = pd.DataFrame({
            1: [np.nan, np.nan, 1.0, 2.0],
            "1": [10.0, 10.0, np.nan, np.nan],
        })
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="eda070_rep"))
        sess.apply_operation("drop_duplicates", {})
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        comp = compare_datasets(sess.original_df, sess.current_df, active_records=sess.active_records)

        parsed = json.loads(export_quality_report_json(comp))
        miss_by_id = {m["column_id"]: m for m in parsed["missingness_comparison"]}
        self.assertEqual(miss_by_id["int:1"]["attribution"], "uncertain_ambiguous_column_metadata")
        self.assertEqual(miss_by_id["str:1"]["attribution"], "uncertain_ambiguous_column_metadata")

        md = export_quality_report_markdown(comp)
        self.assertIn("uncertain\\_ambiguous\\_column\\_metadata", md)
        self.assertNotIn("| imputation |", md)


if __name__ == "__main__":
    unittest.main()

"""
Analytical Regression Suite for Dataset Comparison Engine (EDA-M03 / v0.4.0-dev).
Uses Python's built-in unittest framework (fully collectible by pytest as well).
"""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np
import pandas as pd

from src.dataset_comparison import (
    COMPARISON_SCHEMA_VERSION,
    ComparisonConfig,
    build_comparison_cache_key,
    build_histogram_plot_spec,
    compare_datasets,
)
from src.dataset_identity import (
    build_in_memory_identity,
    compute_dataframe_fingerprint,
    load_sample_with_identity,
)
from src.transformation_engine import TransformationSession
from src.validation import ValidationError


class TestDatasetComparisonCore(unittest.TestCase):
    def test_identical_original_and_current_states(self) -> None:
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            "cat": ["A", "B", "A", "C", "B"],
            "flag": [True, False, True, True, False],
        })
        identity = build_in_memory_identity(df, display_name="identical_test")
        sess = TransformationSession(df, identity)

        res = compare_datasets(
            sess.original_df,
            sess.current_df,
            identity=sess.identity,
            active_records=sess.active_records,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.comparison_schema_version, COMPARISON_SCHEMA_VERSION)
        self.assertTrue(res.datasets_identical)
        self.assertEqual(res.original_fingerprint, res.current_fingerprint)
        self.assertEqual(res.transformation_impact.provenance_status, "verified")
        self.assertEqual(res.transformation_impact.workflow_unique_changed_cells, 0)
        assert res.dataset_metrics is not None
        self.assertEqual(res.dataset_metrics.row_delta, 0)
        self.assertAlmostEqual(res.dataset_metrics.row_retention_rate or 0.0, 1.0)
        self.assertEqual(res.dataset_metrics.missing_cells_delta, 0)
        self.assertEqual(res.dataset_metrics.duplicate_rows_delta, 0)
        self.assertEqual(len(res.numeric_comparisons), 1)
        self.assertEqual(res.numeric_comparisons[0].ks_distance, 0.0)
        self.assertEqual(res.numeric_comparisons[0].wasserstein_distance, 0.0)
        self.assertEqual(res.numeric_comparisons[0].mean_delta, 0.0)
        self.assertEqual(len(res.categorical_comparisons), 2)
        for cc in res.categorical_comparisons:
            self.assertEqual(cc.tvd, 0.0)
        self.assertEqual(len(res.advisory_warnings), 0)

    def test_empty_datasets_no_divide_by_zero(self) -> None:
        empty = pd.DataFrame({
            "x": pd.Series([], dtype="float64"),
            "c": pd.Series([], dtype="object"),
        })
        res = compare_datasets(empty, empty)
        self.assertEqual(res.status, "ok")
        assert res.dataset_metrics is not None
        self.assertIsNone(res.dataset_metrics.row_retention_rate)
        self.assertIsNone(res.dataset_metrics.row_removed_fraction)
        self.assertIsNone(res.dataset_metrics.original_missing_cell_pct)
        self.assertIsNone(res.dataset_metrics.original_duplicate_row_pct)
        self.assertEqual(res.numeric_comparisons[0].ks_status, "unavailable")
        self.assertIsNone(res.numeric_comparisons[0].ks_distance)
        self.assertEqual(res.numeric_comparisons[0].histogram.status, "unavailable")
        self.assertEqual(res.categorical_comparisons[0].tvd_status, "unavailable")
        self.assertIsNone(res.categorical_comparisons[0].tvd)

    def test_all_missing_columns_report_unavailable_not_zero(self) -> None:
        df = pd.DataFrame({
            "all_nan_num": [np.nan, np.nan, np.nan],
            "all_nan_cat": [None, None, None],
        })
        res = compare_datasets(df, df)
        self.assertEqual(res.status, "ok")
        nc = res.numeric_comparisons[0]
        self.assertIsNone(nc.original_mean)
        self.assertIsNone(nc.mean_delta)
        self.assertIsNone(nc.ks_distance)
        self.assertEqual(nc.ks_status, "unavailable")
        self.assertIsNone(nc.wasserstein_distance)
        self.assertEqual(nc.wasserstein_status, "unavailable")
        cc = res.categorical_comparisons[0]
        self.assertIsNone(cc.tvd)
        self.assertEqual(cc.tvd_status, "unavailable")
        self.assertEqual(cc.original_missing_count, 3)

    def test_row_retention_and_duplicate_removal(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, 1.0, 2.0, 3.0, 4.0],
            "b": ["x", "x", "y", "z", "w"],
        })
        identity = build_in_memory_identity(df, display_name="dup_test")
        sess = TransformationSession(df, identity)
        sess.apply_operation("drop_duplicates", {"subset": None})

        res = compare_datasets(
            sess.original_df,
            sess.current_df,
            identity=sess.identity,
            active_records=sess.active_records,
        )
        assert res.dataset_metrics is not None
        self.assertEqual(res.dataset_metrics.original_rows, 5)
        self.assertEqual(res.dataset_metrics.current_rows, 4)
        self.assertAlmostEqual(res.dataset_metrics.row_retention_rate or 0.0, 0.8)
        self.assertEqual(res.dataset_metrics.original_duplicate_rows, 1)
        self.assertEqual(res.dataset_metrics.current_duplicate_rows, 0)
        self.assertEqual(res.dataset_metrics.duplicate_rows_delta, -1)
        # 20% row removal >= default 10% advisory threshold
        codes = {w.code for w in res.advisory_warnings}
        self.assertIn("ROW_REMOVAL_HIGH", codes)

    def test_missingness_attribution_row_removal_vs_imputation_vs_inf(self) -> None:
        # Case A: Missing value dropped solely because of duplicate row removal -> NOT imputation
        df_dup_miss = pd.DataFrame({
            "x": [np.nan, np.nan, 1.0, 2.0],
            "y": [10.0, 10.0, 20.0, 30.0],
        })
        s1 = TransformationSession(df_dup_miss, build_in_memory_identity(df_dup_miss, display_name="dup_miss"))
        s1.apply_operation("drop_duplicates", {"subset": None})
        r1 = compare_datasets(s1.original_df, s1.current_df, identity=s1.identity, active_records=s1.active_records)
        m_x1 = next(m for m in r1.missingness_comparison if m.column_display == "x")
        self.assertEqual(m_x1.original_missing, 2)
        self.assertEqual(m_x1.current_missing, 1)
        self.assertEqual(m_x1.attribution, "row_removal")

        # Case B: Missing value filled by imputation only -> imputation
        df_imp = pd.DataFrame({"x": [np.nan, 1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0, 40.0]})
        s2 = TransformationSession(df_imp, build_in_memory_identity(df_imp, display_name="imp_only"))
        s2.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        r2 = compare_datasets(s2.original_df, s2.current_df, identity=s2.identity, active_records=s2.active_records)
        m_x2 = next(m for m in r2.missingness_comparison if m.column_display == "x")
        self.assertEqual(m_x2.attribution, "imputation")

        # Case C: Infinite replaced by NaN -> infinite_to_nan_increase
        df_inf = pd.DataFrame({"x": [np.inf, 1.0, 2.0, 3.0]})
        s3 = TransformationSession(df_inf, build_in_memory_identity(df_inf, display_name="inf_to_nan"))
        s3.apply_operation("replace_infinite_with_nan", {})
        r3 = compare_datasets(s3.original_df, s3.current_df, identity=s3.identity, active_records=s3.active_records)
        assert r3.dataset_metrics is not None
        self.assertEqual(r3.dataset_metrics.original_infinite_values, 1)
        self.assertEqual(r3.dataset_metrics.current_infinite_values, 0)
        m_x3 = next(m for m in r3.missingness_comparison if m.column_display == "x")
        self.assertEqual(m_x3.missing_count_delta, 1)
        self.assertEqual(m_x3.attribution, "infinite_to_nan_increase")

    def test_schema_added_removed_reordered_dtype_and_role_changes_and_typed_labels(self) -> None:
        df_orig = pd.DataFrame({
            "a": [1, 2, 3],
            "b": ["10", "20", "30"],
            "removed_col": [0.1, 0.2, 0.3],
            1: [5, 6, 7],
            "1": ["u", "v", "w"],
        })
        df_curr = pd.DataFrame({
            "b": [10.0, 20.0, 30.0],  # role change: categorical -> numeric
            "a": [1.0, 2.0, 3.0],  # reordered + dtype change int64 -> float64
            1: [5, 6, 7],
            "1": ["u", "v", "w"],
            "added_col": [True, False, True],
        })
        res = compare_datasets(df_orig, df_curr)
        self.assertEqual(res.status, "ok")
        assert res.schema_comparison is not None
        sc = res.schema_comparison
        self.assertEqual(sc.added_columns, ("added_col",))
        self.assertEqual(sc.removed_columns, ("removed_col",))
        self.assertIn("a", sc.reordered_columns)
        self.assertIn("b", sc.reordered_columns)
        self.assertIn("a", sc.dtype_changed_columns)
        self.assertIn("b", sc.role_changed_columns)
        # Typed column labels 1 (int) and "1" (str) remain distinct shared columns
        self.assertIn("1 (int)", sc.shared_columns)
        self.assertIn("1", sc.shared_columns)
        # Role-changed column 'b' must NOT receive direct numeric deltas
        num_names = [nc.column_display for nc in res.numeric_comparisons]
        self.assertNotIn("b", num_names)
        self.assertIn("a", num_names)
        # Added/removed missingness entries report None rather than 0 for absent side
        miss_by_col = {m.column_display: m for m in res.missingness_comparison}
        self.assertIsNone(miss_by_col["added_col"].original_missing)
        self.assertIsNone(miss_by_col["removed_col"].current_missing)

    def test_unsupported_schemas_duplicate_labels_and_multiindex(self) -> None:
        df_dup_cols = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
        r_dup = compare_datasets(df_dup_cols, df_dup_cols)
        self.assertEqual(r_dup.status, "unsupported")
        self.assertIn("Duplicate column labels", r_dup.unsupported_reason or "")

        mi_cols = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
        df_mi = pd.DataFrame([[1, 2], [3, 4]], columns=mi_cols)
        r_mi = compare_datasets(df_mi, df_mi)
        self.assertEqual(r_mi.status, "unsupported")
        self.assertIn("MultiIndex", r_mi.unsupported_reason or "")

    def test_exact_input_immutability(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 100.0], "c": ["x", "y", "x", "z"]})
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="immut"))
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})

        orig_copy = sess.get_original_df_copy()
        curr_copy = sess.get_current_df_copy()
        fp_orig_before = compute_dataframe_fingerprint(orig_copy)
        fp_curr_before = compute_dataframe_fingerprint(curr_copy)
        status_before = sess.get_history_status()

        res = compare_datasets(
            orig_copy,
            curr_copy,
            identity=sess.identity,
            active_records=sess.active_records,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(compute_dataframe_fingerprint(orig_copy), fp_orig_before)
        self.assertEqual(compute_dataframe_fingerprint(curr_copy), fp_curr_before)
        self.assertEqual(sess.get_history_status(), status_before)


class TestNumericalComparison(unittest.TestCase):
    def test_known_analytical_ks_and_wasserstein_and_shared_histogram(self) -> None:
        # Disjoint distributions: [0, 1] vs [3, 4] -> KS = 1.0, Wasserstein = 3.0
        df_orig = pd.DataFrame({"x": [0.0, 1.0]})
        df_curr = pd.DataFrame({"x": [3.0, 4.0]})
        res = compare_datasets(df_orig, df_curr, config=ComparisonConfig(histogram_bins=8))
        nc = res.numeric_comparisons[0]
        self.assertAlmostEqual(nc.ks_distance or -1.0, 1.0, places=12)
        self.assertAlmostEqual(nc.wasserstein_distance or -1.0, 3.0, places=12)
        self.assertEqual(nc.histogram.status, "available")
        self.assertEqual(len(nc.histogram.bin_edges), 9)
        self.assertEqual(sum(nc.histogram.original_counts), 2)
        self.assertEqual(sum(nc.histogram.current_counts), 2)
        self.assertAlmostEqual(sum(nc.histogram.original_proportions), 1.0, places=12)
        self.assertAlmostEqual(sum(nc.histogram.current_proportions), 1.0, places=12)

        # Partial overlap: [0, 1, 2, 3] vs [0, 1, 4, 5] -> KS = 0.5, Wasserstein = 1.0
        df_o2 = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
        df_c2 = pd.DataFrame({"x": [0.0, 1.0, 4.0, 5.0]})
        r2 = compare_datasets(df_o2, df_c2)
        nc2 = r2.numeric_comparisons[0]
        self.assertAlmostEqual(nc2.ks_distance or -1.0, 0.5, places=12)
        self.assertAlmostEqual(nc2.wasserstein_distance or -1.0, 1.0, places=12)

    def test_differing_sample_counts_normalized_histogram(self) -> None:
        df_orig = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
        df_curr = pd.DataFrame({"x": [2.0, 4.0, 6.0]})
        res = compare_datasets(df_orig, df_curr, config=ComparisonConfig(histogram_bins=5, histogram_normalize=True))
        hist = res.numeric_comparisons[0].histogram
        self.assertEqual(hist.status, "available")
        self.assertEqual(sum(hist.original_counts), 8)
        self.assertEqual(sum(hist.current_counts), 3)
        self.assertAlmostEqual(sum(hist.original_proportions), 1.0, places=12)
        self.assertAlmostEqual(sum(hist.current_proportions), 1.0, places=12)

    def test_constant_and_newly_constant_and_degenerate_iqr(self) -> None:
        df_orig = pd.DataFrame({
            "becomes_const": [1.0, 2.0, 3.0, 4.0, 5.0],
            "degen_iqr": [5.0, 5.0, 5.0, 5.0, 100.0],
        })
        df_curr = pd.DataFrame({
            "becomes_const": [2.0, 2.0, 2.0, 2.0, 2.0],
            "degen_iqr": [5.0, 5.0, 5.0, 5.0, 100.0],
        })
        res = compare_datasets(df_orig, df_curr)
        by_col = {nc.column_display: nc for nc in res.numeric_comparisons}
        self.assertEqual(by_col["becomes_const"].current_std, 0.0)
        self.assertTrue(by_col["degen_iqr"].original_degenerate_zero_iqr)
        codes = {(w.code, w.column) for w in res.advisory_warnings}
        self.assertIn(("NUMERIC_NEWLY_CONSTANT", "becomes_const"), codes)

    def test_large_offset_1e16_precision_and_shift_invariant_wasserstein(self) -> None:
        base = 1e16
        df_orig = pd.DataFrame({"x": [base, base + 2.0, base + 4.0]})
        df_curr = pd.DataFrame({"x": [base + 2.0, base + 4.0, base + 6.0]})
        res = compare_datasets(df_orig, df_curr)
        nc = res.numeric_comparisons[0]
        self.assertEqual(nc.status, "comparable")
        self.assertAlmostEqual(nc.original_std or 0.0, 2.0, places=9)
        self.assertAlmostEqual(nc.current_std or 0.0, 2.0, places=9)
        self.assertAlmostEqual(nc.wasserstein_distance or 0.0, 2.0, places=9)

    def test_unsupported_large_integers_above_2_53(self) -> None:
        big = 2**53 + 10
        df = pd.DataFrame({"big_int": pd.Series([big, big + 1, big + 2], dtype="int64")})
        res = compare_datasets(df, df)
        self.assertEqual(res.status, "ok")
        nc = res.numeric_comparisons[0]
        self.assertEqual(nc.status, "unavailable")
        self.assertIsNotNone(nc.unavailable_reason)
        self.assertIsNone(nc.ks_distance)
        self.assertIsNone(nc.wasserstein_distance)

    def test_overflowing_extreme_floats_never_leak_inf(self) -> None:
        # Case 1: Extreme endpoints match, finite interior shift -> histogram unavailable, exact finite W1 = 1/3
        df_orig = pd.DataFrame({"x": [-1e308, 1e308, 0.0]})
        df_curr = pd.DataFrame({"x": [-1e308, 1e308, 1.0]})
        res = compare_datasets(df_orig, df_curr)
        nc = res.numeric_comparisons[0]
        self.assertEqual(nc.histogram.status, "unavailable")
        self.assertAlmostEqual(nc.wasserstein_distance or 0.0, 1.0 / 3.0, places=9)
        if nc.mean_delta is not None:
            self.assertTrue(math.isfinite(nc.mean_delta))

        # Case 2: Opposing extreme endpoints -> genuinely overflowing width (2e308) -> Wasserstein & histogram unavailable
        df_o2 = pd.DataFrame({"x": [-1e308, -1e308]})
        df_c2 = pd.DataFrame({"x": [1e308, 1e308]})
        res2 = compare_datasets(df_o2, df_c2)
        nc2 = res2.numeric_comparisons[0]
        self.assertEqual(nc2.wasserstein_status, "unavailable")
        self.assertIsNone(nc2.wasserstein_distance)
        self.assertEqual(nc2.histogram.status, "unavailable")
        self.assertIsNone(nc2.mean_delta)


class TestCategoricalAndCorrelationComparison(unittest.TestCase):
    def test_mixed_typed_categories_never_merged_and_known_tvd(self) -> None:
        # [1, "1", True] are 3 distinct typed categories
        df_orig = pd.DataFrame({"mix": pd.Series([1, "1", True, None], dtype="object")})
        df_curr = pd.DataFrame({"mix": pd.Series([1, "1", "1", None], dtype="object")})
        res = compare_datasets(df_orig, df_curr)
        cc = res.categorical_comparisons[0]
        self.assertEqual(cc.original_distinct_count, 3)
        self.assertEqual(cc.current_distinct_count, 2)
        self.assertEqual(cc.categories_removed_count, 1)
        self.assertEqual(cc.categories_introduced_count, 0)
        self.assertEqual(cc.original_nonmissing_count, 3)
        self.assertEqual(cc.current_nonmissing_count, 3)
        self.assertEqual(cc.original_missing_count, 1)
        # Orig shares: 1/3, 1/3, 1/3. Curr shares: 1/3, 2/3, 0.
        # TVD = 0.5 * (|0| + |1/3| + |1/3|) = 1/3
        self.assertAlmostEqual(cc.tvd or -1.0, 1.0 / 3.0, places=12)

    def test_known_tvd_and_high_cardinality_bounded_display(self) -> None:
        orig_vals = [f"cat_{i}" for i in range(30)]
        curr_vals = [f"cat_{i}" for i in range(10)] + ["new_cat"] * 20
        df_orig = pd.DataFrame({"hc": orig_vals})
        df_curr = pd.DataFrame({"hc": curr_vals})
        res = compare_datasets(df_orig, df_curr, config=ComparisonConfig(max_categorical_display_items=5))
        cc = res.categorical_comparisons[0]
        self.assertEqual(len(cc.top_category_changes), 5)
        self.assertEqual(cc.omitted_category_count, 31 - 5)  # 30 orig + 1 new = 31 union
        # TVD over full union: cat_0..9 stay 1/30 each (diff 0); cat_10..29 drop 1/30 each (sum 20/30); new_cat gains 20/30
        # TVD = 0.5 * (20/30 + 20/30) = 2/3
        self.assertAlmostEqual(cc.tvd or -1.0, 2.0 / 3.0, places=12)
        codes = {(w.code, w.column) for w in res.advisory_warnings}
        self.assertIn(("CATEGORICAL_TVD_SHIFT", "hc"), codes)
        self.assertIn(("CATEGORICAL_CARDINALITY_LOSS", "hc"), codes)

    def test_correlation_known_pos_neg_shift_constant_and_min_pairs(self) -> None:
        df_orig = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],  # r = +1.0
            "const": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
            "sparse": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan],  # only 2 valid pairs < 5
        })
        df_curr = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [12.0, 10.0, 8.0, 6.0, 4.0, 2.0],  # r = -1.0
            "const": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
            "sparse": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # now 6 valid pairs -> r = +1.0
        })
        res = compare_datasets(df_orig, df_curr, config=ComparisonConfig(min_correlation_pairs=5))
        assert res.correlation_comparison is not None
        p_map = {(p.col_a, p.col_b): p for p in res.correlation_comparison.pearson_pairs}
        s_map = {(p.col_a, p.col_b): p for p in res.correlation_comparison.spearman_pairs}

        xy_p = p_map[("x", "y")]
        self.assertEqual(xy_p.status, "comparable")
        self.assertAlmostEqual(xy_p.original_r or 0.0, 1.0, places=9)
        self.assertAlmostEqual(xy_p.current_r or 0.0, -1.0, places=9)
        self.assertAlmostEqual(xy_p.signed_delta or 0.0, -2.0, places=9)
        self.assertAlmostEqual(xy_p.abs_delta or 0.0, 2.0, places=9)
        self.assertEqual(xy_p.original_valid_pairs, 6)

        xy_s = s_map[("x", "y")]
        self.assertAlmostEqual(xy_s.original_r or 0.0, 1.0, places=9)
        self.assertAlmostEqual(xy_s.current_r or 0.0, -1.0, places=9)

        # Constant pair unavailable
        xc_p = p_map[("x", "const")]
        self.assertEqual(xc_p.status, "both_unavailable")
        self.assertIsNone(xc_p.signed_delta)

        # Sparse pair: original unavailable, current available -> delta must be None
        xs_p = p_map[("x", "sparse")]
        self.assertEqual(xs_p.status, "original_unavailable")
        self.assertEqual(xs_p.original_valid_pairs, 2)
        self.assertEqual(xs_p.current_valid_pairs, 6)
        self.assertIsNone(xs_p.signed_delta)

        codes = {w.code for w in res.advisory_warnings}
        self.assertIn("CORRELATION_SHIFT", codes)


class TestProvenanceAndSessionLifecycle(unittest.TestCase):
    def test_undo_redo_reset_abandoned_branch_and_cache_key(self) -> None:
        df, identity = load_sample_with_identity("Metro Housing Market", seed=42)
        sess = TransformationSession(df, identity)
        cfg = ComparisonConfig()

        k0 = build_comparison_cache_key(sess.original_fingerprint, sess.current_fingerprint, cfg, sess.active_records)
        sess.apply_operation("drop_duplicates", {"subset": None})
        k1 = build_comparison_cache_key(sess.original_fingerprint, sess.current_fingerprint, cfg, sess.active_records)
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        k2 = build_comparison_cache_key(sess.original_fingerprint, sess.current_fingerprint, cfg, sess.active_records)
        self.assertEqual(len({k0, k1, k2}), 3)

        # Multi-step workflow must NOT claim sum of per-step distinct cells is globally unique
        r2 = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records, config=cfg)
        self.assertEqual(r2.transformation_impact.active_step_count, 2)
        self.assertIsNone(r2.transformation_impact.workflow_unique_changed_cells)

        # Undo -> reflects 1 step only (redo branch excluded)
        sess.undo()
        r1 = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records, config=cfg)
        self.assertEqual(r1.transformation_impact.active_step_count, 1)
        self.assertEqual(
            build_comparison_cache_key(sess.original_fingerprint, sess.current_fingerprint, cfg, sess.active_records),
            k1,
        )

        # Reset -> identical again
        sess.reset_original()
        r0 = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records, config=cfg)
        self.assertTrue(r0.datasets_identical)
        self.assertEqual(r0.transformation_impact.active_step_count, 0)

    def test_contradictory_provenance_and_target_override_warning(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "target": [10.0, np.nan, 30.0]})
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="override_test"))
        sess.apply_operation(
            "impute_missing_values",
            {"numeric_strategy": "median"},
            designated_target="target",
            allow_target_modification=True,
        )

        # Valid provenance -> discloses TARGET_MODIFICATION_OVERRIDE
        r_ok = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records)
        self.assertEqual(r_ok.transformation_impact.provenance_status, "verified")
        self.assertIn("TARGET_MODIFICATION_OVERRIDE", {w.code for w in r_ok.advisory_warnings})

        # Contradictory provenance: pass 0 records when original != current
        r_bad = compare_datasets(sess.original_df, sess.current_df, identity=sess.identity, active_records=[])
        self.assertEqual(r_bad.transformation_impact.provenance_status, "contradictory")
        self.assertIn("PROVENANCE_CONTRADICTORY", {w.code for w in r_bad.advisory_warnings})
        self.assertEqual(len(r_bad.transformation_impact.steps), 0)

    def test_config_validation_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValidationError):
            ComparisonConfig(min_correlation_pairs=2)
        with self.assertRaises(ValidationError):
            ComparisonConfig(warn_ks_distance=1.5)
        with self.assertRaises(ValidationError):
            ComparisonConfig(warn_row_removal_fraction=float("nan"))



class TestEDAM03R1Regressions(unittest.TestCase):
    def test_eda_062_no_input_mutation_and_cow_compatibility(self) -> None:
        for cow_mode in (False, True):
            with pd.option_context("mode.copy_on_write", cow_mode):
                df = pd.DataFrame({
                    "x": [1.0, 2.0, 3.0, 4.0, 5.0, np.inf],
                    "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                })
                before_fp = compute_dataframe_fingerprint(df)
                res_same = compare_datasets(df, df)
                after_fp = compute_dataframe_fingerprint(df)
                self.assertEqual(before_fp, after_fp)
                self.assertTrue(np.isinf(df["x"].iloc[5]))
                assert res_same.correlation_comparison is not None
                pair = res_same.correlation_comparison.pearson_pairs[0]
                self.assertEqual(pair.original_valid_pairs, 5)
                self.assertAlmostEqual(pair.original_r or 0.0, 1.0, places=9)

                # Also verify independent original & current DataFrames
                df_curr = df.copy(deep=True)
                curr_before = compute_dataframe_fingerprint(df_curr)
                res_indep = compare_datasets(df, df_curr)
                self.assertEqual(compute_dataframe_fingerprint(df), before_fp)
                self.assertEqual(compute_dataframe_fingerprint(df_curr), curr_before)
                self.assertEqual(res_indep.status, "ok")

    def test_eda_063_mean_median_delta_and_mixed_magnitude_wasserstein(self) -> None:
        # Part A: exact rational mean & median delta on large-offset arrays
        r_a = compare_datasets(
            pd.DataFrame({"x": [1e16, 1e16 + 2.0]}),
            pd.DataFrame({"x": [1e16, 1e16]}),
        )
        nc_a = r_a.numeric_comparisons[0]
        self.assertAlmostEqual(nc_a.mean_delta or 0.0, -1.0, places=12)
        self.assertAlmostEqual(nc_a.median_delta or 0.0, -1.0, places=12)

        # Part B: mixed-magnitude Wasserstein precision ([-1e16, 0] vs [-1e16, 1])
        r_b = compare_datasets(
            pd.DataFrame({"x": [-1e16, 0.0]}),
            pd.DataFrame({"x": [-1e16, 1.0]}),
        )
        nc_b = r_b.numeric_comparisons[0]
        self.assertAlmostEqual(nc_b.ks_distance or 0.0, 0.5, places=12)
        self.assertAlmostEqual(nc_b.wasserstein_distance or 0.0, 0.5, places=12)

    def test_eda_064_histogram_strictly_increasing_boundaries_match_counts(self) -> None:
        arr = np.array([1e16, 1e16 + 2.0, 1e16 + 4.0], dtype=float)
        df = pd.DataFrame({"x": arr})
        res = compare_datasets(df, df, config=ComparisonConfig(histogram_bins=20))
        hist = res.numeric_comparisons[0].histogram
        self.assertEqual(hist.status, "available")
        edges = np.array(hist.bin_edges, dtype=float)
        # Strictly increasing representable edges
        self.assertTrue(np.all(np.diff(edges) > 0))
        self.assertEqual(hist.effective_bin_count, len(edges) - 1)
        self.assertLess(hist.effective_bin_count, hist.requested_bin_count)
        self.assertIsNotNone(hist.bin_reduction_note)
        # Independently recalculated counts on exported boundaries must match exactly
        expected_counts = tuple(int(v) for v in np.histogram(arr, bins=edges)[0])
        self.assertEqual(hist.original_counts, expected_counts)
        self.assertEqual(hist.current_counts, expected_counts)

        # Empty current side must return None proportions (not fabricated zeros)
        df_orig = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        df_empty_curr = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
        res_empty = compare_datasets(df_orig, df_empty_curr)
        h_empty = res_empty.numeric_comparisons[0].histogram
        self.assertEqual(h_empty.status, "available")
        self.assertIsNotNone(h_empty.original_proportions)
        self.assertIsNone(h_empty.current_proportions)

    def test_eda_065_typed_column_identities_and_categorical_index_dtype(self) -> None:
        df = pd.DataFrame({
            1: [1, 2, 3, 4, 5],
            "1 (int)": [5, 4, 3, 2, 1],
        })
        res = compare_datasets(df, df)
        assert res.correlation_comparison is not None
        p_pair = res.correlation_comparison.pearson_pairs[0]
        s_pair = res.correlation_comparison.spearman_pairs[0]
        self.assertNotEqual(p_pair.col_a_id, p_pair.col_b_id)
        self.assertAlmostEqual(p_pair.original_r or 0.0, -1.0, places=9)
        self.assertAlmostEqual(s_pair.original_r or 0.0, -1.0, places=9)

        # Config fingerprint must distinguish typed column labels with identical display strings
        fp_int = ComparisonConfig(selected_correlation_columns=(1,)).config_fingerprint()
        fp_str = ComparisonConfig(selected_correlation_columns=("1 (int)",)).config_fingerprint()
        self.assertNotEqual(fp_int, fp_str)

        # Categorical category index dtype change (int64 vs uint64) must be detected
        cat_a = pd.DataFrame({"x": pd.Categorical([1, 2], categories=pd.Index([1, 2], dtype="int64"))})
        cat_b = pd.DataFrame({"x": pd.Categorical([1, 2], categories=pd.Index([1, 2], dtype="uint64"))})
        r_cat = compare_datasets(cat_a, cat_b)
        assert r_cat.schema_comparison is not None
        self.assertIn("x", r_cat.schema_comparison.dtype_changed_columns)
        self.assertIn("x", r_cat.schema_comparison.categorical_metadata_changed_columns)
        diff_x = r_cat.schema_comparison.column_diffs[0]
        self.assertIn("int64 -> uint64", diff_x.categorical_metadata_note or "")

    def test_eda_066_true_finite_counts_and_nullable_empty_category_shares(self) -> None:
        big = 2**53 + 10
        df_big = pd.DataFrame({"big": pd.Series([big, big + 1, big + 2], dtype="int64")})
        r_big = compare_datasets(df_big, df_big)
        nc = r_big.numeric_comparisons[0]
        self.assertEqual(nc.status, "unavailable")
        self.assertEqual(nc.original_finite_count, 3)
        self.assertEqual(nc.current_finite_count, 3)

        df_orig = pd.DataFrame({"x": ["a", "b"]})
        df_curr = pd.DataFrame({"x": pd.Series([None, None], dtype=object)})
        r_cat = compare_datasets(df_orig, df_curr)
        cc = r_cat.categorical_comparisons[0]
        self.assertEqual(cc.tvd_status, "unavailable")
        self.assertIsNone(cc.tvd)
        self.assertEqual(len(cc.top_category_changes), 2)
        for ch in cc.top_category_changes:
            self.assertAlmostEqual(ch.original_share or 0.0, 0.5, places=12)
            self.assertIsNone(ch.current_share)
            self.assertIsNone(ch.share_delta)

    def test_eda_067_complete_cache_identity_and_provenance_invariant_checks(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan], "y": [3.0, 4.0, 5.0]})
        sa = TransformationSession(df, build_in_memory_identity(df, display_name="sess_a"))
        sa.apply_operation("impute_missing_values", {"numeric_strategy": "median"})

        sb = TransformationSession(df, build_in_memory_identity(df, display_name="sess_a"))
        sb.apply_operation(
            "impute_missing_values",
            {"numeric_strategy": "median"},
            designated_target="x",
            allow_target_modification=True,
        )

        cfg = ComparisonConfig()
        ka = build_comparison_cache_key(
            sa.original_fingerprint, sa.current_fingerprint, cfg, sa.active_records, dataset_name="sess_a"
        )
        kb = build_comparison_cache_key(
            sb.original_fingerprint, sb.current_fingerprint, cfg, sb.active_records, dataset_name="sess_a"
        )
        kc = build_comparison_cache_key(
            sa.original_fingerprint, sa.current_fingerprint, cfg, sa.active_records, dataset_name="renamed"
        )
        self.assertEqual(len({ka, kb, kc}), 3)

        # Tampered record metadata must be rejected as contradictory
        bad_record = dataclasses.replace(sa.active_records[0], changed_cells=999, input_rows=999)
        r_bad = compare_datasets(sa.original_df, sa.current_df, identity=sa.identity, active_records=[bad_record])
        self.assertEqual(r_bad.transformation_impact.provenance_status, "contradictory")
        self.assertEqual(len(r_bad.transformation_impact.steps), 0)
        self.assertIn("PROVENANCE_CONTRADICTORY", {w.code for w in r_bad.advisory_warnings})

    def test_eda_068_conservative_missingness_attribution(self) -> None:
        # Complete-row deduplication + median imputation -> attribution is imputation, NOT mixed
        df = pd.DataFrame({"x": [1.0, 1.0, 2.0, np.nan]})
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="attr_test"))
        sess.apply_operation("drop_duplicates", {})
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        res = compare_datasets(
            sess.original_df, sess.current_df, identity=sess.identity, active_records=sess.active_records
        )
        mc = res.missingness_comparison[0]
        self.assertEqual(mc.attribution, "imputation")
        self.assertIn("did not reduce missing count", mc.attribution_note)

        # True mixed case: duplicate row with NaN removed + remaining NaN imputed
        df_mix = pd.DataFrame({"x": [np.nan, np.nan, 1.0, 2.0], "y": [10.0, 10.0, 20.0, 30.0]})
        sess_mix = TransformationSession(df_mix, build_in_memory_identity(df_mix, display_name="mix_test"))
        sess_mix.apply_operation("drop_duplicates", {})
        sess_mix.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
        res_mix = compare_datasets(
            sess_mix.original_df, sess_mix.current_df, identity=sess_mix.identity, active_records=sess_mix.active_records
        )
        mc_mix = next(m for m in res_mix.missingness_comparison if m.column_display == "x")
        self.assertEqual(mc_mix.attribution, "mixed_imputation_and_row_removal")


    def test_eda_069_histogram_plotting_coordinate_collision_fallback(self) -> None:
        df = pd.DataFrame({"x": [1e16 + i * 2 for i in range(5)]})
        res = compare_datasets(df, df, config=ComparisonConfig(histogram_normalize=False))
        hist = res.numeric_comparisons[0].histogram
        self.assertEqual(hist.effective_bin_count, 4)
        self.assertEqual(hist.original_counts, (1, 1, 1, 2))

        spec = build_histogram_plot_spec(hist)
        self.assertEqual(spec.coordinate_mode, "ordinal_intervals")
        self.assertEqual(spec.x_values, (0, 1, 2, 3))
        self.assertEqual(len(set(spec.x_values)), 4)
        self.assertEqual(len(set(spec.interval_labels)), 4)
        self.assertEqual(spec.original_values, (1, 1, 1, 2))
        self.assertEqual(spec.current_values, (1, 1, 1, 2))
        self.assertTrue(spec.interval_labels[0].endswith(")"))
        self.assertTrue(spec.interval_labels[-1].endswith("]"))
        self.assertIsNotNone(spec.axis_disclosure)

        # Empty current side preserves None normalized proportions in plot spec
        df_o = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        df_c = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
        h_emp = compare_datasets(df_o, df_c, config=ComparisonConfig(histogram_normalize=True)).numeric_comparisons[0].histogram
        spec_emp = build_histogram_plot_spec(h_emp)
        self.assertEqual(spec_emp.coordinate_mode, "numeric_centers")
        self.assertIsNotNone(spec_emp.original_values)
        self.assertIsNone(spec_emp.current_values)

    def test_eda_070_ambiguous_typed_column_missingness_attribution(self) -> None:
        df = pd.DataFrame({
            1: [np.nan, np.nan, 1.0, 2.0],
            "1": [10.0, 10.0, np.nan, np.nan],
        })
        sess = TransformationSession(df, build_in_memory_identity(df, display_name="eda070_test"))
        sess.apply_operation("drop_duplicates", {})
        sess.apply_operation("impute_missing_values", {"numeric_strategy": "median"})

        res = compare_datasets(
            sess.original_df,
            sess.current_df,
            active_records=sess.active_records,
        )
        miss_by_id = {m.column_id: m for m in res.missingness_comparison}
        int_m = miss_by_id["int:1"]
        str_m = miss_by_id["str:1"]

        self.assertEqual(int_m.original_missing, 2)
        self.assertEqual(int_m.current_missing, 0)
        self.assertEqual(str_m.original_missing, 2)
        self.assertEqual(str_m.current_missing, 0)

        self.assertEqual(int_m.attribution, "uncertain_ambiguous_column_metadata")
        self.assertEqual(str_m.attribution, "uncertain_ambiguous_column_metadata")
        self.assertNotIn("filled 2", int_m.attribution_note)
        self.assertNotIn("did not reduce missing count", int_m.attribution_note)


if __name__ == "__main__":
    unittest.main()

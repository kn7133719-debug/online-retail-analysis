"""Tiny hand-calculated fixtures test definitions; they are never used as results."""
import hashlib
import unittest

import pandas as pd

from retail_analysis.download import verify_bytes
from retail_analysis.metrics import analyze, build_orders, customer_metrics, prepare_lines


def line(invoice, date, quantity, price, customer="1", stock="ITEM"):
    return {"InvoiceNo": invoice, "StockCode": stock, "Description": "product",
            "Quantity": quantity, "InvoiceDate": date, "UnitPrice": price,
            "CustomerID": customer, "Country": "United Kingdom"}


def sample():
    return pd.DataFrame([
        line("100", "2020-01-01 09:00", 2, 10),
        line("100", "2020-01-01 09:00", 1, 5),
        line("101", "2020-01-15 09:00", 1, 5),
        line("102", "2020-02-10 09:00", 1, 10),
        line("103", "2020-02-10 09:00", 1, 4, None),
        line("C100", "2020-01-15 09:00", -1, 10),
        line("104", "2020-01-16 09:00", -2, 5),
        line("105", "2020-01-16 09:00", 1, 0),
        line("106", "not a date", 1, 4),
        line("107", "2020-01-16 09:00", 1, 4, stock=None),
        line(None, "2020-01-16 09:00", 1, 4),
    ])


class IntegrityTests(unittest.TestCase):
    def test_checksum_and_size_must_both_match(self):
        content = b"archive bytes"
        digest = hashlib.sha256(content).hexdigest()
        self.assertEqual(verify_bytes(content, len(content), digest), digest)
        with self.assertRaisesRegex(ValueError, "size"):
            verify_bytes(content, len(content) + 1, digest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_bytes(content, len(content), "0" * 64)


class CleaningTests(unittest.TestCase):
    def test_overlapping_flags_and_exclusive_reconciliation(self):
        clean, flags, disposition = prepare_lines(sample())
        flags = flags.set_index("flag")["rows"]
        disposition = disposition.set_index("disposition")["rows"]
        self.assertEqual(len(clean), 5)
        self.assertEqual(int(flags["cancellation_invoice_C"]), 1)
        self.assertEqual(int(flags["negative_quantity"]), 2)  # overlaps cancellation
        self.assertEqual(int(flags["missing_customer_id"]), 1)
        self.assertEqual(int(disposition["included"]), 5)
        self.assertEqual(int(disposition.sum()), 11)
        self.assertEqual(int(disposition["cancellation_invoice_C"]), 1)
        self.assertEqual(int(disposition["nonpositive_or_invalid_quantity"]), 1)
        self.assertEqual(int(disposition["nonpositive_or_invalid_unit_price"]), 1)
        self.assertEqual(int(disposition["invalid_or_missing_date"]), 1)
        self.assertEqual(int(disposition["missing_stock_code"]), 1)
        self.assertEqual(int(disposition["missing_invoice"]), 1)

    def test_exact_duplicates_are_flagged_but_retained(self):
        original = pd.DataFrame([line("1", "2020-01-01", 1, 2)])
        clean, flags, _ = prepare_lines(pd.concat([original, original], ignore_index=True))
        self.assertEqual(len(clean), 2)
        self.assertEqual(flags.set_index("flag").loc["exact_duplicate_rows_after_first_retained", "rows"], 1)

    def test_positive_cancellation_and_nonfinite_values_are_excluded(self):
        frame = pd.DataFrame([line("c01", "2020-01-01", 1, 2),
                              line("02", "2020-01-01", float("inf"), 2),
                              line("03", "2020-01-01", 1, -1),
                              line("04", "2020-01-01", 1, 2)])
        clean, flags, _ = prepare_lines(frame)
        self.assertEqual(clean["InvoiceNo"].tolist(), ["04"])
        flags = flags.set_index("flag")["rows"]
        self.assertEqual(flags["cancellation_invoice_C"], 1)
        self.assertEqual(flags["missing_or_nonfinite_quantity"], 1)
        self.assertEqual(flags["negative_unit_price"], 1)

    def test_conflicting_customer_ids_are_not_assigned(self):
        frame = pd.DataFrame([line("1", "2020-01-01", 1, 2, "1"),
                              line("1", "2020-01-01", 1, 3, "2"),
                              line("2", "2020-01-02", 1, 4, None)])
        clean, _, _ = prepare_lines(frame)
        orders = build_orders(clean).set_index("InvoiceNo")
        self.assertEqual(orders.loc["1", "gross_turnover_gbp"], 5)
        self.assertTrue(pd.isna(orders.loc["1", "customer_id"]))
        self.assertTrue(pd.isna(orders.loc["2", "customer_id"]))


class MetricTests(unittest.TestCase):
    def test_entire_order_is_assigned_to_earliest_line_month(self):
        data = pd.DataFrame([line("1", "2020-01-31 23:59", 1, 2),
                             line("1", "2020-02-01 00:01", 1, 3)])
        summary, tables = analyze(data)
        self.assertEqual(summary["invoices_spanning_multiple_calendar_months"], 1)
        self.assertEqual(summary["orders"], 1)
        monthly = tables["monthly_metrics"]
        self.assertEqual(monthly["month"].tolist(), ["2020-01"])
        self.assertEqual(monthly.loc[0, "gross_turnover_gbp"], 5)

    def test_order_grain_monthly_totals_and_repeat(self):
        summary, tables = analyze(sample())
        m = tables["monthly_metrics"].set_index("month")
        self.assertEqual(summary["orders"], 4)
        self.assertEqual(summary["identified_orders"], 3)
        self.assertEqual(summary["unidentified_or_conflicting_orders"], 1)
        self.assertAlmostEqual(summary["gross_turnover_gbp"], 44)
        self.assertAlmostEqual(summary["aov_gbp"], 11)
        self.assertEqual(m.loc["2020-01", "orders"], 2)
        self.assertEqual(m.loc["2020-01", "gross_turnover_gbp"], 30)
        self.assertEqual(m.loc["2020-01", "aov_gbp"], 15)
        self.assertEqual(m.loc["2020-01", "returning_customer_share_pct"], 0)
        self.assertEqual(m.loc["2020-02", "gross_turnover_gbp"], 14)
        self.assertEqual(m.loc["2020-02", "aov_gbp"], 7)
        self.assertEqual(m.loc["2020-02", "returning_customer_share_pct"], 100)
        self.assertFalse(m.loc["2020-01", "partial_calendar_month"])
        self.assertTrue(m.loc["2020-02", "partial_calendar_month"])
        self.assertEqual(summary["repeat_customers_30d"], 1)

    def test_30_day_endpoint_and_right_censoring(self):
        rows = [line("1", "2020-01-01 09:00", 1, 1, "A"),
                line("2", "2020-01-31 09:00", 1, 1, "A"),  # exactly 30 days
                line("3", "2020-01-02 09:00", 1, 1, "B"),  # not mature
                line("4", "2020-01-01 09:00", 1, 1, "C"),
                line("5", "2020-01-01 09:00", 1, 1, "C")]  # distinct invoice, same timestamp
        clean, _, _ = prepare_lines(pd.DataFrame(rows))
        monthly, people, cohorts = customer_metrics(build_orders(clean), pd.Timestamp("2020-01-31 09:00"))
        people = people.set_index("customer_id")
        self.assertTrue(people.loc["A", "repeat_within_30d"])
        self.assertTrue(people.loc["A", "mature_30d"])
        self.assertFalse(people.loc["B", "mature_30d"])
        self.assertTrue(people.loc["C", "repeat_within_30d"])
        self.assertEqual(cohorts.loc[0, "all_observed_first_customers"], 3)
        self.assertEqual(cohorts.loc[0, "eligible_customers"], 2)
        self.assertEqual(cohorts.loc[0, "repeat_customers_30d"], 2)
        # Multiple invoices in the same month do not constitute prior-month repeat.
        self.assertEqual(monthly.loc[0, "returning_customers_prior_month"], 0)


if __name__ == "__main__":
    unittest.main()

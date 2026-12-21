"""
Local CSV/Excel dataset ingestion and deterministic sample dataset generators (EDA-M01-R1).
Uses Pandas and NumPy exclusively — zero network or external API dependencies.
"""

from __future__ import annotations

from typing import BinaryIO
import zipfile

import numpy as np
import pandas as pd

from src.validation import ValidationError


SAMPLE_DATASETS = {
    "Metro Housing Market": "Synthetic real-estate transactions with property_id, missing values, duplicates, outliers, and skewed lot acreage.",
    "SaaS Customer Churn": "Subscription behavioral metrics with account_id for binary classification and churn modeling.",
    "Clinical Biomarkers": "Physiological lab panel with patient_id, right-skewed CRP measurements, and three risk tiers.",
}


def _deduplicate_column_names(columns: list[str]) -> list[str]:
    """
    Ensure every column header is non-empty and globally unique while preserving order (EDA-012).
    Pre-reserves existing stripped headers so generated suffixes never collide with later columns
    (e.g., `["a", " a", "a_1"]` -> `["a", "a_2", "a_1"]`).
    """
    bases = [str(raw).strip() or f"unnamed_{idx}" for idx, raw in enumerate(columns)]
    reserved = set(bases)
    used: set[str] = set()
    cleaned: list[str] = []

    for base in bases:
        if base not in used:
            cleaned.append(base)
            used.add(base)
        else:
            suffix = 1
            while True:
                candidate = f"{base}_{suffix}"
                if candidate not in used and candidate not in reserved:
                    cleaned.append(candidate)
                    used.add(candidate)
                    break
                suffix += 1
    return cleaned


def load_uploaded_file(uploaded_file: BinaryIO) -> pd.DataFrame:
    """Load an uploaded .csv or .xlsx file into a Pandas DataFrame with actionable errors."""
    filename = getattr(uploaded_file, "name", "").lower()

    if filename.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            try:
                df = pd.read_csv(uploaded_file, encoding="latin-1")
            except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, OSError) as exc:
                raise ValidationError(f"Could not parse CSV file '{filename}': {exc}") from exc
        except pd.errors.EmptyDataError as exc:
            raise ValidationError("The uploaded CSV file is empty or contains no header row.") from exc
        except (pd.errors.ParserError, ValueError, OSError) as exc:
            raise ValidationError(f"Malformed CSV file '{filename}': {exc}") from exc
    elif filename.endswith(".xlsx"):
        try:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        except (zipfile.BadZipFile, ValueError, OSError, KeyError) as exc:
            raise ValidationError(
                f"Could not read Excel (.xlsx) file '{filename}'. Ensure it is a valid, uncorrupted .xlsx workbook: {exc}"
            ) from exc
    elif filename.endswith(".xls"):
        raise ValidationError(
            "Legacy .xls files are not supported because openpyxl only reads modern .xlsx workbooks. "
            "Convert the file to .xlsx or .csv and upload again."
        )
    else:
        raise ValidationError("Unsupported file format. Please upload a .csv or .xlsx file.")

    if df.empty or len(df.columns) == 0:
        raise ValidationError("The uploaded file contains no readable rows or columns.")

    df.columns = _deduplicate_column_names(list(df.columns))
    return df


def load_sample_dataset(name: str, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic local datasets with realistic identifiers and data-quality defects."""
    rng = np.random.default_rng(seed)

    if name == "SaaS Customer Churn":
        n = 240
        account_id = [f"ACC-{1000 + i}" for i in range(n)]
        tenure = rng.integers(1, 60, size=n).astype(float)
        monthly_spend = np.round(rng.lognormal(mean=4.2, sigma=0.65, size=n), 2)
        support_tickets = rng.poisson(lam=2.4, size=n).astype(float)
        weekly_logins = np.clip(rng.normal(loc=11, scale=4.5, size=n), 0, 35).round(1)
        plan = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])

        churn_logit = (
            -1.6
            + 0.42 * support_tickets
            - 0.045 * tenure
            - 0.14 * weekly_logins
            + np.where(plan == "Starter", 0.7, -0.3)
        )
        churn_prob = 1.0 / (1.0 + np.exp(-churn_logit))
        churned = np.where(rng.random(n) < churn_prob, "Yes", "No")

        df = pd.DataFrame({
            "account_id": account_id,
            "tenure_months": tenure,
            "monthly_spend_usd": monthly_spend,
            "support_tickets": support_tickets,
            "weekly_logins": weekly_logins,
            "plan_tier": plan,
            "churned": churned,
        })
        df.loc[[5, 22, 74, 118, 190], "monthly_spend_usd"] = np.nan
        df.loc[[12, 88, 145], "weekly_logins"] = np.nan
        df.loc[[33, 160], "plan_tier"] = np.nan
        df.loc[[19, 102], "monthly_spend_usd"] = [2850.0, 3420.0]
        df.loc[[64], "support_tickets"] = 24.0
        df = pd.concat([df, df.iloc[[3, 14, 29, 51, 87]]], ignore_index=True)
        return df

    if name == "Clinical Biomarkers":
        n = 220
        patient_id = np.arange(5001, 5001 + n, dtype=int)
        age = rng.integers(24, 82, size=n).astype(float)
        bmi = np.round(rng.normal(26.5, 4.8, size=n), 1)
        systolic_bp = np.round(98 + 0.55 * age + 0.9 * (bmi - 24) + rng.normal(0, 9.5, size=n), 1)
        crp_mg_l = np.round(rng.lognormal(mean=0.6, sigma=0.95, size=n), 2)
        cholesterol = np.round(165 + 0.6 * age + 1.8 * (bmi - 25) + rng.normal(0, 22, size=n), 1)
        risk_score = (
            0.03 * age
            + 0.04 * (systolic_bp - 115)
            + 0.35 * np.log1p(crp_mg_l)
            + 0.015 * (cholesterol - 180)
        )
        risk_group = np.where(risk_score > 2.3, "High Risk", np.where(risk_score > 1.2, "Moderate", "Low Risk"))

        df = pd.DataFrame({
            "patient_id": patient_id,
            "patient_age": age,
            "bmi": bmi,
            "systolic_bp": systolic_bp,
            "crp_mg_l": crp_mg_l,
            "cholesterol_mg_dl": cholesterol,
            "risk_group": risk_group,
        })
        df.loc[[8, 41, 93, 154], "crp_mg_l"] = np.nan
        df.loc[[17, 79, 132], "cholesterol_mg_dl"] = np.nan
        df.loc[[44, 180], "crp_mg_l"] = [68.4, 82.1]
        df = pd.concat([df, df.iloc[[6, 25, 70, 111]]], ignore_index=True)
        return df

    # Default: Metro Housing Market
    n = 250
    property_id = np.arange(10001, 10001 + n, dtype=int)
    sqft = np.round(rng.normal(1850, 520, size=n).clip(650, 4200), 0)
    bedrooms = np.clip(np.round(sqft / 620 + rng.normal(0, 0.55, size=n)), 1, 6)
    lot_acres = np.round(rng.lognormal(mean=-1.4, sigma=0.85, size=n), 3)
    age_years = rng.integers(1, 75, size=n).astype(float)
    transit_score = np.round(rng.normal(62, 18, size=n).clip(12, 98), 1)
    district = rng.choice(["Northside", "Harborview", "Midtown", "Westgate"], size=n, p=[0.30, 0.25, 0.25, 0.20])
    district_premium = np.select(
        [district == "Harborview", district == "Midtown", district == "Northside"],
        [85000, 55000, 20000],
        default=0,
    )
    sale_price = np.round(
        85000
        + 215 * sqft
        + 18000 * bedrooms
        + 42000 * np.log1p(lot_acres)
        - 1350 * age_years
        + 1450 * transit_score
        + district_premium
        + rng.normal(0, 28000, size=n),
        -2,
    )

    df = pd.DataFrame({
        "property_id": property_id,
        "sqft_living": sqft,
        "bedrooms": bedrooms,
        "lot_acres": lot_acres,
        "home_age_years": age_years,
        "transit_score": transit_score,
        "district": district,
        "sale_price": sale_price,
    })
    df.loc[[4, 18, 53, 109, 174, 211], "sqft_living"] = np.nan
    df.loc[[9, 47, 130, 198], "transit_score"] = np.nan
    df.loc[[27, 84, 162], "district"] = np.nan
    df.loc[[15, 92, 204], "sale_price"] = [1950000.0, 2480000.0, 2120000.0]
    df.loc[[38, 141], "lot_acres"] = [14.5, 19.2]
    df = pd.concat([df, df.iloc[[2, 11, 24, 66, 95, 140]]], ignore_index=True)
    return df

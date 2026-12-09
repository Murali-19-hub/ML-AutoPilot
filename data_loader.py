"""Dataset loading utilities and built-in sample datasets for ML AutoPilot."""

import io
import json
import os
import sqlite3
import tempfile
import zipfile
import numpy as np
import pandas as pd
import streamlit as st

SUPPORTED_TYPES = [
    "csv", "tsv", "txt", "xlsx", "xls", "xlsm", "json", "jsonl", "ndjson",
    "parquet", "feather", "dta", "sas7bdat", "xml", "db", "sqlite", "sqlite3",
    "zip", "pdf", "docx", "sav", "arff",
]


def _pick_option(label: str, options: list, **kwargs):
    """Render a uniquely keyed selectbox for multi-sheet/table uploads."""
    prefix = st.session_state.get("upload_key_prefix", "up_")
    return st.selectbox(label, options, key=f"{prefix}{label}", **kwargs)


def load_dataset_bytes(filename: str, data: bytes) -> pd.DataFrame:
    """Parse uploaded dataset bytes into a pandas DataFrame across common formats."""
    ext = filename.lower().rsplit(".", 1)[-1]
    buf = io.BytesIO(data)

    if ext in ("csv", "tsv", "txt"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")

    if ext in ("xlsx", "xls", "xlsm"):
        book = pd.ExcelFile(buf)
        sheet = book.sheet_names[0] if len(book.sheet_names) == 1 else _pick_option("Excel Sheet", book.sheet_names)
        return book.parse(sheet)

    if ext in ("jsonl", "ndjson"):
        return pd.read_json(buf, lines=True)

    if ext == "json":
        obj = json.loads(data.decode("utf-8-sig"))
        if isinstance(obj, dict):
            list_keys = [k for k, v in obj.items() if isinstance(v, list)]
            if list_keys:
                picked = list_keys[0] if len(list_keys) == 1 else _pick_option("JSON Record List", list_keys)
                obj = obj[picked]
            else:
                return pd.DataFrame(obj)
        return pd.json_normalize(obj)

    if ext == "parquet":
        return pd.read_parquet(buf)

    if ext == "feather":
        return pd.read_feather(buf)

    if ext == "dta":
        return pd.read_stata(buf)

    if ext == "sas7bdat":
        return pd.read_sas(buf, format="sas7bdat", encoding="utf-8")

    if ext == "arff":
        import arff
        parsed = arff.loads(data.decode("utf-8", "replace"))
        return pd.DataFrame(parsed["data"], columns=[attr[0] for attr in parsed["attributes"]])

    if ext == "xml":
        try:
            from defusedxml.ElementTree import fromstring
            fromstring(data)
        except ImportError:
            pass
        return pd.read_xml(buf)

    if ext in ("sav", "db", "sqlite", "sqlite3"):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"dataset.{ext}")
            with open(path, "wb") as fh:
                fh.write(data)
            if ext == "sav":
                import pyreadstat
                return pyreadstat.read_sav(path)[0]
            con = sqlite3.connect(path)
            try:
                tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                if not tables:
                    raise ValueError("No tables found in SQLite database.")
                picked = tables[0] if len(tables) == 1 else _pick_option("SQLite Table", tables)
                safe_table = picked.replace('"', '""')
                return pd.read_sql(f'SELECT * FROM "{safe_table}"', con)
            finally:
                con.close()

    if ext == "zip":
        with zipfile.ZipFile(buf) as zf:
            items = {
                info.filename: info
                for info in zf.infolist()
                if info.filename.lower().rsplit(".", 1)[-1] in SUPPORTED_TYPES
                and not info.filename.lower().endswith(".zip")
            }
            if not items:
                raise ValueError("No supported dataset found inside this ZIP archive.")
            names = list(items)
            picked = names[0] if len(names) == 1 else _pick_option("File inside ZIP", names)
            if items[picked].file_size > 200e6 or items[picked].flag_bits & 1:
                raise ValueError("Selected archive entry is encrypted or exceeds 200 MB.")
            return load_dataset_bytes(picked, zf.read(picked))

    if ext in ("pdf", "docx"):
        if ext == "pdf":
            import pdfplumber
            with pdfplumber.open(buf) as doc:
                tables = [tbl for page in doc.pages for tbl in page.extract_tables()]
        else:
            import docx
            tables = [[[cell.text for cell in row.cells] for row in tbl.rows] for tbl in docx.Document(buf).tables]
        if not tables:
            raise ValueError("No structured tables were found in this document.")
        idx = 0 if len(tables) == 1 else _pick_option(
            "Extracted Table",
            list(range(len(tables))),
            format_func=lambda i: f"Table {i + 1}",
        )
        raw = tables[idx]
        df = pd.DataFrame(raw[1:], columns=raw[0]).replace("", np.nan)
        for col_idx in range(df.shape[1]):
            try:
                df.isetitem(col_idx, pd.to_numeric(df.iloc[:, col_idx]))
            except (ValueError, TypeError):
                pass
        return df

    raise ValueError(f"Unsupported file extension: .{ext}")


def load_sample_dataset(kind: str) -> tuple[pd.DataFrame, str]:
    """Generate clean, realistic sample datasets for Classification and Regression demos."""
    rng = np.random.default_rng(42)
    n = 1000

    if kind == "credit":
        age = rng.integers(21, 65, n)
        gender = rng.choice(["Male", "Female"], n)
        income = rng.integers(25000, 150000, n).astype(float)
        loan_amount = (income * rng.uniform(0.05, 0.35, n)).round()
        credit_score = np.clip((680 + (income - 75000) / 1400 - (loan_amount / income) * 260 + rng.normal(0, 35, n)).round(), 350, 850)
        risk_signal = (loan_amount / income) * 1.45 - (credit_score - 600) / 480 + rng.normal(0, 0.09, n)
        default = np.where(risk_signal > 0.25, "Yes", "No")
        df = pd.DataFrame(
            {
                "age": age,
                "gender": gender,
                "income": income,
                "loan_amount": loan_amount,
                "credit_score": credit_score,
                "default": default,
            }
        )
        # Inject a small realistic number of missing entries so Cleaning & Imputation are demonstrable
        miss_income = rng.choice(n, size=18, replace=False)
        miss_score = rng.choice(n, size=12, replace=False)
        df.loc[miss_income, "income"] = np.nan
        df.loc[miss_score, "credit_score"] = np.nan
        return df, "credit_sample.csv"

    if kind == "house":
        area_sqft = rng.integers(650, 4200, n)
        bedrooms = rng.integers(1, 6, n)
        bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, 5)
        house_age = rng.integers(0, 48, n)
        city = rng.choice(["Metro North", "Bayview", "Tech Park"], n)
        city_bonus = np.where(city == "Bayview", 48000, np.where(city == "Tech Park", 32000, 0))
        price = (
            area_sqft * 155
            + bedrooms * 14500
            + bathrooms * 9500
            - house_age * 1100
            + city_bonus
            + rng.normal(0, 18500, n)
        ).round()
        df = pd.DataFrame(
            {
                "area_sqft": area_sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "house_age": house_age,
                "city": city,
                "price": price,
            }
        )
        miss_age = rng.choice(n, size=14, replace=False)
        df.loc[miss_age, "house_age"] = np.nan
        return df, "house_prices_sample.csv"

    # Customer Churn sample
    tenure_months = rng.integers(1, 72, n)
    monthly_charges = rng.uniform(24, 118, n).round(2)
    support_tickets = rng.poisson(1.8, n)
    contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], n, p=[0.52, 0.26, 0.22])
    autopay = rng.choice(["Yes", "No"], n, p=[0.58, 0.42])
    contract_risk = np.where(contract_type == "Month-to-Month", 0.35, np.where(contract_type == "One Year", 0.05, -0.15))
    churn_score = (
        contract_risk
        + (monthly_charges - 60) / 140
        + support_tickets * 0.14
        - tenure_months / 95
        + np.where(autopay == "No", 0.15, -0.05)
        + rng.normal(0, 0.14, n)
    )
    churn = np.where(churn_score > 0.28, "Yes", "No")
    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "autopay": autopay,
            "churn": churn,
        }
    )
    return df, "customer_churn_sample.csv"

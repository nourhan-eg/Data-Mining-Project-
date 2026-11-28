import pandas as pd
import config


def clean_retail(df: pd.DataFrame) -> pd.DataFrame:
    """تنضيف داتا Online Retail: حذف الفواتير الملغاة (InvoiceNo بيبدأ بـ C)،
    الصفوف ناقصة Description/CustomerID، والكميات السالبة أو الصفرية"""
    df = df.copy()
    n_before = df["InvoiceNo"].nunique()

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[df["Quantity"] > 0]

    df["Description"] = df["Description"].str.strip()
    df = df.reset_index(drop=True)

    print(f"[clean_retail] rows: {len(df)} | invoices: {n_before} -> {df['InvoiceNo'].nunique()}")
    return df
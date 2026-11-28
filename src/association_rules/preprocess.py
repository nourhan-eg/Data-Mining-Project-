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

def build_basket(df: pd.DataFrame, min_invoices: int = 5) -> pd.DataFrame:
    """بناء الـ basket matrix: صف = InvoiceNo، عمود = Description، قيمة = 0/1.
    المنتجات اللي بتظهر في أقل من min_invoices فاتورة بتتشال."""
    basket = pd.crosstab(df["InvoiceNo"], df["Description"])
    basket = (basket > 0).astype(int)

    keep = basket.columns[basket.sum() >= min_invoices]
    basket = basket[keep]

    basket = basket[basket.sum(axis=1) > 0]

    config.CLEAN_RETAIL_BASKET.parent.mkdir(parents=True, exist_ok=True)
    basket.to_csv(config.CLEAN_RETAIL_BASKET)

    print(f"[build_basket] shape: {basket.shape} | saved to {config.CLEAN_RETAIL_BASKET}")
    return basket



def top_items_summary(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """جدول أكتر المنتجات مبيعًا (بعدد الفواتير اللي ظهر فيها المنتج)"""
    top = (
        df.groupby("Description")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    top.columns = ["Description", "n_invoices"]
    return top
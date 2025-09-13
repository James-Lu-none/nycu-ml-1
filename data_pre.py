import pandas as pd

def roc_to_ad(roc_str):
    if pd.isna(roc_str):
        return pd.NaT
    roc_str = str(roc_str).zfill(7)
    roc_year = int(roc_str[:3]) + 1911
    month = int(roc_str[3:5])
    day = int(roc_str[5:7])
    return pd.to_datetime(f"{roc_year}-{month}-{day}", errors="coerce")

testdata_path = './test-reindex-test-v2.xlsx'

df = pd.read_excel(testdata_path, nrows=30)
df.columns = df.columns.str.strip()


df["交易年月日"] = df["交易年月日"].apply(roc_to_ad)
df["year"] = df["交易年月日"].dt.year
df["month"] = df["交易年月日"].dt.month
df["weekday"] = df["交易年月日"].dt.weekday
df = df.drop(columns=["交易年月日"])

df.to_csv('./test-reindex-test-v2-pre.csv', index=False)
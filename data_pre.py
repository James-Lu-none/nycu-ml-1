import pandas as pd

def roc_to_ad(roc_int):
    if not str(roc_int).isdigit() or len(str(roc_int)) != 7:
        return pd.NaT
    roc_str = str(int(roc_int)).zfill(7)
    year = int(roc_str[:3]) + 1911
    month = int(roc_str[3:5])
    day = int(roc_str[5:7])
    return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")

traindata_path = './train-v2.xlsx'

df = pd.read_excel(traindata_path, nrows=30)
df.columns = df.columns.str.strip()

df["交易年月日"] = df["交易年月日"].apply(roc_to_ad)
df["year"] = df["交易年月日"].dt.year
df["month"] = df["交易年月日"].dt.month
df["weekday"] = df["交易年月日"].dt.weekday
df = df.drop(columns=["交易年月日"])

df["都市土地使用分區"] = df["都市土地使用分區"].map({"有": 1, "無": 0})

num_cols = [
    "土地移轉總面積平方公尺",
    "建物移轉總面積平方公尺",
    "建物現況格局-房",
    "建物現況格局-廳",
    "建物現況格局-衛",
    "車位移轉總面積平方公尺"
]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

# Handle categorical yes/no fields
df["建物現況格局-隔間"] = df["建物現況格局-隔間"].map({"有": 1, "無": 0})
df["有無管理組織"] = df["有無管理組織"].map({"有": 1, "無": 0})

# Fill NaN in text/categorical fields
df = df.fillna({"備註": "", "建案名稱": "", "棟及號": "", "解約情形": ""})

# Example: extract "樓層比率"
def parse_floor_ratio(row):
    try:
        current = int(str(row["移轉層次"]).replace("全", "1").replace("層", "").strip())
        total = int(str(row["總樓層數"]).replace("層", "").strip())
        return current / total if total > 0 else None
    except:
        return None

df["樓層比率"] = df.apply(parse_floor_ratio, axis=1)

# --- Optional Feature Engineering ---
# 房/廳/衛總數
df["房廳衛總數"] = df["建物現況格局-房"] + df["建物現況格局-廳"] + df["建物現況格局-衛"]

# 樓層高層/低層 (binary feature)
df["是否高樓層"] = (df["樓層比率"] > 0.5).astype(int)

df.to_csv('./train-v2-pre.csv', index=False)
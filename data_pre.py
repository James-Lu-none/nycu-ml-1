import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import numpy as np

numeric_features = [
    "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
    "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
    "車位移轉總面積平方公尺", "year", "month", "weekday"
]

categorical_features = [
    "鄉鎮市區", "交易標的", "都市土地使用分區", 
    "非都市土地使用分區", "非都市土地使用編定",
    "移轉層次", "總樓層數", "建物型態", 
    "主要用途", "主要建材", "車位類別", 
    "建案名稱", "棟及號"
]

binary_features = ["建物現況格局-隔間", "有無管理組織"]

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

X = df.drop(columns=["總價元", "編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形"])

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

binary_mapping = {"有": 1, "無": 0}
for col in binary_features:
    X[col] = X[col].map(binary_mapping)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

X_trans = preprocessor.fit_transform(X)
X_trans_df = pd.DataFrame(X_trans.toarray() if hasattr(X_trans, "toarray") else X_trans)

X_trans_df.to_csv("./train-v2-pre.csv", index=False)
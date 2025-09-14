import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import numpy as np
import os
from pandarallel import pandarallel

pandarallel.initialize(progress_bar=True, nb_workers=os.cpu_count())

data_path = './data'
traindata_path = os.path.join(data_path, 'train-v2.xlsx')
os.makedirs(data_path, exist_ok=True)

class data_pre:
    def __init__(self):
        pass

    def roc_to_ad(self, roc_int):
        if not str(roc_int).isdigit() or len(str(roc_int)) != 7:
            return pd.NaT
        roc_str = str(int(roc_int)).zfill(7)
        year = int(roc_str[:3]) + 1911
        month = int(roc_str[3:5])
        day = int(roc_str[5:7])
        return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")

    def preprocess_v1(self, nrows=None, reuse=True):
        X, Y = None, None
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

        traindata_path_pre_X = os.path.join(data_path, 'pre-X_v1')
        traindata_path_pre_Y = os.path.join(data_path, 'pre-Y_v1')
        os.makedirs(traindata_path_pre_X, exist_ok=True)
        os.makedirs(traindata_path_pre_Y, exist_ok=True)

        pre_X = os.path.join(traindata_path_pre_X, f"{nrows}")
        pre_Y = os.path.join(traindata_path_pre_Y, f"{nrows}")
        if not os.path.exists(pre_X) or not os.path.exists(pre_Y) or not reuse:
            print("Loading data...")
            df = pd.read_excel(traindata_path, nrows=nrows)
            df.columns = df.columns.str.strip()
            print("processing data...")
            
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            X = df.drop(columns=["總價元", "編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形"])
            Y = pd.to_numeric(df["總價元"], errors="coerce")

            binary_mapping = {"有": 1, "無": 0}
            for col in binary_features:
                X[col] = X[col].map(binary_mapping)
            
            numeric_transformer = Pipeline(steps=[
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline(steps=[
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, numeric_features),
                    ("cat", categorical_transformer, categorical_features)
                ],
                remainder="drop"
            )
            print("perform data transformation...")
            X = preprocessor.fit_transform(X)

            print("saving preprocessed data...")
            feature_names = preprocessor.get_feature_names_out()
            X = pd.DataFrame(X.toarray(), columns=feature_names)
            X.to_csv(pre_X, index=False)
            Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X, engine="pyarrow")
            Y = pd.read_csv(pre_Y, engine="pyarrow")
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y
    
    def preprocess_v1(self, nrows=None, reuse=True):
        X, Y = None, None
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

        traindata_path_pre_X = os.path.join(data_path, 'pre-X_v1')
        traindata_path_pre_Y = os.path.join(data_path, 'pre-Y_v1')
        os.makedirs(traindata_path_pre_X, exist_ok=True)
        os.makedirs(traindata_path_pre_Y, exist_ok=True)

        pre_X = os.path.join(traindata_path_pre_X, f"{nrows}")
        pre_Y = os.path.join(traindata_path_pre_Y, f"{nrows}")
        if not os.path.exists(pre_X) or not os.path.exists(pre_Y) or not reuse:
            print("Loading data...")
            df = pd.read_excel(traindata_path, nrows=nrows)
            df.columns = df.columns.str.strip()
            print("processing data...")
            
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            X = df.drop(columns=["總價元", "編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形"])
            Y = pd.to_numeric(df["總價元"], errors="coerce")

            binary_mapping = {"有": 1, "無": 0}
            for col in binary_features:
                X[col] = X[col].map(binary_mapping)
            
            numeric_transformer = Pipeline(steps=[
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline(steps=[
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, numeric_features),
                    ("cat", categorical_transformer, categorical_features)
                ],
                remainder="drop"
            )
            print("perform data transformation...")
            X = preprocessor.fit_transform(X)

            print("saving preprocessed data...")
            feature_names = preprocessor.get_feature_names_out()
            X = pd.DataFrame(X.toarray(), columns=feature_names)
            X.to_csv(pre_X, index=False)
            Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X, engine="pyarrow")
            Y = pd.read_csv(pre_Y, engine="pyarrow")
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y
    
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import numpy as np
import os
from pandarallel import pandarallel

pandarallel.initialize(progress_bar=False, nb_workers=os.cpu_count())

data_path = 'data'
traindata_path = os.path.join(data_path, 'train-v2.xlsx')
validdata_path = os.path.join(data_path, 'valid-v2.xlsx')
testdata_path = os.path.join(data_path, 'test-reindex-test-v2.1.xlsx')
os.makedirs(data_path, exist_ok=True)

floor_map = {
    "一層": 1,
    "二層": 2,
    "三層": 3,
    "四層": 4,
    "五層": 5,
    "六層": 6,
    "七層": 7,
    "八層": 8,
    "九層": 9,
    "十層": 10,
    "十一層": 11,
    "十二層": 12,
    "十三層": 13,
    "十四層": 14,
    "十五層": 15,
    "十六層": 16,
    "十七層": 17,
    "十八層": 18,
    "十九層": 19,
    "二十層": 20,
    "二十一層": 21,
    "二十二層": 22,
    "二十三層": 23,
    "二十四層": 24,
    "二十五層": 25,
    "二十六層": 26,
    "二十七層": 27,
    "二十八層": 28,
    "二十九層": 29,
    "三十層": 30,
    "三十一層": 31,
    "三十二層": 32,
    "三十三層": 33,
    "三十四層": 34,
    "三十五層": 35,
    "三十六層": 36,
    "三十七層": 37,
    "三十八層": 38,
    "三十九層": 39,
    "四十層": 40,
    "四十一層": 41,
    "四十二層": 42,
    "四十三層": 43,
    "四十四層": 44,
    "四十五層": 45,
    "四十六層": 46,
    "四十七層": 47,
    "四十八層": 48,
    "四十九層": 49,
    "五十層": 50,
}

class data_pre:
    def __init__(self, test=False, nrows=None, reuse=True, version=None) -> None:
        self.test = test
        self.nrows = nrows
        self.reuse = reuse
        self.version = version

        self.testdata_len = None
        self.traindata_len = None
        self.validdata_len = None

    def get_data(self):
        if self.test:
            print("Loading test data...")
            df1 = pd.read_excel(testdata_path)
            self.testdata_len = len(df1)

            # in order to migitate feature_names mismatch, we have to append the vaild and training data below to have the full feature parsed
            df2 = pd.read_excel(traindata_path)
            self.traindata_len = len(df2)
            df2.drop(columns=["總價元"], inplace=True)

            df3 = pd.read_excel(validdata_path)
            self.validdata_len = len(df3)
            df3.drop(columns=["總價元"], inplace=True)
            
            print(f"testdata_len: {self.testdata_len}, traindata_len: {self.traindata_len}, validdata_len: {self.validdata_len}")
            return pd.concat([df1, df2, df3], ignore_index=True)
        else:
            print("Loading training data...")
            df1 = pd.read_excel(traindata_path)
            self.traindata_len = len(df1)
            df1.columns = df1.columns.str.strip()

            df2 = pd.read_excel(validdata_path)
            self.validdata_len = len(df2)
            df2.columns = df2.columns.str.strip()

            # in order to migitate feature_names mismatch, we have to append the test data below to have the full feature parsed
            df3 = pd.read_excel(testdata_path)
            self.testdata_len = len(df3)
            df3["總價元"] = 0
            
            print(f"testdata_len: {self.testdata_len}, traindata_len: {self.traindata_len}, validdata_len: {self.validdata_len}")
            return pd.concat([df1, df2, df3], ignore_index=True)

    def get_pre_data_path(self):
        if self.test:
            dummy_path = os.path.join(data_path, 'pre-test', self.version)
            return dummy_path, dummy_path
        traindata_path_pre_X = os.path.join(data_path, 'pre-X', self.version)
        traindata_path_pre_Y = os.path.join(data_path, 'pre-Y', self.version)
        os.makedirs(traindata_path_pre_X, exist_ok=True)
        os.makedirs(traindata_path_pre_Y, exist_ok=True)

        pre_X = os.path.join(traindata_path_pre_X, f"{self.nrows}")
        pre_Y = os.path.join(traindata_path_pre_Y, f"{self.nrows}")
        print(f"pre_X: {pre_X}")
        print(f"pre_Y: {pre_Y}")
        if not self.reuse:
            print("Removing previous preprocessed data...")
            try:
                os.remove(pre_X)
                os.remove(pre_Y)
            except:
                pass
        return pre_X, pre_Y
    
    def roc_to_ad(self, roc_int):
        if not str(roc_int).isdigit() or len(str(roc_int)) != 7:
            return pd.NaT
        roc_str = str(int(roc_int)).zfill(7)
        year = int(roc_str[:3]) + 1911
        month = int(roc_str[3:5])
        day = int(roc_str[5:7])
        return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")
    
    def map_floor(self, row):
        row.str.strip()
        if row["移轉層次"] == "全":
            return int(row["總樓層數"])
        else:
            return floor_map.get(row["移轉層次"], np.nan)

    def filter_outliers(self, value, min_val=0, max_val=33):
        try:
            v = float(value)
            if v.is_integer() and min_val <= v <= max_val:
                return int(v)
            else:
                return np.nan
        except (ValueError, TypeError):
            return np.nan

    def preprocess(self):
        if self.version == "v1":
            return self.preprocess_v1()
        elif self.version == "v2":
            return self.preprocess_v2()
        elif self.version == "v3":
            return self.preprocess_v3()
        elif self.version == "v4":
            return self.preprocess_v4()
        else:
            raise ValueError(f"Unknown version {self.version}")
        
    def preprocess_v1(self):
        X, Y = None, None
        pre_X, pre_Y = self.get_pre_data_path()
        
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

        if not os.path.exists(pre_X) or not os.path.exists(pre_Y):
            df = self.get_data()

            print("processing data...")            
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            if self.test:
                X = df.drop(columns=["編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形"])
                Y = None
            else:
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
            if not self.test:
                X.to_csv(pre_X, index=False)
                Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X)
            Y = pd.read_csv(pre_Y)
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y
    
    def preprocess_v2(self):
        X, Y = None, None
        pre_X, pre_Y = self.get_pre_data_path()

        numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "移轉層次", "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday"
        ]

        categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別"
        ]

        binary_features = ["建物現況格局-隔間", "有無管理組織"]

        if not os.path.exists(pre_X) or not os.path.exists(pre_Y):
            df = self.get_data()

            print("processing data...")
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            df["移轉層次"] = df.parallel_apply(self.map_floor, axis=1)
            
            if self.test:
                X = df.drop(columns=["編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形"])
                Y = None
            else:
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
            if not self.test:
                X.to_csv(pre_X, index=False)
                Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X)
            Y = pd.read_csv(pre_Y)
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y

    def preprocess_v3(self):
        X, Y = None, None
        pre_X, pre_Y = self.get_pre_data_path()

        numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "移轉層次", "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別"
        ]

        binary_features = ["建物現況格局-隔間", "有無管理組織"]

        if not os.path.exists(pre_X) or not os.path.exists(pre_Y):
            df = self.get_data()

            print("processing data...")
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            df["移轉層次"] = df.parallel_apply(self.map_floor, axis=1)

            df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
            df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
            df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
            
            if self.test:
                X = df.drop(columns=["編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形", "建案名稱", "棟及號", "建築完成年月", "交易筆棟數"])
                Y = None
            else:
                X = df.drop(columns=["總價元", "編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形", "建案名稱", "棟及號", "建築完成年月", "交易筆棟數"])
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
            
            if self.test:
                X = X.head(self.testdata_len)
                Y = None
            else:
                mask = (Y != 0).squeeze()   # make sure it's a boolean Series
                X = X[mask]
                Y = Y[mask]

                if self.nrows is not None:
                    X = X.sample(n=self.nrows, random_state=42)
                    Y = Y.sample(n=self.nrows, random_state=42)

                X.to_csv(pre_X, index=False)
                Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X)
            Y = pd.read_csv(pre_Y)
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y
    
    def preprocess_v4(self):
        X, Y = None, None
        pre_X, pre_Y = self.get_pre_data_path()

        numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "移轉層次", "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別"
        ]

        binary_features = ["建物現況格局-隔間", "有無管理組織"]

        if not os.path.exists(pre_X) or not os.path.exists(pre_Y):
            df = self.get_data()

            print("processing data...")
            df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
            df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
            df["year"] = df["交易年月日"].dt.year
            df["month"] = df["交易年月日"].dt.month
            df["weekday"] = df["交易年月日"].dt.weekday

            df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
            df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
            df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
            
            df["移轉層次"] = df.parallel_apply(self.map_floor, axis=1)
            df["建物現況格局-房"] = df["建物現況格局-房"].parallel_apply(self.filter_outliers,min_val=0, max_val=33)
            df["建物現況格局-廳"] = df["建物現況格局-廳"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
            df["建物現況格局-衛"] = df["建物現況格局-衛"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
            df = df.dropna(subset=["移轉層次","建物現況格局-房","建物現況格局-廳","建物現況格局-衛"]).reset_index(drop=True)

            # debug = pd.DataFrame({
            #     "建物現況格局-衛": df["建物現況格局-衛"],
            #     "建物現況格局-廳": df["建物現況格局-廳"],
            #     "建物現況格局-房": df["建物現況格局-房"],
            #     "移轉層次": df["移轉層次"],
            #     "總價元": Y
            # })
            # debug.to_csv("debug.csv", index=False)

            if self.test:
                X = df.drop(columns=["編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形", "建案名稱", "棟及號", "建築完成年月", "交易筆棟數"])
                Y = None
            else:
                X = df.drop(columns=["總價元", "編號", "土地位置建物門牌", "交易年月日", "備註", "解約情形", "建案名稱", "棟及號", "建築完成年月", "交易筆棟數"])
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
            
            if self.test:
                X = X.head(self.testdata_len)
                Y = None
            else:
                mask = (Y != 0).squeeze()   # make sure it's a boolean Series
                X = X[mask]
                Y = Y[mask]

                if self.nrows is not None:
                    X = X.sample(n=self.nrows, random_state=42)
                    Y = Y.sample(n=self.nrows, random_state=42)

                X.to_csv(pre_X, index=False)
                Y.to_csv(pre_Y, index=False)
        else:
            print("Loading preprocessed data...")
            X = pd.read_csv(pre_X)
            Y = pd.read_csv(pre_Y)
        
        X.columns = [str(i) for i in range(X.shape[1])]
        print("done.")
        return X, Y
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", type=bool, default=False, help="reuse previous preprocessed data")
    parser.add_argument("--version", type=str, help="data version to use")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    version = args.version
    if nrows == -1:
        nrows = None
    preprocessor = data_pre(test=False, nrows=nrows, reuse=reuse, version=version)
    X, Y = preprocessor.preprocess()
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
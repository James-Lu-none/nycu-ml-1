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
    "1、2F": 2,
    "1~3F": 3,
    "1~3樓": 3,
    "1+2層": 2,
    "12層&13層&14層": 3,
    "1F+2F": 2,
    "1至3層": 3,
    "1層+2層": 2,
    "1層-2層": 2,
    "6樓": 1,
    "7樓": 1,
    "8樓": 1,
    "一、二層": 2,
    "一，二層": 2,
    "一層+二層": 2,
    "一層，一層夾層": 1.5,
    "地上001層、夾層001層": 1.5,  
    "一樓＋夾層": 1.5,
    "壹層、貳層": 2,
    "壹層、二層": 2,
    "一層+二層+三層+四層": 4,
    "二十三層及二十四層": 2,
    "地下層": 1,
    "一~三層": 3,
    "一.二樓": 2,
    "一二樓": 2,
    "一至三層": 3,
    "地下一層": 1,
    "地下二層": 1,
    "地下三層": 1,
    "地下四層": 1,
    "地下五層": 1,
    "地下六層": 1,
    "地下一層至地上六層": 7,
    "壹層+二層": 2,
    "三層，四層": 2,
    "二層+三層": 2,
    "一層": 1,
    "二層": 1,
    "三層": 1,
    "四層": 1,
    "五層": 1,
    "六層": 1,
    "七層": 1,
    "八層": 1,
    "九層": 1,
    "十層": 1,
    "十一層": 1,
    "十二層": 1,
    "十三層": 1,
    "十四層": 1,
    "十五層": 1,
    "十六層": 1,
    "十七層": 1,
    "十八層": 1,
    "十九層": 1,
    "二十層": 1,
    "二十一層": 1,
    "二十二層": 1,
    "二十三層": 1,
    "二十四層": 1,
    "二十五層": 1,
    "二十六層": 1,
    "二十七層": 1,
    "二十八層": 1,
    "二十九層": 1,
    "三十層": 1,
    "三十一層": 1,
    "三十二層": 1,
    "三十三層": 1,
    "三十四層": 1,
    "三十五層": 1,
    "三十六層": 1,
    "三十七層": 1,
    "三十八層": 1,
    "三十九層": 1,
    "四十層": 1,
    "四十一層": 1,
    "四十二層": 1,
    "四十三層": 1,
    "四十四層": 1,
    "四十五層": 1,
    "四十六層": 1,
    "四十七層": 1,
    "四十八層": 1,
    "四十九層": 1,
    "五十層": 1,
}

class preprocess:
    def __init__(self, test=False, nrows=None, reuse=True, version=None, keep_feature_names=False) -> None:
        self.test = test
        self.nrows = nrows
        self.reuse = reuse
        self.version = version
        self.keep_feature_names = keep_feature_names

        self.data = None
        self.pre_X = None
        self.pre_Y = None
        self.pre_X_test = None
        self.testdata_len = None
        self.traindata_len = None
        self.validdata_len = None
        self.numeric_features = []
        self.categorical_features = []
        self.binary_features = []

    def get_data(self):
        if self.test:
            print("Loading test data...")
            df1 = pd.read_excel(testdata_path)
            self.testdata_len = len(df1)
            df1["總價元"] = 0

            # in order to migitate feature_names mismatch, we have to append the vaild and training data below to have the full feature parsed
            df2 = pd.read_excel(traindata_path)
            self.traindata_len = len(df2)

            df3 = pd.read_excel(validdata_path)
            self.validdata_len = len(df3)
            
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
            pre_test_dir = os.path.join(data_path, 'pre-test', self.version)
            os.makedirs(pre_test_dir, exist_ok=True)
            pre_X_test = os.path.join(pre_test_dir, f"{self.nrows}")
            self.pre_X_test = pre_X_test
            print(f"pre_X_test: {pre_X_test}")
            return pre_X_test, pre_X_test
        traindata_path_pre_X = os.path.join(data_path, 'pre-X', self.version)
        traindata_path_pre_Y = os.path.join(data_path, 'pre-Y', self.version)
        os.makedirs(traindata_path_pre_X, exist_ok=True)
        os.makedirs(traindata_path_pre_Y, exist_ok=True)

        pre_X = os.path.join(traindata_path_pre_X, f"{self.nrows}")
        pre_Y = os.path.join(traindata_path_pre_Y, f"{self.nrows}")
        print(f"pre_X: {pre_X}")
        print(f"pre_Y: {pre_Y}")
        return pre_X, pre_Y
    
    def roc_to_ad(self, roc_int):
        if not str(roc_int).isdigit():
            # print(f"Invalid ROC date: {roc_int}")
            return pd.NaT
        
        roc_str = str(int(roc_int))
        if str(roc_int).isdigit() and len(roc_str) == 6:
            # fill one zero at the front if the date is in the format of YYMMDD
            roc_str = str(int(roc_int)).zfill(7)
            # print(f"ROC date {roc_int} seems to be in YYMMDD format, converting to {roc_str}")
        
        year = int(roc_str[:3]) + 1911
        if year < 2000 or year > 2025:
            # print(f"Unreasonable year in ROC date: {roc_int}")
            return pd.NaT
        month = int(roc_str[3:5])
        if month < 1 or month > 12:
            # print(f"Unreasonable month in ROC date: {roc_int}")
            return pd.NaT
        day = int(roc_str[5:7])
        if day < 1 or day > 31:
            # print(f"Unreasonable day in ROC date: {roc_int}")
            return pd.NaT
        return pd.to_datetime(f"{year}-{month}-{day}", errors="coerce")
    
    def map_floor(self, row):
        row.str.strip()
        if row["移轉層次"] == "全" or row["移轉層次"] == "全部" or row["移轉層次"] == "見其它登記事項" or row["移轉層次"] == "見使用執照":
            return int(row["總樓層數"])
        else:
            return floor_map.get(row["移轉層次"], np.nan)

    def filter_outliers(self, value, min_val=0, max_val=33):
        try:
            v = float(value)
            if min_val <= v <= max_val:
                return v
            else:
                return np.nan
        except (ValueError, TypeError):
            return np.nan

    def run(self):
        X, Y = None, None
        self.pre_X, self.pre_Y = self.get_pre_data_path()
        if not os.path.exists(self.pre_X) or not os.path.exists(self.pre_Y):
            print("Preprocessed data not found, will preprocess the data.")
            self.reuse = False
        
        if self.reuse:
            print("Loading preprocessed data...")
            X = pd.read_csv(self.pre_X)
            Y = pd.read_csv(self.pre_Y)
        else:
            print("Removing previous preprocessed data...")
            if os.path.exists(self.pre_X):
                os.remove(self.pre_X)
            if os.path.exists(self.pre_Y):
                os.remove(self.pre_Y)
            self.data = self.get_data()
            df = None

            match self.version:
                case "v1":
                    df = self.preprocess_v1()
                case "v2":
                    df = self.preprocess_v2()
                case "v3":
                    df = self.preprocess_v3()
                case "v4":
                    df = self.preprocess_v4()
                case "v5":
                    df = self.preprocess_v5()
                case "v6":
                    df = self.preprocess_v6()
                case _:
                    raise ValueError(f"Unknown version {self.version}")
            
            for col in self.binary_features:
                df[col] = df[col].map({"有": 1, "無": 0})
            
            numeric_transformer = Pipeline(steps=[
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline(steps=[
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, self.numeric_features),
                    ("cat", categorical_transformer, self.categorical_features)
                ],
                remainder="drop"
            )
            print("perform data transformation...")            
            if self.test:
                X = df
                X = preprocessor.fit_transform(X)
                X = X[:self.testdata_len]
                feature_names = preprocessor.get_feature_names_out()
                X = pd.DataFrame(X.toarray(), columns=feature_names)
                Y = None

                print("saving preprocessed test data...")
                X.to_csv(self.pre_X, index=False)
            else:
                X = df.drop(columns=["總價元"])
                Y = df["總價元"].astype(float).to_numpy()
                X = preprocessor.fit_transform(X)

                mask = (Y != 0).squeeze()   # make sure it's a boolean Series
                X = X[mask]
                Y = Y[mask]

                if self.nrows is not None:
                    # Sample indices before transformation to avoid csr_matrix issues
                    sample_indices = np.random.RandomState(42).choice(X.shape[0], size=self.nrows, replace=False)
                    X = X[sample_indices]
                    Y = Y[sample_indices]

                # when saving preprocessed data, feature names are always kept
                print("saving preprocessed data...")
                feature_names = preprocessor.get_feature_names_out()
                X = pd.DataFrame(X.toarray(), columns=feature_names)
                Y = pd.DataFrame(Y, columns=["總價元"])
                X.to_csv(self.pre_X, index=False)
                Y.to_csv(self.pre_Y, index=False)
        if not self.keep_feature_names:
            print("Dropping feature names...")
            X.columns = [str(i) for i in range(X.shape[1])]
        print("type of X:", type(X))
        print("type of Y:", type(Y))
        print("X and Y should be <class 'pandas.core.frame.DataFrame'>")
        return X, Y
        
    def preprocess_v1(self):
        # in this version, 交易年月日 is converted to year, month, weekday, and every feature is added to categorical if it is not numeric or binary
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "車位移轉總面積平方公尺", "year", "month", "weekday"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "移轉層次", "總樓層數", "建物型態", 
            "主要用途", "主要建材", "車位類別", 
            "建案名稱", "棟及號"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data

        print("processing data...")            
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday
        return df
    
    def preprocess_v2(self):
        # this version inherits v1, but "總樓層數" is used as numeric feature
        # and "建案名稱", "棟及號" are dropped
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "移轉層次", "建物型態", "主要用途", 
            "主要建材", "車位類別"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data
        print("processing data...")
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday
        return df

    def preprocess_v3(self):
        # this version inherits v2, but "交易筆棟數" is splitted into three numeric features:
        # 交易筆棟數-土地, 交易筆棟數-建物, 交易筆棟數-車位
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "移轉層次", "建物型態", "主要用途", 
            "主要建材", "車位類別"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data
        print("processing data...")
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday

        df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
        df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
        df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
        return df
    
    def preprocess_v4(self):
        # this version inherits v3, but filter out some outliers in "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛"
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別", "移轉層次"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data
        print("processing data...")
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday

        df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
        df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
        df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
        
        df["建物現況格局-房"] = df["建物現況格局-房"].parallel_apply(self.filter_outliers,min_val=0, max_val=33)
        df["建物現況格局-廳"] = df["建物現況格局-廳"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        df["建物現況格局-衛"] = df["建物現況格局-衛"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        df = df.dropna(subset=["建物現況格局-房","建物現況格局-廳","建物現況格局-衛"]).reset_index(drop=True)

        return df
    
    def preprocess_v5(self):
        # this version inherits v4, and filtered out some outliers in "土地移轉總面積平方公尺" and "總價元"
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別", "移轉層次"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data
        print("processing data...")
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday

        df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
        df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
        df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
        
        df["建物現況格局-房"] = df["建物現況格局-房"].parallel_apply(self.filter_outliers,min_val=0, max_val=33)
        df["建物現況格局-廳"] = df["建物現況格局-廳"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        df["建物現況格局-衛"] = df["建物現況格局-衛"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        
        df["土地移轉總面積平方公尺"] = df["土地移轉總面積平方公尺"].parallel_apply(self.filter_outliers,min_val=0, max_val=10000)
        df["總價元"] = df["總價元"].parallel_apply(self.filter_outliers,min_val=0, max_val=1.5e9)

        df = df.dropna(subset=["建物現況格局-房","建物現況格局-廳","建物現況格局-衛","土地移轉總面積平方公尺","總價元"]).reset_index(drop=True)
        return df
    
    def preprocess_v6(self):
        # this version inherits v5, but removed "移轉層次" from categorical features
        self.numeric_features = [
            "土地移轉總面積平方公尺", "建物移轉總面積平方公尺", 
            "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
            "總樓層數", "車位移轉總面積平方公尺", "year", "month", "weekday",
            "交易筆棟數-土地", "交易筆棟數-建物", "交易筆棟數-車位"
        ]

        self.categorical_features = [
            "鄉鎮市區", "交易標的", "都市土地使用分區", 
            "非都市土地使用分區", "非都市土地使用編定",
            "建物型態", "主要用途", "主要建材", 
            "車位類別"
        ]

        self.binary_features = ["建物現況格局-隔間", "有無管理組織"]

        df = self.data
        print("processing data...")
        df["交易年月日"] = df["交易年月日"].parallel_apply(self.roc_to_ad)
        df = df.dropna(subset=["交易年月日"]).reset_index(drop=True)
        df["year"] = df["交易年月日"].dt.year
        df["month"] = df["交易年月日"].dt.month
        df["weekday"] = df["交易年月日"].dt.weekday

        df["交易筆棟數-土地"] = df["交易筆棟數"].str.extract(r"土地(\d+)").astype(int)
        df["交易筆棟數-建物"] = df["交易筆棟數"].str.extract(r"建物(\d+)").astype(int)
        df["交易筆棟數-車位"] = df["交易筆棟數"].str.extract(r"車位(\d+)").astype(int)
        
        df["建物現況格局-房"] = df["建物現況格局-房"].parallel_apply(self.filter_outliers,min_val=0, max_val=33)
        df["建物現況格局-廳"] = df["建物現況格局-廳"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        df["建物現況格局-衛"] = df["建物現況格局-衛"].parallel_apply(self.filter_outliers,min_val=0, max_val=11)
        
        df["土地移轉總面積平方公尺"] = df["土地移轉總面積平方公尺"].parallel_apply(self.filter_outliers,min_val=0, max_val=10000)
        df["總價元"] = df["總價元"].parallel_apply(self.filter_outliers,min_val=0, max_val=1.5e9)

        df = df.dropna(subset=["建物現況格局-房","建物現況格局-廳","建物現況格局-衛","土地移轉總面積平方公尺","總價元"]).reset_index(drop=True)
        return df
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", action="store_true", help="reuse previous preprocessed data")
    parser.add_argument("--version", type=str, help="data version to use")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    version = args.version
    if nrows == -1:
        nrows = None
    preprocessor = preprocess(test=False, nrows=nrows, reuse=reuse, version=version)
    X, Y = preprocessor.run()
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
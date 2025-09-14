from xgboost import XGBRegressor
import pandas as pd
import os
import numpy as np
from data_pre import data_pre

class predict:
    def __init__(self, model_choice="xgboost", model=None, model_file=None):
        self.data_pre = data_pre(test=True, nrows=None, reuse=False, version="v3")
        self.model_choice = model_choice
        self.output_path = "output"
        self.model_path = "model"
        self.data_path = "data"
        
        self.model = model
        self.model_file = model_file
        self.testdata_path = os.path.join(self.data_path, "test-reindex-test-v2.1.xlsx")
        

    def load_model(self):
        match self.model_choice:
            case "xgboost":
                self.model = XGBRegressor()
                self.model.load_model(self.model_file)
            case "randomforest":
                import joblib
                self.model = joblib.load(self.model_file)
            case "regression":
                import joblib
                self.model = joblib.load(self.model_file)

    def run(self):
        X, _ = self.data_pre.preprocess()
        print("X shape:", X.shape)

        Y = self.model.predict(X)
        print("Predicted Y shape:", Y.shape)

        dftest = pd.read_excel(self.testdata_path)
        Y = pd.DataFrame({
            "編號": dftest["編號"],
            "總價元": Y
        })
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        Y.to_csv(os.path.join(self.output_path, f"pred_{timestamp}.csv"), index=False)
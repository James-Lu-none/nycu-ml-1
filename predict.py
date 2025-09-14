from xgboost import XGBRegressor
import pandas as pd
import os
import numpy as np
from data_pre import data_pre

model_choice = "xgboost"
output_path = "output"
model_path = "model"
data_path = "data"

testdata_path = os.path.join(data_path, "test-reindex-test-v2.1.xlsx")
model_file = os.path.join(model_path, "xgboost-model-None-2025-09-14T13-14-56.json")

os.makedirs(output_path, exist_ok=True)
os.makedirs(model_path, exist_ok=True)
os.makedirs(data_path, exist_ok=True)

def load_model(model_file):
    match model_choice:
        case "xgboost":
            model = XGBRegressor()
            model.load_model(model_file)
        case "randomforest":
            import joblib
            model = joblib.load(model_file)
        case "regression":
            import joblib
            model = joblib.load(model_file)
    return model

data_pre = data_pre(test=True, nrows=None, reuse=False, version="v3")
X, _ = data_pre.preprocess()

timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
output_path = os.path.join(output_path, f"pred_{timestamp}.csv")

model = load_model(model_file)
print("X shape:", X.shape)
Y = model.predict(X)
print("Predicted Y shape:", Y.shape)
dftest = pd.read_excel(testdata_path)
Y = pd.DataFrame({
    "編號": dftest["編號"],
    "總價元": Y
})

Y.to_csv(output_path, index=False)
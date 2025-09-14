# training data: ./train-v2.xlsx
# testing data: ./test-reindex-test-v2.xlsx
# validation data: ./valid-v2.xlsx
import os
from data_pre import data_pre
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import xgboost as xgb
import numpy as np

model = None
model_choice = "regression"
model_path = "./model"
nrows = 20000

os.makedirs(model_path, exist_ok=True)

data_pre = data_pre()

X, Y = data_pre.preprocess(nrows=nrows)

match model_choice:
    case "xgboost":
        model = XGBRegressor(
            n_estimators=200,
            n_jobs=-1,
            tree_method='hist',
            device='cuda'
        )
    case "randomforest":
        model = RandomForestRegressor(
            n_estimators=200,
            n_jobs=-1,
            verbose=2
        )
    case "regression":
        from sklearn.linear_model import LinearRegression
        model = LinearRegression(
            n_jobs=-1
        )
        
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model.fit(x_train, y_train)

print("Train R²:", model.score(x_train, y_train))
print("Test R²:", model.score(x_test, y_test))

timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')

match model_choice:
    case "xgboost":
        model.save_model(f"{model_path}/xgboost-model-{nrows}-{timestamp}.json")
    case "randomforest":
        import joblib
        joblib.dump(model, f"{model_path}/randomforest-model-{nrows}-{timestamp}.joblib")
    case "regression":
        import joblib
        joblib.dump(model, f"{model_path}/regression-model-{nrows}-{timestamp}.joblib")
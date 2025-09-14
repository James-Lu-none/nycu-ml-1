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
import argparse
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import r2_score

model_choice = "xgboost"
model_path = "./model"

parser = argparse.ArgumentParser()
parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
parser.add_argument("--reuse", type=bool, default=False, help="reuse previous preprocessed data")
args = parser.parse_args()

nrows = args.nrows
reuse = args.reuse
if nrows == -1:
    nrows = None
os.makedirs(model_path, exist_ok=True)

def get_model():
    match model_choice:
        case "xgboost":
            model = XGBRegressor(
                n_estimators=1000,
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
    return model

def save_model(model):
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

data_pre = data_pre()
X, Y = data_pre.preprocess_v3(nrows=nrows, reuse=reuse)
print("X shape:", X.shape)
print("Y shape:", Y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

param_dist = {
    "n_estimators": [200, 500, 1000],
    "max_depth": [3, 6, 9],
    "learning_rate": [0.01, 0.05, 0.1],
}

model = get_model()
random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=5,
    scoring="r2",
    cv=3,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

random_search.fit(x_train, y_train)

print("Best parameters:", random_search.best_params_)
print("Best CV R²:", random_search.best_score_)

best_model = random_search.best_estimator_
test_r2 = r2_score(y_test, best_model.predict(x_test))
print("Test R²:", test_r2)

save_model(best_model)
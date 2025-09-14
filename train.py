# training data: ./train-v2.xlsx
# testing data: ./test-reindex-test-v2.xlsx
# validation data: ./valid-v2.xlsx
import os
from data_pre import data_pre
from predict import predict
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import xgboost as xgb
import numpy as np
import argparse
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score
import pandas as pd

model_choice = "xgboost"
model_path = "./model"
results_path = "./results"

parser = argparse.ArgumentParser()
parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
parser.add_argument("--reuse", type=bool, default=False, help="reuse previous preprocessed data")
args = parser.parse_args()

nrows = args.nrows
reuse = args.reuse
if nrows == -1:
    nrows = None
os.makedirs(model_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

def get_model():
    match model_choice:
        case "xgboost":
            model = XGBRegressor(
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

data_pre = data_pre(test=False, nrows=nrows, reuse=reuse, version="v3")
X, Y = data_pre.preprocess()
print("X shape:", X.shape)
print("Y shape:", Y.shape)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print("X_train shape:", X_train.shape)
print("Y_train shape:", Y_train.shape)
print("X_test shape:", X_test.shape)
print("Y_test shape:", Y_test.shape)

param_dist = {
    "n_estimators": [1000],
    "max_depth": [6],
    "learning_rate": [0.1],
}

model = get_model()

cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_dist,
    scoring="r2",
    cv=cv_strategy,
    verbose=2,
    n_jobs=-1
)

grid_search.fit(X_train, Y_train)

print("Best parameters:", grid_search.best_params_)
print("Best CV R²:", grid_search.best_score_)
save_model(grid_search.best_estimator_)

results_df = pd.DataFrame(grid_search.cv_results_)
sorted_results = results_df.sort_values('mean_test_score', ascending=False)
timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
sorted_results.to_csv(os.path.join(results_path, f'grid_search_results_{timestamp}.csv'), index=False)

Y_pred = grid_search.best_estimator_.predict(X_test)
r2 = r2_score(Y_test, Y_pred)
print(f"Test R²: {r2}")

predictor = predict(model = grid_search.best_estimator_, model_choice=model_choice)
predictor.run()
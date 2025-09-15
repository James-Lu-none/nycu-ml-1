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
import joblib
import cupy
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score

model_path = "./model"
results_path = "./results"

os.makedirs(model_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

class train:
    def __init__(self, nrows=None, reuse=False, version="v4"):
        self.model = None
        self.model_choice = "xgboost"
        self.param_dist = None
        self.nrows = nrows
        self.reuse = reuse
        self.version = version
        self.data_pre = data_pre(test=False, nrows=self.nrows, reuse=self.reuse, version=self.version)

    def get_model(self):
        match self.model_choice:
            case "xgboost":
                self.param_dist = {
                    "n_estimators": [500],
                    "max_depth": [6],
                    "learning_rate": [0.1],
                }
                self.X = cupy.array(self.X)
                self.model = XGBRegressor(
                    tree_method='hist',
                    device='cuda'
                )
            case "randomforest":
                self.param_dist = {
                    "n_estimators": [100],
                }
                # self.Y = self.Y['總價元'].tolist()
                self.model = RandomForestRegressor(
                    n_jobs=-1,
                    verbose=2
                )
            case "regression":
                self.param_dist = {
                    "fit_intercept": [True, False],
                }
                from sklearn.linear_model import LinearRegression
                self.model = LinearRegression(
                    n_jobs=-1
                )

    def save_model(self, model):
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        model_filename = f"{self.model_choice}-{self.version}-{self.nrows}-{timestamp}.joblib"
        joblib.dump(model, os.path.join(model_path, model_filename))

    def run(self):
        self.X, self.Y = self.data_pre.preprocess()
        print("X shape:", self.X.shape)
        print("Y shape:", self.Y.shape)
    
        self.get_model()

        X_train, X_test, Y_train, Y_test = train_test_split(self.X, self.Y, test_size=0.2, random_state=42)
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

        scoring = {
            'MAE': make_scorer(mean_absolute_error),
            'MSE': make_scorer(mean_squared_error),
            'R2': 'r2'
        }
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=self.param_dist,
            scoring=scoring,
            refit='MAE',
            cv=cv_strategy,
            verbose=2,
        )

        grid_search.fit(X_train, Y_train)

        print("Best parameters:", grid_search.best_params_)
        print("Best CV MAE score:", grid_search.best_score_)
        print("Best R2 score:", grid_search.cv_results_['mean_test_R2'][grid_search.best_index_])
        self.save_model(grid_search.best_estimator_)

        results_df = pd.DataFrame(grid_search.cv_results_)
        sorted_results = results_df.sort_values('mean_test_MAE', ascending=True)
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        sorted_results.to_csv(os.path.join(results_path, f'grid_search_results_{self.version}_{timestamp}.csv'), index=False)

        Y_pred = grid_search.best_estimator_.predict(X_test)
        mae = mean_absolute_error(Y_test, Y_pred)
        r2 = r2_score(Y_test, Y_pred)
        print(f"Test R2: {r2}")
        print(f"Test MAE: {mae}")

        predictor = predict(model = grid_search.best_estimator_, model_choice=self.model_choice, version=self.version)
        predictor.run()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", type=bool, default=False, help="reuse previous preprocessed data")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    if nrows == -1:
        nrows = None
    trainer = train(nrows=nrows, reuse=reuse, version="v4")
    trainer.run()
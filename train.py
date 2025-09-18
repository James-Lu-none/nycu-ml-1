import os
import argparse
import joblib

import numpy as np
import pandas as pd
import cupy
from sklearn.utils import shuffle

from preprocess import preprocess
from predict import predict

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

model_path = "./model"
results_path = "./results"

os.makedirs(model_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

class train:
    def __init__(self, model_choice=None, nrows=None, reuse=False, version=None):
        self.model = None
        self.model_choice = model_choice
        self.param_dist = None
        self.nrows = nrows
        self.reuse = reuse
        self.version = version
        self.preprocess = preprocess(test=False, nrows=self.nrows, reuse=self.reuse, version=self.version, keep_feature_names=False)

    def get_model(self):
        match self.model_choice:
            case "xgboost":
                self.param_dist = {
                    "n_estimators": [750],
                    "max_depth": [20],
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
                self.model = LinearRegression(
                    positive=True,
                    n_jobs=-1
                )

    def save_model(self, model):
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        model_filename = f"{self.model_choice}-{self.version}-{self.nrows}-{timestamp}.joblib"
        joblib.dump(model, os.path.join(model_path, model_filename))

    def run(self):
        self.X, self.Y = self.preprocess.run()
        print("X shape:", self.X.shape)
        print("Y shape:", self.Y.shape)

        # X_train, X_test, Y_train, Y_test = train_test_split(self.X, self.Y, test_size=0.2, random_state=42)
        self.X, self.Y = shuffle(self.X, self.Y, random_state=42)
    
        self.get_model()

        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

        scoring = {
            'MAE': make_scorer(mean_absolute_error, greater_is_better=False),
            'MSE': make_scorer(mean_squared_error, greater_is_better=False),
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

        grid_search.fit(self.X, self.Y)
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')

        print("Training done at:", timestamp)
        print("Model type:", type(grid_search.best_estimator_))
        print("Model parameters:", grid_search.best_estimator_.get_params())
        print("Best parameters:", grid_search.best_params_)
        print("Best CV MAE score:", grid_search.best_score_)
        print("Best R2 score:", grid_search.cv_results_['mean_test_R2'][grid_search.best_index_])
        self.save_model(grid_search.best_estimator_)

        results_df = pd.DataFrame(grid_search.cv_results_)
        sorted_results = results_df.sort_values('mean_test_MAE', ascending=True)
        sorted_results.to_csv(os.path.join(results_path, f'grid_{self.model_choice}_{self.version}_{timestamp}.csv'), index=False)

        # Y_pred = grid_search.best_estimator_.predict(X_test)
        # mae = mean_absolute_error(Y_test, Y_pred)
        # r2 = r2_score(Y_test, Y_pred)
        # print(f"Test MAE: {mae}")
        # print(f"Test R2: {r2}")
        
        predictor = predict(model = grid_search.best_estimator_, model_choice=self.model_choice, version=self.version)
        predictor.run()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", action="store_true", help="reuse previous preprocessed data")
    parser.add_argument("--model_choice", type=str, required=True, help="model choice: xgboost, randomforest, regression")
    parser.add_argument("--version", type=str, required=True, help="data version to use")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    model_choice = args.model_choice
    version = args.version
    if nrows == -1:
        nrows = None
    trainer = train(model_choice=model_choice, nrows=nrows, reuse=reuse, version=version)
    trainer.run()
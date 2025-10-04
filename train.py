import os
import argparse
import joblib

import numpy as np
import pandas as pd
import cupy
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

from preprocess import preprocess
from predict import predict

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge, ElasticNet

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

model_path = "./model"
results_path = "./results"

os.makedirs(model_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

class train:
    def __init__(self, model_choice=None, nrows=None, reuse=False, version=None, scale_y=False):
        self.model = None
        self.model_choice = model_choice
        self.param_dist = None
        self.nrows = nrows
        self.reuse = reuse
        self.scale_y = scale_y
        self.version = version
        self.scaler = None
        self.preprocess = preprocess(test=False, nrows=self.nrows, reuse=self.reuse, version=self.version, keep_feature_names=False)
        
    def get_model(self):
        match self.model_choice:
            case "xgboost":
                self.param_dist = {
                    "booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    "reg_alpha": [0], # [0,2.5,5]
                    "reg_lambda": [0], # [0, 1, 5, 10]
                    "n_estimators": [1500],
                    "max_depth": [15],
                    "learning_rate": [0.1],
                    "min_child_weight": [5], #[1, 5, 10]
                    "subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    "num_parallel_tree": [10],
                    "tree_method": ["hist"],
                    "device": ["cuda"],
                    "verbosity": [2],
                    "n_jobs": [-1]
                }
                self.X = cupy.array(self.X)
                self.model = XGBRegressor()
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
            case "stacking_v1":
                self.param_dist = {
                    "xgb__booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    "xgb__reg_alpha": [0], # [0,2.5,5]
                    "xgb__reg_lambda": [0], # [0, 1, 5, 10]
                    "xgb__n_estimators": [1500],
                    "xgb__max_depth": [15],
                    "xgb__learning_rate": [0.1],
                    "xgb__min_child_weight": [5], #[1, 5, 10]
                    "xgb__subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb__colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb__colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb__colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb__max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    "xgb__num_parallel_tree": [6, 8, 10],
                    "xgb__tree_method": ["hist"],
                    "xgb__device": ["cuda"],
                    "xgb__verbosity": [2],

                    "lgbm__boosting_type": ["gbdt"],  # ["gbdt", "dart", "rf"]
                    "lgbm__n_estimators": [1500],
                    "lgbm__learning_rate": [0.1],
                    "lgbm__max_depth": [15],
                    "lgbm__num_leaves": [512],
                    "lgbm__lambda_l1": [0],
                    "lgbm__lambda_l2": [0],
                    "lgbm__bagging_fraction": [0.6],
                    "lgbm__feature_fraction": [0.6],
                    "lgbm__min_child_samples": [5],
                    "lgbm__tree_type": ["voting"],
                    "lgbm__max_bin": [255],
                    "lgbm__device": ["gpu"],
                    "lgbm__verbosity": [-1],

                    "ridge__alpha": [1.0],

                    "final_estimator__alpha": [0.1],
                    "final_estimator__l1_ratio": [0.5],
                }
                # Stacking
                # self.X = cupy.array(self.X)
                self.model = StackingRegressor(
                    estimators=[
                        ("xgb", XGBRegressor()),
                        ("lgbm", LGBMRegressor()),
                        ("ridge", Ridge())
                    ],
                    final_estimator=ElasticNet(),
                    cv=5,
                )
            case "stacking_v2":
                self.param_dist = {
                    # "xgb0__booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    # "xgb0__reg_alpha": [0], # [0,2.5,5]
                    # "xgb0__reg_lambda": [0], # [0, 1, 5, 10]
                    # "xgb0__n_estimators": [1500],
                    # "xgb0__max_depth": [12],
                    # "xgb0__learning_rate": [0.1],
                    # "xgb0__min_child_weight": [5], #[1, 5, 10]
                    # "xgb0__subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    # "xgb0__colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    # "xgb0__colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    # "xgb0__colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    # "xgb0__max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    # "xgb0__num_parallel_tree": [1],
                    # "xgb0__tree_method": ["hist"],
                    # "xgb0__device": ["cuda"],

                    "xgb1__booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    "xgb1__reg_alpha": [0], # [0,2.5,5]
                    "xgb1__reg_lambda": [0], # [0, 1, 5, 10]
                    "xgb1__n_estimators": [500],
                    "xgb1__max_depth": [6],
                    "xgb1__learning_rate": [0.1],
                    "xgb1__min_child_weight": [5], #[1, 5, 10]
                    "xgb1__subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb1__colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb1__colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb1__colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb1__max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    "xgb1__num_parallel_tree": [2],
                    "xgb1__tree_method": ["hist"],
                    "xgb1__device": ["cuda"],

                    "xgb2__booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    "xgb2__reg_alpha": [0], # [0,2.5,5]
                    "xgb2__reg_lambda": [0], # [0, 1, 5, 10]
                    "xgb2__n_estimators": [300],
                    "xgb2__max_depth": [9],
                    "xgb2__learning_rate": [0.1],
                    "xgb2__min_child_weight": [5], #[1, 5, 10]
                    "xgb2__subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb2__colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb2__colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb2__colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb2__max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    "xgb2__num_parallel_tree": [2],
                    "xgb2__tree_method": ["hist"],
                    "xgb2__device": ["cuda"],
                    
                    "lgbm__n_estimators": [800],
                    "lgbm__max_depth": [8],
                    "lgbm__num_leaves": [128],
                    "lgbm__learning_rate": [0.1],
                    "lgbm__subsample": [0.7],
                    "lgbm__colsample_bytree": [0.7],
                    "lgbm__device": ["gpu"],

                    # --- Ridge ---
                    "ridge__alpha": [10.0],

                    "final_estimator__alpha": [0.1],
                    "final_estimator__l1_ratio": [0.5],
                }
                # self.X = cupy.array(self.X)
                self.model = StackingRegressor(
                    estimators=[
                        # ("xgb0", XGBRegressor()),
                        ("xgb1", XGBRegressor()),
                        ("xgb2", XGBRegressor()),
                        ("lgbm", LGBMRegressor()),
                        ("ridge", Ridge())
                    ],
                    final_estimator=ElasticNet(),
                    n_jobs=1,
                    verbose=2,
                    cv=5,
                )

            case "stacking_v3":
                self.param_dist = {
                    "xgb0__booster": ["gbtree"], # ["gbtree","gblinear","dart"]
                    "xgb0__reg_alpha": [0], # [0,2.5,5]
                    "xgb0__reg_lambda": [0], # [0, 1, 5, 10]
                    "xgb0__n_estimators": [1500],
                    "xgb0__max_depth": [15],
                    "xgb0__learning_rate": [0.1],
                    "xgb0__min_child_weight": [5], #[1, 5, 10]
                    "xgb0__subsample": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb0__colsample_bytree": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb0__colsample_bylevel":  [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb0__colsample_bynode": [0.6], # [0.4, 0.6, 0.8, 1.0]
                    "xgb0__max_bin": [256], # [64, 128, 256, 512, 768, 1024]
                    "xgb0__num_parallel_tree": [10],
                    "xgb0__tree_method": ["hist"],
                    "xgb0__device": ["cuda"],
                    "xgb0__verbosity": [2],
                    
                    "ridge0__alpha": [10.0],
                    "ridge1__alpha": [10.0],

                    "final_estimator__alpha": [0.1],
                    "final_estimator__l1_ratio": [0.5],
                }
                # self.X = cupy.array(self.X)
                self.model = StackingRegressor(
                    estimators=[
                        ("xgb0", XGBRegressor()),
                        # ("xgb1", XGBRegressor()),
                        # ("xgb2", XGBRegressor()),
                        # ("lgbm", LGBMRegressor()),
                        ("ridge0", Ridge()),
                        ("ridge1", Ridge())
                    ],
                    final_estimator=ElasticNet(),
                    n_jobs=1,
                    verbose=2,
                    cv=5,
                )

    def save_model(self, model):
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        model_filename = f"{self.model_choice}-{self.version}-{self.nrows}-{timestamp}.joblib"
        joblib.dump(model, os.path.join(model_path, model_filename))

    def run(self):
        self.X, self.Y = self.preprocess.run()
        print("X shape:", self.X.shape)
        print("Y shape:", self.Y.shape)

        if self.scale_y:
            self.scaler = StandardScaler()
            y_array = self.Y.values
            if hasattr(y_array, "get"):  
                y_array = y_array.get()
            self.Y = self.scaler.fit_transform(y_array.reshape(-1, 1)).ravel()
            print("Scaled Y shape:", self.Y.shape)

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
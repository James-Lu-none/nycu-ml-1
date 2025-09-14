# training data: ./train-v2.xlsx
# testing data: ./test-reindex-test-v2.xlsx
# validation data: ./valid-v2.xlsx
import pandas as pd
from data_pre import data_pre
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import numpy as np

data_pre = data_pre()

preprocessor, X, Y = data_pre.preprocess()
X_trans = preprocessor.fit_transform(X)
X_trans_df = pd.DataFrame(X_trans.toarray() if hasattr(X_trans, "toarray") else X_trans)

X_trans_df.to_csv("./train-v2-pre.csv", index=False)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200, 
        n_jobs=-1,
        verbose=2
    ))
])

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model.fit(x_train, y_train)

print("Train R²:", model.score(x_train, y_train))
print("Test R²:", model.score(x_test, y_test))
# training data: ./train-v2.xlsx
# testing data: ./test-reindex-test-v2.xlsx
# validation data: ./valid-v2.xlsx
from data_pre import data_pre
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

data_pre = data_pre()

preprocessor, X, Y = data_pre.preprocess()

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
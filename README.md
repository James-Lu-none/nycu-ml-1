[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zsKciNYl)

## note

!! in order to migitate feature_names mismatch, we have to append the vaild and training data below the test data to have the full feature parsed

A. history/grid_xgboost_v4_2025-09-15T11-08-24.csv  "{'learning_rate': 0.1, 'max_depth': 20, 'n_estimators': 1000}"
B. history/grid_xgboost_v4_2025-09-15T11-16-02.csv "{'learning_rate': 0.1, 'max_depth': 20, 'n_estimators': 100}"

Apparently case B compare to A has less estimator and slightly lower R2 score, but the MAE score: A(13338667.7134) > B(13209208.0331)

## init

download dataset and unzip and put it under ./data

```
data/
├── test-reindex-test-v2.1.xlsx
├── train-v2.xlsx
└── valid-v2.xlsx
```

## available commands

```bash
# use data preprocessor v4 to preprocess 100 rows of data to train model xgboost
python3 train.py --nrow 100 --version v4 --model_choice xgboost 
# use data preprocessor v4 to preprocess all data to train model xgboost
python3 train.py --version v4 --model_choice xgboost
# reuse data that is generated previously by data preprocessor v4 to speed up
python3 train.py --reuse True --version v4 --model_choice xgboost

# predict test data only
python3 predict.py
# preprocess data only
python3 preprocess.py --reuse True --version v4
# visualization
python3 visualize.py
```

## RandomForestRegressor

```
[Parallel(n_jobs=-1)]: Done 200 out of 200 | elapsed: 100.1min finished
[Parallel(n_jobs=20)]: Using backend ThreadingBackend with 20 concurrent workers.
[Parallel(n_jobs=20)]: Done   1 tasks      | elapsed:    0.5s
[Parallel(n_jobs=20)]: Done 122 tasks      | elapsed:    3.4s
[Parallel(n_jobs=20)]: Done 200 out of 200 | elapsed:    5.4s finished
Train R²: 0.9850859524376807
[Parallel(n_jobs=20)]: Using backend ThreadingBackend with 20 concurrent workers.
[Parallel(n_jobs=20)]: Done   1 tasks      | elapsed:    0.1s
[Parallel(n_jobs=20)]: Done 122 tasks      | elapsed:    0.9s
[Parallel(n_jobs=20)]: Done 200 out of 200 | elapsed:    1.3s finished
Test R²: 0.8356950745726461
```

## xgboost

### v3

``` -> 4159092.3179
(.venv) user@super:~/workspace/1-taiwan-house-sale-price-prediction-challenge-James-Lu-none$ python3 train.py --reuse True --version v3 --model_choice xgboost
INFO: Pandarallel will run on 24 workers.
INFO: Pandarallel will use Memory file system to transfer data between the main process and workers.
pre_X: data/pre-X/v3/None
pre_Y: data/pre-Y/v3/None
Loading preprocessed data...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'pandas.core.frame.DataFrame'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (467717, 353)
Y shape: (467717, 1)
Fitting 5 folds for each of 1 candidates, totalling 5 fits
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=700; total time=  45.0s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=700; total time=  44.4s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=700; total time=  45.6s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=700; total time=  44.1s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=700; total time=  46.3s
Best parameters: {'learning_rate': 0.05, 'max_depth': 20, 'n_estimators': 700}
Best CV MAE score: -705519.0
Best R2 score: 0.814229691028595
Test MAE: 699937.125
Test R2: 0.8194459676742554
Removing previous preprocessed data...
Loading test data...
testdata_len: 47073, traindata_len: 455787, validdata_len: 11994
processing data...
perform data transformation...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'NoneType'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (47073, 353)
Predicted Y shape: (47073,)
```

``` -> 3880921.5409
(.venv) user@super:~/workspace/1-taiwan-house-sale-price-prediction-challenge-James-Lu-none$ python3 train.py --reuse True --version v3 --model_choice xgboost
INFO: Pandarallel will run on 24 workers.
INFO: Pandarallel will use Memory file system to transfer data between the main process and workers.
pre_X: data/pre-X/v3/None
pre_Y: data/pre-Y/v3/None
Loading preprocessed data...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'pandas.core.frame.DataFrame'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (467717, 353)
Y shape: (467717, 1)
Fitting 5 folds for each of 1 candidates, totalling 5 fits
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=500; total time=  34.3s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=500; total time=  34.1s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=500; total time=  34.3s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=500; total time=  33.7s
[CV] END .learning_rate=0.05, max_depth=20, n_estimators=500; total time=  35.1s
Best parameters: {'learning_rate': 0.05, 'max_depth': 20, 'n_estimators': 500}
Best CV MAE score: -762360.7
Best R2 score: 0.8135130286216736
Test MAE: 758139.5625
Test R2: 0.8191909790039062
Removing previous preprocessed data...
Loading test data...
testdata_len: 47073, traindata_len: 455787, validdata_len: 11994
processing data...
perform data transformation...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'NoneType'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (47073, 353)
Predicted Y shape: (47073,)
```

``` -> 4025111.8668
(.venv) user@super:~/workspace/1-taiwan-house-sale-price-prediction-challenge-James-Lu-none$ python3 train.py --reuse True --version v3 --model_choice xgboost
INFO: Pandarallel will run on 24 workers.
INFO: Pandarallel will use Memory file system to transfer data between the main process and workers.
pre_X: data/pre-X/v3/None
pre_Y: data/pre-Y/v3/None
Loading preprocessed data...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'pandas.core.frame.DataFrame'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (467717, 353)
Y shape: (467717, 1)
Fitting 5 folds for each of 1 candidates, totalling 5 fits
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.2min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.2min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.2min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.2min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.3min
Best parameters: {'learning_rate': 0.05, 'max_depth': 30, 'n_estimators': 500}
Best CV MAE score: -638798.6
Best R2 score: 0.8129843950271607
Test MAE: 626580.0
Test R2: 0.8190559148788452
Removing previous preprocessed data...
Loading test data...
testdata_len: 47073, traindata_len: 455787, validdata_len: 11994
processing data...
Decision Tree Classificationperform data transformation...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'NoneType'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (47073, 353)
Predicted Y shape: (47073,)
```

### v4


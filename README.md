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

## preprocess data versions

### v1

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with StandardScaler

### v2

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with MinMaxScaler
- feature "總樓層數" is moved to numeric feature
- feature "建案名稱", "棟及號" are dropped

### v3

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with RobustScaler
- feature "總樓層數" is moved to numeric feature
- feature "建案名稱", "棟及號" are dropped
- "交易筆棟數" is parsed into three numeric features: 交易筆棟數-土地, 交易筆棟數-建物, 交易筆棟數-車位

### v4

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with MaxAbsScaler
- feature "總樓層數" is moved to numeric feature
- feature "建案名稱", "棟及號" are dropped
- "交易筆棟數" is parsed into three numeric features: 交易筆棟數-土地, 交易筆棟數-建物, 交易筆棟數-車位
- filtered out some outliers in "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛"

### v5 (best so far)

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with MaxAbsScaler
- feature "總樓層數" is moved to numeric feature
- feature "建案名稱", "棟及號" are dropped
- "交易筆棟數" is parsed into three numeric features: 交易筆棟數-土地, 交易筆棟數-建物, 交易筆棟數-車位
- filtered out some outliers in "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛"
- filtered out some outliers in "土地移轉總面積平方公尺" and "總價元"

### v6

- 交易年月日 is converted to year, month, weekday
- categorical features are one-hot encoded
- numerical features are scaled with MaxAbsScaler
- feature "總樓層數" is moved to numeric feature
- feature "建案名稱", "棟及號" are dropped
- "交易筆棟數" is parsed into three numeric features: 交易筆棟數-土地, 交易筆棟數-建物, 交易筆棟數-車位
- filtered out some outliers in "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛"
- filtered out some outliers in "土地移轉總面積平方公尺" and "總價元"
- removed "移轉層次" from categorical features

## available commands

### regression approaches

```bash
# use data preprocessor v5 to preprocess 100 rows of data to train model xgboost
python3 train.py --nrow 100 --version v5 --model_choice xgboost 
# use data preprocessor v5 to preprocess all data to train model xgboost
python3 train.py --version v5 --model_choice xgboost
# reuse data that is generated previously by data preprocessor v5 to speed up
python3 train.py --reuse --version v5 --model_choice xgboost
# scale y
python3 train.py --reuse --scale_y --version v5 --model_choice xgboost

# predict test data only
python3 predict.py

# preprocess data only
python3 preprocess.py --version v5
python3 preprocess.py --reuse --version v5

# visualization
python3 visualize.py
```

### Neural Network approaches

```bash
# use data preprocessor v5 to process all data to train model dnn_v1_ext, and will predict test data after training
python3 train_nn.py --model_choice dnn_v1_ext --reuse --version v5 --scale_y

# predict preprocessed test data
python3 predict_nn.py --model_choice dnn_v1_ext --model_dir history/best/model/dnn_v1_ext_v5_2025-10-05T06-47-31 --version v5 --reuse
# predict using all cross validation models and average the results
python3 predict_nn.py --model_choice dnn_v1_ext --model_dir history/best/dnn_v1_ext_v5_2025-10-05T06-47-31 --version v5 --reuse --use_cvs
```

## neural network approaches

### dnn_v1

```
Fold MAEs: [1240608.25, 1256682.125, 1265403.25, 1193372.75, 1171852.875]
Mean MAE: 1225583.85
Saved final model from fold 5 to ./model/dnn_v1_v5_2025-10-04T08-18-08/model_final.pt

submit: 2487177.3710
```

### dnn_v1_ext

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.3, 0.3, 0]
Fold MAEs: [850625.9375, 883422.0, 840675.6875, 870826.875, 858236.875]
Mean MAE: 860757.475
Saved final model from fold 3 to ./model/dnn_v1_ext_v5_2025-10-06T09-16-03/model_final.pt

submits: 
usecvs-False: 2683518.7292
usecvs-True: 2430167.1813
```

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.25, 0.25, 0]
Fold MAEs: [940064.4375, 873072.4375, 891805.6875, 929778.875, 866248.6875]
Mean MAE: 900194.025
Saved final model from fold 5 to ./model/dnn_v1_ext_v5_2025-10-06T09-49-23/model_final.pt

submits:
usecvs-False: 2519823.6007
usecvs-True: 2407763.2614
```

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.2, 0.2, 0]
Fold MAEs: [886554.5, 852039.125, 862133.4375, 850297.5625, 857256.625]
Mean MAE: 861656.25
Saved final model from fold 4 to ./model/dnn_v1_ext_v5_2025-10-06T09-16-26/model_final.pt

submits: 
usecvs-False: 2511481.4099
usecvs-True: 2393777.0055
```

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.15, 0.15, 0]
Fold MAEs: [803774.625, 817194.3125, 831948.625, 778852.0, 803775.6875]
Mean MAE: 807109.05
Saved final model from fold 4 to ./model/dnn_v1_ext_v5_2025-10-06T09-49-35/model_final.pt

submits: 
usecvs-False: 2550385.9205
usecvs-True: 2394293.9338
```

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.1, 0.1, 0]
Fold MAEs: [752225.0625, 771252.875, 756377.9375, 745733.0625, 760279.8125]
Mean MAE: 757173.75
Saved final model from fold 4 to ./model/dnn_v1_ext_v5_2025-10-06T11-06-22/model_final.pt

submit: 
usecvs-False: 2595170.1479
usecvs-True: 2351787.5687
```

```
hidden_sizes = [512, 256, 128, 64]
dropouts = [0, 0.05, 0.05, 0]
Fold MAEs: [726560.5625, 712084.6875, 678651.9375, 684868.0625, 714274.75]
Mean MAE: 703288.0
Saved final model from fold 3 to ./model/dnn_v1_ext_v5_2025-10-06T11-06-33/model_final.pt

submit: 
usecvs-False: 2377851.7083
usecvs-True: 2352317.7118
```

### dnn_v1_ext_v2

```
hidden_sizes = [512, 512, 256, 256, 128, 64]
dropouts = [0, 0.2, 0.2, 0.2, 0, 0]
Fold MAEs: [655887.0, 688377.0625, 666850.0625, 672434.3125, 711679.75]
Mean MAE: 679045.6375
Saved final model from fold 1 to ./model/dnn_v1_ext_v2_v5_2025-10-05T09-48-19/model_final.pt

submits: 
usecvs-False: 2565788.9246
usecvs-True: 2357676.9653

=> shows that using cross validation models to predict and average the results is slightly better (by 8.11%)
```

```
hidden_sizes = [512, 512, 256, 256, 128, 64]
dropouts = [0, 0.2, 0.3, 0.3, 0.2, 0]
Fold MAEs: [733738.625, 687200.75, 723464.4375, 944811.6875, 684622.9375]
Mean MAE: 754767.6875
Saved final model from fold 5 to ./model/dnn_v1_ext_v2_v5_2025-10-05T10-26-30/model_final.pt

submit:
```

```
hidden_sizes = [512, 512, 256, 256, 128, 64]
dropouts = [0, 0.3, 0.3, 0.3, 0.3, 0]
Fold MAEs: [708870.3125, 705738.6875, 944164.6875, 699016.0, 711155.1875]
Mean MAE: 753788.975
Saved final model from fold 4 to ./model/dnn_v1_ext_v2_v5_2025-10-05T10-22-46/model_final.pt

submit:
```

### dnn_v2

```
Fold MAEs: [1165582.875, 1249735.875, 1157765.25, 1115201.75, 1208938.625]
Mean MAE: 1179444.875
Saved final model from fold 4 to ./model/dnn_v2_v5_2025-10-04T08-21-05/model_final.pt

submit: 2864706.8431
```

### lstm_v2

```
Fold MAEs: [956984.9375, 971275.875, 978637.9375, 957400.0, 1050912.0]
Mean MAE: 983042.15
Saved final model from fold 1 to ./model/lstm_v2_v5_2025-10-04T10-16-40/model_final.pt

submit: 2954257.8955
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

## stacking

```
Model 0 with params {'booster': 'gbtree', 'colsample_bylevel': 0.6, 'colsample_bynode': 0.6, 'colsample_bytree': 0.6, 'learning_rate': 0.1, 'max_bin': 256, 'max_depth': 15, 'min_child_weight': 5, 'n_estimators': 1500, 'num_parallel_tree': 11, 'reg_alpha': 0, 'reg_lambda': 0, 'subsample': 0.6}
Test MAE for model 0: 3037536.921810373
================================
Model 1 with params {'booster': 'gbtree', 'colsample_bylevel': 0.6, 'colsample_bynode': 0.6, 'colsample_bytree': 0.6, 'learning_rate': 0.1, 'max_bin': 256, 'max_depth': 15, 'min_child_weight': 5, 'n_estimators': 1500, 'num_parallel_tree': 12, 'reg_alpha': 0, 'reg_lambda': 0, 'subsample': 0.6}
Test MAE for model 1: 3057675.9962123325
================================
Model 2 with params {'booster': 'gbtree', 'colsample_bylevel': 0.6, 'colsample_bynode': 0.6, 'colsample_bytree': 0.6, 'learning_rate': 0.1, 'max_bin': 256, 'max_depth': 15, 'min_child_weight': 5, 'n_estimators': 1500, 'num_parallel_tree': 13, 'reg_alpha': 0, 'reg_lambda': 0, 'subsample': 0.6}
Test MAE for model 2: 3036911.60852365
********************************
Best model is model 2 with params {'booster': 'gbtree', 'colsample_bylevel': 0.6, 'colsample_bynode': 0.6, 'colsample_bytree': 0.6, 'learning_rate': 0.1, 'max_bin': 256, 'max_depth': 15, 'min_child_weight': 5, 'n_estimators': 1500, 'num_parallel_tree': 13, 'reg_alpha': 0, 'reg_lambda': 0, 'subsample': 0.6} and MAE 3036911.60852365
```

## xgboost

### train time estimation

```log
<!-- xgboost v3 -->
X shape: (467717, 534)
Y shape: (467717, 1)
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=500; total time= 1.2min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=500; total time= 1.1min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=500; total time= 1.1min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=500; total time= 1.4min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=750; total time= 1.3min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=750; total time= 1.4min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=750; total time= 1.4min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=750; total time= 1.4min
[CV] END .learning_rate=0.01, max_depth=20, n_estimators=750; total time= 1.7min
[CV] END learning_rate=0.01, max_depth=20, n_estimators=1000; total time= 1.6min
[CV] END learning_rate=0.01, max_depth=20, n_estimators=1000; total time= 1.7min
[CV] END learning_rate=0.01, max_depth=20, n_estimators=1000; total time= 1.6min
[CV] END learning_rate=0.01, max_depth=20, n_estimators=1000; total time= 1.7min
[CV] END learning_rate=0.01, max_depth=20, n_estimators=1000; total time= 2.0min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=500; total time= 5.9min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=500; total time= 6.0min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=500; total time= 5.9min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=500; total time= 5.9min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=500; total time= 6.6min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=750; total time= 7.2min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=750; total time= 7.3min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=750; total time= 7.2min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=750; total time= 7.4min
[CV] END .learning_rate=0.01, max_depth=30, n_estimators=750; total time= 8.3min
[CV] END learning_rate=0.01, max_depth=30, n_estimators=1000; total time= 8.0min
[CV] END learning_rate=0.01, max_depth=30, n_estimators=1000; total time= 8.1min
[CV] END learning_rate=0.01, max_depth=30, n_estimators=1000; total time= 8.0min
[CV] END learning_rate=0.01, max_depth=30, n_estimators=1000; total time= 8.4min
[CV] END learning_rate=0.01, max_depth=30, n_estimators=1000; total time= 9.3min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=500; total time=13.1min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=500; total time=13.2min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=500; total time=13.2min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=500; total time=13.2min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=500; total time=13.9min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=750; total time=17.7min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=750; total time=18.1min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=750; total time=17.9min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=750; total time=18.3min
[CV] END .learning_rate=0.01, max_depth=40, n_estimators=750; total time=19.7min
[CV] END learning_rate=0.01, max_depth=40, n_estimators=1000; total time=20.3min
[CV] END learning_rate=0.01, max_depth=40, n_estimators=1000; total time=20.5min
[CV] END learning_rate=0.01, max_depth=40, n_estimators=1000; total time=20.5min
```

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

``` -> 13265477.8758
(.venv) user@super:~/workspace/1-taiwan-house-sale-price-prediction-challenge-James-Lu-none$ python3 train.py --reuse True --version v4 --model_choice xgboost
INFO: Pandarallel will run on 24 workers.
INFO: Pandarallel will use Memory file system to transfer data between the main process and workers.
pre_X: data/pre-X/v4/None
pre_Y: data/pre-Y/v4/None
Loading preprocessed data...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'pandas.core.frame.DataFrame'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (466592, 351)
Y shape: (466592, 1)
Fitting 5 folds for each of 1 candidates, totalling 5 fits
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.3min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.4min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.3min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.4min
[CV] END .learning_rate=0.05, max_depth=30, n_estimators=500; total time= 2.4min
Training done at: 2025-09-16T16-22-15
Model type: <class 'xgboost.sklearn.XGBRegressor'>
Model parameters: {'objective': 'reg:squarederror', 'base_score': None, 'booster': None, 'callbacks': None, 'colsample_bylevel': None, 'colsample_bynode': None, 'colsample_bytree': None, 'device': 'cuda', 'early_stopping_rounds': None, 'enable_categorical': False, 'eval_metric': None, 'feature_types': None, 'feature_weights': None, 'gamma': None, 'grow_policy': None, 'importance_type': None, 'interaction_constraints': None, 'learning_rate': 0.05, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 30, 'max_leaves': None, 'min_child_weight': None, 'missing': nan, 'monotone_constraints': None, 'multi_strategy': None, 'n_estimators': 500, 'n_jobs': None, 'num_parallel_tree': None, 'random_state': None, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': None, 'subsample': None, 'tree_method': 'hist', 'validate_parameters': None, 'verbosity': None}
Best parameters: {'learning_rate': 0.05, 'max_depth': 30, 'n_estimators': 500}
Best CV MAE score: -603125.3875
Best R2 score: 0.9606614947319031
Test MAE: 579911.25
Test R2: 0.8925337195396423
Removing previous preprocessed data...
Loading test data...
testdata_len: 47073, traindata_len: 455787, validdata_len: 11994
processing data...
perform data transformation...
Dropping feature names...
type of X: <class 'pandas.core.frame.DataFrame'>
type of Y: <class 'NoneType'>
X and Y should be <class 'pandas.core.frame.DataFrame'>
X shape: (47073, 351)
Predicted Y shape: (47073,)
Prediction done at:  2025-09-16T16-23-28
Model type: <class 'xgboost.sklearn.XGBRegressor'>
Model parameters: {'objective': 'reg:squarederror', 'base_score': None, 'booster': None, 'callbacks': None, 'colsample_bylevel': None, 'colsample_bynode': None, 'colsample_bytree': None, 'device': 'cuda', 'early_stopping_rounds': None, 'enable_categorical': False, 'eval_metric': None, 'feature_types': None, 'feature_weights': None, 'gamma': None, 'grow_policy': None, 'importance_type': None, 'interaction_constraints': None, 'learning_rate': 0.05, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 30, 'max_leaves': None, 'min_child_weight': None, 'missing': nan, 'monotone_constraints': None, 'multi_strategy': None, 'n_estimators': 500, 'n_jobs': None, 'num_parallel_tree': None, 'random_state': None, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': None, 'subsample': None, 'tree_method': 'hist', 'validate_parameters': None, 'verbosity': None}
```

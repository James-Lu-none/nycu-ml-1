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

final project structure
```
.
├── data
│   ├── pre-test
│   │   └── v5
│   │       └── None
│   ├── pre-X
│   │   ├── v2
│   │   │   └── None
│   │   ├── v3
│   │   │   └── None
│   │   ├── v4
│   │   │   └── None
│   │   ├── v5
│   │   │   ├── 100
│   │   │   └── None
│   │   ├── v6
│   │   │   └── None
│   │   └── v7
│   │       └── None
│   ├── pre-Y
│   │   ├── v2
│   │   │   └── None
│   │   ├── v3
│   │   │   └── None
│   │   ├── v4
│   │   │   └── None
│   │   ├── v5
│   │   │   ├── 100
│   │   │   └── None
│   │   ├── v6
│   │   │   └── None
│   │   └── v7
│   │       └── None
│   ├── test-reindex-test-v2.1.xlsx
│   ├── train-v2.xlsx
│   └── valid-v2.xlsx
├── debug.py
├── device_check.py
├── history
│   ├── best
│   │   └── dnn_v1_ext_v5_2025-10-05T06-47-31
│   │       ├── binary_cols.pkl
│   │       ├── cv_train_loss_curves.png
│   │       ├── cv_val_mae_curves.png
│   │       ├── model_final.pt
│   │       ├── model_fold1.pt
│   │       ├── model_fold2.pt
│   │       ├── model_fold3.pt
│   │       ├── model_fold4.pt
│   │       ├── model_fold5.pt
│   │       ├── numeric_cols.pkl
│   │       ├── scaler_X.pkl
│   │       └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T02-42-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── grid_xgboost_v4_2025-09-15T11-08-24.csv
│   ├── grid_xgboost_v4_2025-09-15T11-16-02.csv
│   └── output_v5.png
├── image
│   ├── best_output.png
│   ├── cat_correlation_heatmap_v2.png
│   ├── cat_correlation_heatmap_v3.png
│   ├── cat_correlation_heatmap_v4.png
│   ├── cat_correlation_heatmap_v5.png
│   ├── cat_correlation_heatmap_v6.png
│   ├── cat_correlation_scatter_v2.png
│   ├── cat_correlation_scatter_v3.png
│   ├── cat_correlation_scatter_v4.png
│   ├── cat_correlation_scatter_v5.png
│   ├── cat_correlation_scatter_v6.png
│   ├── num_correlation_heatmap_v2.png
│   ├── num_correlation_heatmap_v3.png
│   ├── num_correlation_heatmap_v4.png
│   ├── num_correlation_heatmap_v5.png
│   ├── num_correlation_heatmap_v6.png
│   ├── num_correlation_scatter_v2.png
│   ├── num_correlation_scatter_v3.png
│   ├── num_correlation_scatter_v4.png
│   ├── num_correlation_scatter_v5.png
│   ├── num_correlation_scatter_v6.png
│   ├── output_.png
│   ├── output_v2.png
│   ├── output_v3.png
│   ├── output_v4.png
│   ├── output_v5.png
│   └── output_v6.png
├── model
│   ├── dnn_v1_ext_sched_v5_2025-10-05T04-55-07
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T05-33-02
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T06-06-05
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T07-27-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T08-15-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T08-42-16
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-04-30
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-08-50
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-14-10
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-14-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-48-19
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T10-22-46
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T10-26-30
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T11-54-49
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T12-23-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-09-03
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-12-00
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   └── model_fold3.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-13-10
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   └── model_fold3.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-14-08
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-22-14
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-22-47
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-23-20
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-24-13
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-25-03
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-25-57
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-26-36
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   └── model_fold5.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-29-04
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-33-16
│   ├── dnn_v1_ext_v5_2025-10-05T00-33-47
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-37-45
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   └── model_fold4.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-38-51
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-39-25
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-41-31
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-47-26
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-52-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-55-45
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-04-10
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-13-06
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-21-11
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-21-32
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-30-49
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-32-34
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-34-57
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T02-09-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T02-37-10
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T03-07-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T03-36-51
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T04-03-18
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T08-24-57
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T08-26-24
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T08-44-21
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T09-25-09
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T09-43-50
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T10-59-29
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T11-00-28
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T11-57-44
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T12-52-29
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T13-19-55
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-16-03
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-16-26
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-49-23
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-49-35
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T11-06-22
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T11-06-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T06-57-44
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-13-02
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-46-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-59-22
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T08-18-08
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T00-05-23
│   │   └── model_fold1.pt
│   ├── dnn_v1_v5_2025-10-05T02-37-31
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_val_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T02-42-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v2_v5_2025-10-04T08-21-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── lstm_v1_v5_2025-10-04T10-07-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── lstm_v2_v5_2025-10-04T10-16-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T12-42-11
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T12-55-55
│   │   └── model_fold1.pt
│   ├── mamba_v1_v5_2025-10-05T13-11-20
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T14-24-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-05-53
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-16-32
│   │   └── model_fold1.pt
│   ├── rnn_v1_v5_2025-10-04T08-27-56
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-35-41
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T09-07-57
│   │   └── model_fold1.pt
│   ├── rnn_v1_v5_2025-10-04T09-08-19
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T09-39-45
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v2_v5_2025-10-04T09-21-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v2_v5_2025-10-04T09-52-39
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── stacking_v1-v5-None-2025-10-01T16-39-12.joblib
│   ├── stacking_v1-v5-None-2025-10-01T17-41-38.joblib
│   ├── stacking_v1-v5-None-2025-10-01T19-25-45.joblib
│   ├── stacking_v1-v5-None-2025-10-02T02-08-07.joblib
│   ├── stacking_v2-v5-None-2025-10-02T03-55-46.joblib
│   ├── stacking_v2-v5-None-2025-10-03T11-56-25.joblib
│   ├── stacking_v2-v5-None-2025-10-03T12-12-02.joblib
│   ├── stacking_v2-v5-None-2025-10-03T12-25-22.joblib
│   ├── stacking_v2-v5-None-2025-10-03T14-13-31.joblib
│   ├── stacking_v2-v5-None-2025-10-03T19-10-49.joblib
│   ├── stacking_v3-v5-None-2025-10-03T18-44-01.joblib
│   ├── xgboost-v3-None-2025-09-18T09-59-35.joblib
│   ├── xgboost-v4-None-2025-09-18T09-43-15.joblib
│   ├── xgboost-v4-None-2025-10-01T02-23-53.joblib
│   ├── xgboost-v4-None-2025-10-01T03-47-52.joblib
│   ├── xgboost-v4-None-2025-10-01T04-50-37.joblib
│   ├── xgboost-v4-None-2025-10-01T05-48-36.joblib
│   ├── xgboost-v4-None-2025-10-01T06-11-18.joblib
│   ├── xgboost-v4-None-2025-10-01T06-21-16.joblib
│   ├── xgboost-v5-None-2025-09-18T09-28-32.joblib
│   ├── xgboost-v5-None-2025-10-01T06-37-43.joblib
│   ├── xgboost-v5-None-2025-10-01T08-53-01.joblib
│   ├── xgboost-v5-None-2025-10-01T09-46-37.joblib
│   ├── xgboost-v5-None-2025-10-01T10-19-13.joblib
│   ├── xgboost-v5-None-2025-10-01T10-54-10.joblib
│   ├── xgboost-v5-None-2025-10-01T11-37-42.joblib
│   ├── xgboost-v5-None-2025-10-01T11-42-50.joblib
│   ├── xgboost-v5-None-2025-10-01T11-53-14.joblib
│   ├── xgboost-v5-None-2025-10-01T12-01-23.joblib
│   ├── xgboost-v5-None-2025-10-01T12-05-54.joblib
│   ├── xgboost-v5-None-2025-10-01T12-09-41.joblib
│   ├── xgboost-v5-None-2025-10-01T12-13-16.joblib
│   ├── xgboost-v5-None-2025-10-01T12-17-09.joblib
│   ├── xgboost-v5-None-2025-10-01T12-22-17.joblib
│   ├── xgboost-v5-None-2025-10-01T12-27-22.joblib
│   ├── xgboost-v5-None-2025-10-01T12-35-10.joblib
│   ├── xgboost-v5-None-2025-10-01T12-40-14.joblib
│   ├── xgboost-v5-None-2025-10-01T12-47-36.joblib
│   ├── xgboost-v5-None-2025-10-01T13-00-51.joblib
│   ├── xgboost-v5-None-2025-10-01T13-13-30.joblib
│   ├── xgboost-v5-None-2025-10-01T13-42-02.joblib
│   ├── xgboost-v5-None-2025-10-01T14-28-19.joblib
│   ├── xgboost-v5-None-2025-10-01T14-44-56.joblib
│   ├── xgboost-v5-None-2025-10-01T15-01-20.joblib
│   ├── xgboost-v5-None-2025-10-01T15-12-03.joblib
│   ├── xgboost-v5-None-2025-10-01T15-28-03.joblib
│   ├── xgboost-v5-None-2025-10-01T15-43-27.joblib
│   ├── xgboost-v5-None-2025-10-01T16-31-08.joblib
│   ├── xgboost-v6-None-2025-09-18T08-43-46.joblib
│   ├── xgboost-v6-None-2025-10-01T07-45-25.joblib
│   ├── xgboost-v7-None-2025-09-23T09-35-36.joblib
│   └── xgboost-v7-None-2025-09-23T10-24-23.joblib
├── nn_models.py
├── output
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-22_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-26_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-42_usecvs-False.csv
│   └── pred_v5_dnn_v1_ext_2025-10-06T11-36-46_usecvs-True.csv
├── output.old
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-54-19.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T09-43-18_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T09-43-22_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T10-10-53_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T10-10-57_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-14_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-18_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-43_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-47_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T12-19-22_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T12-19-26_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-15-28_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-15-32_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-44-26_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-44-30_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-40-19_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-40-23_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-41-31_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-41-35_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-13-40_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-13-45_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-14-46_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-14-50_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T09-42-12_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T09-42-16_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-09-56_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-10-00_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-43-07_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-43-11_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-51-42_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-51-46_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-18-14_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-18-19_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-50-00_usecvs-False.csv
│   └── pred_v5_dnn_v1_ext_v2_2025-10-05T12-50-05_usecvs-True.csv
├── output.old.1
│   ├── pred_v5_dnn_v1_2025-10-04T08-20-21.csv
│   ├── pred_v5_dnn_v1_2025-10-05T02-40-18.csv
│   ├── pred_v5_dnn_v1_2025-10-05T02-44-52.csv
│   ├── pred_v5_dnn_v1_2025-10-05T06-45-57.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T00-59-09.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-10-42.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-18-08.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-28-16.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-54-19.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T02-17-54.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T02-28-11.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T03-31-57.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T04-00-58.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T04-42-14.csv
│   ├── pred_v5_dnn_v1_ext_sched_2025-10-05T06-24-48.csv
│   ├── pred_v5_dnn_v2_2025-10-04T08-26-09.csv
│   ├── pred_v5_lstm_v1_2025-10-04T10-15-56.csv
│   ├── pred_v5_lstm_v2_2025-10-04T10-25-56.csv
│   ├── pred_v5_nn_2025-10-03T22-54-29.csv
│   ├── pred_v5_rnn_v1_2025-10-04T09-40-46.csv
│   └── pred_v5_rnn_v2_2025-10-04T09-54-01.csv
├── output.old.2
│   ├── pred_v3_xgboost_2025-09-18T10-00-29.csv
│   ├── pred_v4_xgboost_2025-09-18T09-44-44.csv
│   ├── pred_v5_dnn_v1_2025-10-04T07-57-02.csv
│   ├── pred_v5_dnn_v1_2025-10-04T07-58-10.csv
│   ├── pred_v5_dnn_v1_2025-10-04T08-01-08.csv
│   ├── pred_v5_nn_2025-10-03T22-40-43.csv
│   ├── pred_v5_nn_2025-10-03T22-47-26.csv
│   ├── pred_v5_nn_2025-10-03T22-54-29.csv
│   ├── pred_v5_nn_2025-10-03T23-09-12.csv
│   ├── pred_v5_nn_2025-10-03T23-15-36.csv
│   ├── pred_v5_nn_2025-10-03T23-34-56.csv
│   ├── pred_v5_nn_2025-10-03T23-41-47.csv
│   ├── pred_v5_nn_2025-10-03T23-51-58.csv
│   ├── pred_v5_nn_2025-10-04T00-02-05.csv
│   ├── pred_v5_nn_2025-10-04T07-03-18.csv
│   ├── pred_v5_nn_2025-10-04T07-43-46.csv
│   ├── pred_v5_nn_2025-10-04T07-48-50.csv
│   ├── pred_v5_None_2025-10-04T06-13-50.csv
│   ├── pred_v5_stacking_v2_2025-10-03T14-13-34.csv
│   ├── pred_v5_stacking_v2_2025-10-03T19-10-52.csv
│   ├── pred_v5_stacking_v3_2025-10-03T18-44-05.csv
│   ├── pred_v5_xgboost_2025-09-18T09-30-26.csv
│   ├── pred_v6_xgboost_2025-09-18T08-45-34.csv
│   ├── pred_v7_xgboost_2025-09-23T09-37-59.csv
│   └── pred_v7_xgboost_2025-09-23T10-26-29.csv
├── predict_nn.py
├── predict.py
├── preprocess.py
├── __pycache__
│   ├── data_pre.cpython-312.pyc
│   ├── nn_models.cpython-312.pyc
│   ├── predict.cpython-312.pyc
│   ├── predict_nn.cpython-312.pyc
│   └── preprocess.cpython-312.pyc
├── README.md
├── record
├── requirements.txt
├── results
│   ├── grid_randomforest_v3_2025-09-15T13-01-12.csv
│   ├── grid_randomforest_v4_2025-09-16T11-03-30.csv
│   ├── grid_xgboost_v2_2025-09-16T13-08-12.csv
│   ├── grid_xgboost_v2_2025-09-16T13-18-37.csv
│   ├── grid_xgboost_v2_2025-09-16T13-22-28.csv
│   ├── grid_xgboost_v2_2025-09-16T13-28-23.csv
│   ├── grid_xgboost_v2_2025-09-16T13-30-47.csv
│   ├── grid_xgboost_v2_2025-09-16T13-34-53.csv
│   ├── grid_xgboost_v2_2025-09-16T13-59-11.csv
│   ├── grid_xgboost_v2_2025-09-16T13-59-58.csv
│   ├── grid_xgboost_v2_2025-09-16T14-03-16.csv
│   ├── grid_xgboost_v2_2025-09-16T14-09-37.csv
│   ├── grid_xgboost_v2_2025-09-16T14-13-33.csv
│   ├── grid_xgboost_v2_2025-09-16T14-14-43.csv
│   ├── grid_xgboost_v2_2025-09-16T15-00-07.csv
│   ├── grid_xgboost_v2_2025-09-16T15-02-00.csv
│   ├── grid_xgboost_v2_2025-09-16T15-03-25.csv
│   ├── grid_xgboost_v3_2025-09-15T12-36-36.csv
│   ├── grid_xgboost_v3_2025-09-16T15-04-40.csv
│   ├── grid_xgboost_v3_2025-09-16T15-25-08.csv
│   ├── grid_xgboost_v3_2025-09-16T15-32-38.csv
│   ├── grid_xgboost_v3_2025-09-16T15-40-23.csv
│   ├── grid_xgboost_v3_2025-09-16T15-56-59.csv
│   ├── grid_xgboost_v3_2025-09-16T16-47-52.csv
│   ├── grid_xgboost_v3_2025-09-16T17-14-50.csv
│   ├── grid_xgboost_v3_2025-09-16T18-49-07.csv
│   ├── grid_xgboost_v3_2025-09-18T09-59-35.csv
│   ├── grid_xgboost_v4_2025-09-15T11-44-38.csv
│   ├── grid_xgboost_v4_2025-09-16T16-22-15.csv
│   ├── grid_xgboost_v4_2025-09-17T01-56-10.csv
│   ├── grid_xgboost_v4_2025-09-17T02-11-30.csv
│   ├── grid_xgboost_v4_2025-09-17T02-19-55.csv
│   ├── grid_xgboost_v4_2025-09-17T02-36-42.csv
│   ├── grid_xgboost_v4_2025-09-17T04-02-15.csv
│   ├── grid_xgboost_v4_2025-09-18T09-43-15.csv
│   ├── grid_xgboost_v5_2025-09-17T03-05-04.csv
│   ├── grid_xgboost_v5_2025-09-17T03-53-34.csv
│   ├── grid_xgboost_v5_2025-09-17T04-46-39.csv
│   ├── grid_xgboost_v5_2025-09-17T05-40-45.csv
│   ├── grid_xgboost_v5_2025-09-17T06-08-04.csv
│   ├── grid_xgboost_v5_2025-09-17T06-13-00.csv
│   ├── grid_xgboost_v5_2025-09-17T06-41-44.csv
│   ├── grid_xgboost_v5_2025-09-17T07-03-58.csv
│   ├── grid_xgboost_v5_2025-09-17T07-28-00.csv
│   ├── grid_xgboost_v5_2025-09-17T07-39-44.csv
│   ├── grid_xgboost_v5_2025-09-17T07-52-41.csv
│   ├── grid_xgboost_v5_2025-09-17T09-14-54.csv
│   ├── grid_xgboost_v5_2025-09-18T00-03-03.csv
│   ├── grid_xgboost_v5_2025-09-18T09-28-32.csv
│   ├── grid_xgboost_v6_2025-09-17T09-28-08.csv
│   ├── grid_xgboost_v6_2025-09-18T08-43-46.csv
│   ├── grid_xgboost_v7_2025-09-23T09-35-36.csv
│   └── grid_xgboost_v7_2025-09-23T10-24-23.csv
├── train_nn.py
├── train.py
└── visualize.py

118 directories, 1022 files
.
├── data
│   ├── pre-test
│   │   └── v5
│   │       └── None
│   ├── pre-X
│   │   ├── v2
│   │   │   └── None
│   │   ├── v3
│   │   │   └── None
│   │   ├── v4
│   │   │   └── None
│   │   ├── v5
│   │   │   ├── 100
│   │   │   └── None
│   │   ├── v6
│   │   │   └── None
│   │   └── v7
│   │       └── None
│   ├── pre-Y
│   │   ├── v2
│   │   │   └── None
│   │   ├── v3
│   │   │   └── None
│   │   ├── v4
│   │   │   └── None
│   │   ├── v5
│   │   │   ├── 100
│   │   │   └── None
│   │   ├── v6
│   │   │   └── None
│   │   └── v7
│   │       └── None
│   ├── test-reindex-test-v2.1.xlsx
│   ├── train-v2.xlsx
│   └── valid-v2.xlsx
├── debug.py
├── device_check.py
├── history
│   ├── best
│   │   └── dnn_v1_ext_v5_2025-10-05T06-47-31
│   │       ├── binary_cols.pkl
│   │       ├── cv_train_loss_curves.png
│   │       ├── cv_val_mae_curves.png
│   │       ├── model_final.pt
│   │       ├── model_fold1.pt
│   │       ├── model_fold2.pt
│   │       ├── model_fold3.pt
│   │       ├── model_fold4.pt
│   │       ├── model_fold5.pt
│   │       ├── numeric_cols.pkl
│   │       ├── scaler_X.pkl
│   │       └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T02-42-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── grid_xgboost_v4_2025-09-15T11-08-24.csv
│   ├── grid_xgboost_v4_2025-09-15T11-16-02.csv
│   └── output_v5.png
├── image
│   ├── best_output.png
│   ├── cat_correlation_heatmap_v2.png
│   ├── cat_correlation_heatmap_v3.png
│   ├── cat_correlation_heatmap_v4.png
│   ├── cat_correlation_heatmap_v5.png
│   ├── cat_correlation_heatmap_v6.png
│   ├── cat_correlation_scatter_v2.png
│   ├── cat_correlation_scatter_v3.png
│   ├── cat_correlation_scatter_v4.png
│   ├── cat_correlation_scatter_v5.png
│   ├── cat_correlation_scatter_v6.png
│   ├── num_correlation_heatmap_v2.png
│   ├── num_correlation_heatmap_v3.png
│   ├── num_correlation_heatmap_v4.png
│   ├── num_correlation_heatmap_v5.png
│   ├── num_correlation_heatmap_v6.png
│   ├── num_correlation_scatter_v2.png
│   ├── num_correlation_scatter_v3.png
│   ├── num_correlation_scatter_v4.png
│   ├── num_correlation_scatter_v5.png
│   ├── num_correlation_scatter_v6.png
│   ├── output_.png
│   ├── output_v2.png
│   ├── output_v3.png
│   ├── output_v4.png
│   ├── output_v5.png
│   └── output_v6.png
├── model
│   ├── dnn_v1_ext_sched_v5_2025-10-05T04-55-07
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T05-33-02
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T06-06-05
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T07-27-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_sched_v5_2025-10-05T08-15-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T08-42-16
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-04-30
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-08-50
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-14-10
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-14-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T09-48-19
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T10-22-46
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T10-26-30
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T11-54-49
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v2_v5_2025-10-05T12-23-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-09-03
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-12-00
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   └── model_fold3.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-13-10
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   └── model_fold3.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-14-08
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-22-14
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-22-47
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-23-20
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-24-13
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-25-03
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-25-57
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-26-36
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   └── model_fold5.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-29-04
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-33-16
│   ├── dnn_v1_ext_v5_2025-10-05T00-33-47
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-37-45
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   └── model_fold4.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-38-51
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-39-25
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T00-41-31
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-47-26
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-52-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T00-55-45
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-04-10
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-13-06
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-21-11
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-21-32
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T01-30-49
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-32-34
│   │   ├── model_fold1.pt
│   │   └── model_fold2.pt
│   ├── dnn_v1_ext_v5_2025-10-05T01-34-57
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T02-09-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T02-37-10
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T03-07-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T03-36-51
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T04-03-18
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T08-24-57
│   │   └── model_fold1.pt
│   ├── dnn_v1_ext_v5_2025-10-05T08-26-24
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T08-44-21
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T09-25-09
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T09-43-50
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T10-59-29
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T11-00-28
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T11-57-44
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T12-52-29
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-05T13-19-55
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-16-03
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-16-26
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-49-23
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T09-49-35
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T11-06-22
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_ext_v5_2025-10-06T11-06-33
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T06-57-44
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-13-02
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-46-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T07-59-22
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-04T08-18-08
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T00-05-23
│   │   └── model_fold1.pt
│   ├── dnn_v1_v5_2025-10-05T02-37-31
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_val_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v1_v5_2025-10-05T02-42-34
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── dnn_v2_v5_2025-10-04T08-21-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── lstm_v1_v5_2025-10-04T10-07-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── lstm_v2_v5_2025-10-04T10-16-40
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T12-42-11
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T12-55-55
│   │   └── model_fold1.pt
│   ├── mamba_v1_v5_2025-10-05T13-11-20
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── mamba_v1_v5_2025-10-05T14-24-57
│   │   ├── binary_cols.pkl
│   │   ├── cv_train_loss_curves.png
│   │   ├── cv_val_mae_curves.png
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-05-53
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-16-32
│   │   └── model_fold1.pt
│   ├── rnn_v1_v5_2025-10-04T08-27-56
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T08-35-41
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T09-07-57
│   │   └── model_fold1.pt
│   ├── rnn_v1_v5_2025-10-04T09-08-19
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v1_v5_2025-10-04T09-39-45
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v2_v5_2025-10-04T09-21-05
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── rnn_v2_v5_2025-10-04T09-52-39
│   │   ├── binary_cols.pkl
│   │   ├── model_final.pt
│   │   ├── model_fold1.pt
│   │   ├── model_fold2.pt
│   │   ├── model_fold3.pt
│   │   ├── model_fold4.pt
│   │   ├── model_fold5.pt
│   │   ├── numeric_cols.pkl
│   │   ├── scaler_X.pkl
│   │   └── scaler_y.pkl
│   ├── stacking_v1-v5-None-2025-10-01T16-39-12.joblib
│   ├── stacking_v1-v5-None-2025-10-01T17-41-38.joblib
│   ├── stacking_v1-v5-None-2025-10-01T19-25-45.joblib
│   ├── stacking_v1-v5-None-2025-10-02T02-08-07.joblib
│   ├── stacking_v2-v5-None-2025-10-02T03-55-46.joblib
│   ├── stacking_v2-v5-None-2025-10-03T11-56-25.joblib
│   ├── stacking_v2-v5-None-2025-10-03T12-12-02.joblib
│   ├── stacking_v2-v5-None-2025-10-03T12-25-22.joblib
│   ├── stacking_v2-v5-None-2025-10-03T14-13-31.joblib
│   ├── stacking_v2-v5-None-2025-10-03T19-10-49.joblib
│   ├── stacking_v3-v5-None-2025-10-03T18-44-01.joblib
│   ├── xgboost-v3-None-2025-09-18T09-59-35.joblib
│   ├── xgboost-v4-None-2025-09-18T09-43-15.joblib
│   ├── xgboost-v4-None-2025-10-01T02-23-53.joblib
│   ├── xgboost-v4-None-2025-10-01T03-47-52.joblib
│   ├── xgboost-v4-None-2025-10-01T04-50-37.joblib
│   ├── xgboost-v4-None-2025-10-01T05-48-36.joblib
│   ├── xgboost-v4-None-2025-10-01T06-11-18.joblib
│   ├── xgboost-v4-None-2025-10-01T06-21-16.joblib
│   ├── xgboost-v5-None-2025-09-18T09-28-32.joblib
│   ├── xgboost-v5-None-2025-10-01T06-37-43.joblib
│   ├── xgboost-v5-None-2025-10-01T08-53-01.joblib
│   ├── xgboost-v5-None-2025-10-01T09-46-37.joblib
│   ├── xgboost-v5-None-2025-10-01T10-19-13.joblib
│   ├── xgboost-v5-None-2025-10-01T10-54-10.joblib
│   ├── xgboost-v5-None-2025-10-01T11-37-42.joblib
│   ├── xgboost-v5-None-2025-10-01T11-42-50.joblib
│   ├── xgboost-v5-None-2025-10-01T11-53-14.joblib
│   ├── xgboost-v5-None-2025-10-01T12-01-23.joblib
│   ├── xgboost-v5-None-2025-10-01T12-05-54.joblib
│   ├── xgboost-v5-None-2025-10-01T12-09-41.joblib
│   ├── xgboost-v5-None-2025-10-01T12-13-16.joblib
│   ├── xgboost-v5-None-2025-10-01T12-17-09.joblib
│   ├── xgboost-v5-None-2025-10-01T12-22-17.joblib
│   ├── xgboost-v5-None-2025-10-01T12-27-22.joblib
│   ├── xgboost-v5-None-2025-10-01T12-35-10.joblib
│   ├── xgboost-v5-None-2025-10-01T12-40-14.joblib
│   ├── xgboost-v5-None-2025-10-01T12-47-36.joblib
│   ├── xgboost-v5-None-2025-10-01T13-00-51.joblib
│   ├── xgboost-v5-None-2025-10-01T13-13-30.joblib
│   ├── xgboost-v5-None-2025-10-01T13-42-02.joblib
│   ├── xgboost-v5-None-2025-10-01T14-28-19.joblib
│   ├── xgboost-v5-None-2025-10-01T14-44-56.joblib
│   ├── xgboost-v5-None-2025-10-01T15-01-20.joblib
│   ├── xgboost-v5-None-2025-10-01T15-12-03.joblib
│   ├── xgboost-v5-None-2025-10-01T15-28-03.joblib
│   ├── xgboost-v5-None-2025-10-01T15-43-27.joblib
│   ├── xgboost-v5-None-2025-10-01T16-31-08.joblib
│   ├── xgboost-v6-None-2025-09-18T08-43-46.joblib
│   ├── xgboost-v6-None-2025-10-01T07-45-25.joblib
│   ├── xgboost-v7-None-2025-09-23T09-35-36.joblib
│   └── xgboost-v7-None-2025-09-23T10-24-23.joblib
├── nn_models.py
├── output
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-22_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-26_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T11-36-42_usecvs-False.csv
│   └── pred_v5_dnn_v1_ext_2025-10-06T11-36-46_usecvs-True.csv
├── output.old
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-54-19.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T09-43-18_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T09-43-22_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T10-10-53_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T10-10-57_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-14_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-18_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-43_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T11-30-47_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T12-19-22_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T12-19-26_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-15-28_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-15-32_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-44-26_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T13-44-30_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-40-19_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-40-23_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-41-31_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T09-41-35_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-13-40_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-13-45_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-14-46_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-06T10-14-50_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T09-42-12_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T09-42-16_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-09-56_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-10-00_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-43-07_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-43-11_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-51-42_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T10-51-46_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-18-14_usecvs-False.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-18-19_usecvs-True.csv
│   ├── pred_v5_dnn_v1_ext_v2_2025-10-05T12-50-00_usecvs-False.csv
│   └── pred_v5_dnn_v1_ext_v2_2025-10-05T12-50-05_usecvs-True.csv
├── output.old.1
│   ├── pred_v5_dnn_v1_2025-10-04T08-20-21.csv
│   ├── pred_v5_dnn_v1_2025-10-05T02-40-18.csv
│   ├── pred_v5_dnn_v1_2025-10-05T02-44-52.csv
│   ├── pred_v5_dnn_v1_2025-10-05T06-45-57.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T00-59-09.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-10-42.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-18-08.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-28-16.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T01-54-19.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T02-17-54.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T02-28-11.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T03-31-57.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T04-00-58.csv
│   ├── pred_v5_dnn_v1_ext_2025-10-05T04-42-14.csv
│   ├── pred_v5_dnn_v1_ext_sched_2025-10-05T06-24-48.csv
│   ├── pred_v5_dnn_v2_2025-10-04T08-26-09.csv
│   ├── pred_v5_lstm_v1_2025-10-04T10-15-56.csv
│   ├── pred_v5_lstm_v2_2025-10-04T10-25-56.csv
│   ├── pred_v5_nn_2025-10-03T22-54-29.csv
│   ├── pred_v5_rnn_v1_2025-10-04T09-40-46.csv
│   └── pred_v5_rnn_v2_2025-10-04T09-54-01.csv
├── output.old.2
│   ├── pred_v3_xgboost_2025-09-18T10-00-29.csv
│   ├── pred_v4_xgboost_2025-09-18T09-44-44.csv
│   ├── pred_v5_dnn_v1_2025-10-04T07-57-02.csv
│   ├── pred_v5_dnn_v1_2025-10-04T07-58-10.csv
│   ├── pred_v5_dnn_v1_2025-10-04T08-01-08.csv
│   ├── pred_v5_nn_2025-10-03T22-40-43.csv
│   ├── pred_v5_nn_2025-10-03T22-47-26.csv
│   ├── pred_v5_nn_2025-10-03T22-54-29.csv
│   ├── pred_v5_nn_2025-10-03T23-09-12.csv
│   ├── pred_v5_nn_2025-10-03T23-15-36.csv
│   ├── pred_v5_nn_2025-10-03T23-34-56.csv
│   ├── pred_v5_nn_2025-10-03T23-41-47.csv
│   ├── pred_v5_nn_2025-10-03T23-51-58.csv
│   ├── pred_v5_nn_2025-10-04T00-02-05.csv
│   ├── pred_v5_nn_2025-10-04T07-03-18.csv
│   ├── pred_v5_nn_2025-10-04T07-43-46.csv
│   ├── pred_v5_nn_2025-10-04T07-48-50.csv
│   ├── pred_v5_None_2025-10-04T06-13-50.csv
│   ├── pred_v5_stacking_v2_2025-10-03T14-13-34.csv
│   ├── pred_v5_stacking_v2_2025-10-03T19-10-52.csv
│   ├── pred_v5_stacking_v3_2025-10-03T18-44-05.csv
│   ├── pred_v5_xgboost_2025-09-18T09-30-26.csv
│   ├── pred_v6_xgboost_2025-09-18T08-45-34.csv
│   ├── pred_v7_xgboost_2025-09-23T09-37-59.csv
│   └── pred_v7_xgboost_2025-09-23T10-26-29.csv
├── predict_nn.py
├── predict.py
├── preprocess.py
├── __pycache__
│   ├── data_pre.cpython-312.pyc
│   ├── nn_models.cpython-312.pyc
│   ├── predict.cpython-312.pyc
│   ├── predict_nn.cpython-312.pyc
│   └── preprocess.cpython-312.pyc
├── README.md
├── record
├── requirements.txt
├── results
│   ├── grid_randomforest_v3_2025-09-15T13-01-12.csv
│   ├── grid_randomforest_v4_2025-09-16T11-03-30.csv
│   ├── grid_xgboost_v2_2025-09-16T13-08-12.csv
│   ├── grid_xgboost_v2_2025-09-16T13-18-37.csv
│   ├── grid_xgboost_v2_2025-09-16T13-22-28.csv
│   ├── grid_xgboost_v2_2025-09-16T13-28-23.csv
│   ├── grid_xgboost_v2_2025-09-16T13-30-47.csv
│   ├── grid_xgboost_v2_2025-09-16T13-34-53.csv
│   ├── grid_xgboost_v2_2025-09-16T13-59-11.csv
│   ├── grid_xgboost_v2_2025-09-16T13-59-58.csv
│   ├── grid_xgboost_v2_2025-09-16T14-03-16.csv
│   ├── grid_xgboost_v2_2025-09-16T14-09-37.csv
│   ├── grid_xgboost_v2_2025-09-16T14-13-33.csv
│   ├── grid_xgboost_v2_2025-09-16T14-14-43.csv
│   ├── grid_xgboost_v2_2025-09-16T15-00-07.csv
│   ├── grid_xgboost_v2_2025-09-16T15-02-00.csv
│   ├── grid_xgboost_v2_2025-09-16T15-03-25.csv
│   ├── grid_xgboost_v3_2025-09-15T12-36-36.csv
│   ├── grid_xgboost_v3_2025-09-16T15-04-40.csv
│   ├── grid_xgboost_v3_2025-09-16T15-25-08.csv
│   ├── grid_xgboost_v3_2025-09-16T15-32-38.csv
│   ├── grid_xgboost_v3_2025-09-16T15-40-23.csv
│   ├── grid_xgboost_v3_2025-09-16T15-56-59.csv
│   ├── grid_xgboost_v3_2025-09-16T16-47-52.csv
│   ├── grid_xgboost_v3_2025-09-16T17-14-50.csv
│   ├── grid_xgboost_v3_2025-09-16T18-49-07.csv
│   ├── grid_xgboost_v3_2025-09-18T09-59-35.csv
│   ├── grid_xgboost_v4_2025-09-15T11-44-38.csv
│   ├── grid_xgboost_v4_2025-09-16T16-22-15.csv
│   ├── grid_xgboost_v4_2025-09-17T01-56-10.csv
│   ├── grid_xgboost_v4_2025-09-17T02-11-30.csv
│   ├── grid_xgboost_v4_2025-09-17T02-19-55.csv
│   ├── grid_xgboost_v4_2025-09-17T02-36-42.csv
│   ├── grid_xgboost_v4_2025-09-17T04-02-15.csv
│   ├── grid_xgboost_v4_2025-09-18T09-43-15.csv
│   ├── grid_xgboost_v5_2025-09-17T03-05-04.csv
│   ├── grid_xgboost_v5_2025-09-17T03-53-34.csv
│   ├── grid_xgboost_v5_2025-09-17T04-46-39.csv
│   ├── grid_xgboost_v5_2025-09-17T05-40-45.csv
│   ├── grid_xgboost_v5_2025-09-17T06-08-04.csv
│   ├── grid_xgboost_v5_2025-09-17T06-13-00.csv
│   ├── grid_xgboost_v5_2025-09-17T06-41-44.csv
│   ├── grid_xgboost_v5_2025-09-17T07-03-58.csv
│   ├── grid_xgboost_v5_2025-09-17T07-28-00.csv
│   ├── grid_xgboost_v5_2025-09-17T07-39-44.csv
│   ├── grid_xgboost_v5_2025-09-17T07-52-41.csv
│   ├── grid_xgboost_v5_2025-09-17T09-14-54.csv
│   ├── grid_xgboost_v5_2025-09-18T00-03-03.csv
│   ├── grid_xgboost_v5_2025-09-18T09-28-32.csv
│   ├── grid_xgboost_v6_2025-09-17T09-28-08.csv
│   ├── grid_xgboost_v6_2025-09-18T08-43-46.csv
│   ├── grid_xgboost_v7_2025-09-23T09-35-36.csv
│   └── grid_xgboost_v7_2025-09-23T10-24-23.csv
├── train_nn.py
├── train.py
└── visualize.py

118 directories, 1022 files
```
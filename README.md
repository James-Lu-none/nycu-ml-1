[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zsKciNYl)

## note

!! in order to migitate feature_names mismatch, we have to append the vaild and training data below the test data to have the full feature parsed

A. history/grid_xgboost_v4_2025-09-15T11-08-24.csv  "{'learning_rate': 0.1, 'max_depth': 20, 'n_estimators': 1000}"
B. history/grid_xgboost_v4_2025-09-15T11-16-02.csv "{'learning_rate': 0.1, 'max_depth': 20, 'n_estimators': 100}"

Apparently case B compare to A has less estimator and slightly lower R2 score, but the MAE score: A(13338667.7134) > B(13209208.0331)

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

## xgboost v3

```
X shape: (455724, 350)
Y shape: (455724,)
/home/user/workspace/.venv/lib/python3.12/site-packages/xgboost/core.py:729: UserWarning: [18:00:43] WARNING: /workspace/src/common/error_msg.cc:58: Falling back to prediction using DMatrix due to mismatched devices. This might lead to higher memory usage and slower performance. XGBoost is running on: cuda:0, while the input data is on: cpu.
Potential solutions:

- Use a data structure that matches the device ordinal in the booster.
- Set the device for booster before call to inplace_predict.

This warning will only be shown once.

  return func(**kwargs)
Train R²: 0.9969009160995483
Test R²: 0.9507021307945251
```

```
X shape: (467717, 350)
Y shape: (467717,)
/home/user/workspace/.venv/lib/python3.12/site-packages/xgboost/core.py:729: UserWarning: [18:02:40] WARNING: /workspace/src/common/error_msg.cc:58: Falling back to prediction using DMatrix due to mismatched devices. This might lead to higher memory usage and slower performance. XGBoost is running on: cuda:0, while the input data is on: cpu.
Potential solutions:
- Use a data structure that matches the device ordinal in the booster.
- Set the device for booster before call to inplace_predict.

This warning will only be shown once.

  return func(**kwargs)
Train R²: 0.9961031675338745
Test R²: 0.9414263963699341
```
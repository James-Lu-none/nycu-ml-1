# training data: ./train-v2.xlsx
# testing data: ./test-reindex-test-v2.xlsx
# validation data: ./valid-v2.xlsx
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from data_pre import data_pre

data_pre = data_pre()

preprocessor, X = data_pre.preprocess()
X_trans = preprocessor.fit_transform(X)
X_trans_df = pd.DataFrame(X_trans.toarray() if hasattr(X_trans, "toarray") else X_trans)

X_trans_df.to_csv("./train-v2-pre.csv", index=False)
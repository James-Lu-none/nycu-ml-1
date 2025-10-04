import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from preprocess import preprocess
from nn_models import dnn_v1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

prep = preprocess(test=True, nrows=None, reuse=False, version="v5", keep_feature_names=True)
X_test_df, _ = prep.run()

dir = "model/dnn_v1_v5_2025-10-04T06-57-44"
# load scalers & columns
scaler_X = joblib.load(os.path.join(dir,"scaler_X.pkl"))
numeric_cols = joblib.load(os.path.join(dir,"numeric_cols.pkl"))
binary_cols = joblib.load(os.path.join(dir,"binary_cols.pkl"))
scaler_y = joblib.load(os.path.join(dir,"scaler_y.pkl"))

# scale numeric, concatenate binary
X_num = scaler_X.transform(X_test_df[numeric_cols].values)
X_bin = X_test_df[binary_cols].astype(np.float32).values
X_all = np.hstack([X_num, X_bin]).astype(np.float32)

y_inv = lambda y: scaler_y.inverse_transform(y.reshape(-1,1)).ravel()
# load model
ckpt = None
with torch.serialization.safe_globals([StandardScaler]):
    ckpt = torch.load(os.path.join(dir,"model_final.pt"), map_location=DEVICE, weights_only=False) #
model = dnn_v1(num_numeric=len(numeric_cols), num_binary=len(binary_cols))
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()

# predict
with torch.no_grad():
    preds_s = model(torch.from_numpy(X_all).float().to(DEVICE))  # ensure float32
    preds_np = preds_s.cpu().numpy()  # convert tensor → numpy
    preds = y_inv(preds_np)

print("Predictions:", preds[:10])
print("Predictions shape:", preds.shape)
# save CSV
dftest = pd.read_excel(os.path.join("data/", "test-reindex-test-v2.1.xlsx"))
df_out = pd.DataFrame({
    "編號": dftest["編號"],
    "總價元": preds
})
os.makedirs("output", exist_ok=True)
timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
df_out.to_csv(f"output/pred_v5_nn_{timestamp}.csv", index=False)
print(f"Saved predictions to output/predictions_{timestamp}.csv")
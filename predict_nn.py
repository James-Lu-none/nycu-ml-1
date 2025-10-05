import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from preprocess import preprocess
from nn_models import *
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class predict:
    def __init__(self, model_dir=None, model_choice=None,version=None, reuse=False, use_cvs=False):
        self.version = version
        self.model_dir = model_dir
        self.model_choice = model_choice
        self.reuse = reuse
        self.use_cvs = use_cvs

        self.output_path = "output"
        self.data_path = "data"
        self.testdata_path = os.path.join(self.data_path, "test-reindex-test-v2.1.xlsx")

        self.preprocess = preprocess(test=True, nrows=None, reuse=self.reuse, version=self.version, keep_feature_names=True)
        
        os.makedirs(self.output_path, exist_ok=True)
    def get_model(self):
        match self.model_choice:
            case "dnn_v1":
                model = dnn_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "dnn_v1_ext":
                model = dnn_v1_ext(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "dnn_v1_ext_sched":
                model = dnn_v1_ext_sched(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "dnn_v2":
                model = dnn_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "rnn_v1":
                model = rnn_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "rnn_v2":
                model = rnn_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "lstm_v1":
                model = lstm_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
            case "lstm_v2":
                model = lstm_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols))
                return model
    def run(self):
        X_test_df, _ = self.preprocess.run()

        # load scalers & columns
        scaler_X = joblib.load(os.path.join(self.model_dir,"scaler_X.pkl"))
        self.numeric_cols = joblib.load(os.path.join(self.model_dir,"numeric_cols.pkl"))
        self.binary_cols = joblib.load(os.path.join(self.model_dir,"binary_cols.pkl"))
        scaler_y = joblib.load(os.path.join(self.model_dir,"scaler_y.pkl"))

        # scale numeric, concatenate binary
        X_num = scaler_X.transform(X_test_df[self.numeric_cols].values)
        X_bin = X_test_df[self.binary_cols].astype(np.float32).values
        X_all = np.hstack([X_num, X_bin]).astype(np.float32)

        y_inv = lambda y: scaler_y.inverse_transform(y.reshape(-1,1)).ravel()
        # load model
        ckpt = None
        model_files = []
        model_results = []
        if self.use_cvs:
            print("Using all cross validation models to predict and average the results.")
            model_files = [f for f in os.listdir(self.model_dir) if f.startswith("model_fold") and f.endswith(".pt")]
            print(f"Found {len(model_files)} cross-validation model files.")
        else:
            print("Using final model only.")
            model_files = ["model_final.pt"]
            
        for mf in model_files:
            print(f"Loading model from {mf}...")
            with torch.serialization.safe_globals([StandardScaler]):
                ckpt = torch.load(os.path.join(self.model_dir,"model_final.pt"), map_location=DEVICE, weights_only=False) #
            model = self.get_model()
            model.load_state_dict(ckpt["model_state"])
            model.to(DEVICE)
            model.eval()

            # predict
            with torch.no_grad():
                preds_s = model(torch.from_numpy(X_all).float().to(DEVICE))  # ensure float32
                preds_np = preds_s.cpu().numpy()  # convert tensor → numpy
                preds = y_inv(preds_np)
                model_results.append(preds)

        print(f"Averaging predictions across {len(model_results)} models...")
        preds = np.mean(model_results, axis=0)
            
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
        df_out.to_csv(f"output/pred_v5_{self.model_choice}_{timestamp}_usecvs-{use_cvs}.csv", index=False)
        print(f"Saved predictions to output/pred_v5_{self.model_choice}_{timestamp}_usecvs-{use_cvs}.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="model directory")
    parser.add_argument("--version", type=str, required=True, help="data version to use")
    parser.add_argument("--reuse", action="store_true", help="reuse previous preprocessed data")
    parser.add_argument("--model_choice", type=str, required=True, help="model choice: xgboost, randomforest, regression")
    parser.add_argument("--use_cvs", action="store_true", help="use cross validation models to predict and average the results")

    args = parser.parse_args()
    model_choice = args.model_choice
    model_dir = args.model_dir
    version = args.version
    reuse = args.reuse
    use_cvs = args.use_cvs

    predictor = predict(model_dir=model_dir, version=version, reuse=reuse, model_choice=model_choice, use_cvs=use_cvs)
    predictor.run()
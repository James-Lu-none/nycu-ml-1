import argparse
import re
from xgboost import XGBRegressor
import pandas as pd
import os
import numpy as np
from preprocess import preprocess

class predict:
    def __init__(self, model_choice=None, model=None, model_file=None, version=None):
        self.version = version
        self.model_choice = model_choice
        self.model = model
        self.model_file = model_file

        self.output_path = "output"
        self.data_path = "data"

        self.preprocess = preprocess(test=True, nrows=None, reuse=False, version=self.version, keep_feature_names=False)
        self.testdata_path = os.path.join(self.data_path, "test-reindex-test-v2.1.xlsx")
        
        os.makedirs(self.output_path, exist_ok=True)

        if self.model_file is not None:
            print("Overriding model by loading model from file:", self.model_file)
            self.load_model()
        elif self.model is None:
            raise ValueError("Either model_file or model must be provided.")

    def load_model(self):
        import joblib
        self.model = joblib.load(self.model_file)

    def run(self):
        X, _ = self.preprocess.run()
        print("X shape:", X.shape)
        
        if self.model_choice == "xgboost":
            import cupy
            X = cupy.array(X)

        Y = self.model.predict(X)
        print("Predicted Y shape:", Y.shape)
        Y = np.maximum(0, Y)

        dftest = pd.read_excel(self.testdata_path)
        Y = pd.DataFrame({
            "編號": dftest["編號"],
            "總價元": Y
        })
        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')

        print("Prediction done at: ", timestamp)
        print("Model type:", type(self.model))
        print("Model parameters:", self.model.get_params())
        Y.to_csv(os.path.join(self.output_path, f"pred_{self.version}_{self.model_choice}_{timestamp}.csv"), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_file", type=str, required=True, help="model file")
    args = parser.parse_args()

    model_file = args.model_file
    pattern = re.compile(r"\/([a-z])+$")
    # extract model choice
    model_choice = model_file.split('-')[0]
    model_choice = pattern.search(model_choice)
    if model_choice:
        model_choice = model_choice.group(1)
    else:
        raise ValueError("Cannot extract model choice from model file name.")
    version = model_file.split('-')[1]
    predictor = predict(model_choice=model_choice, model_file=model_file, version=version)
    predictor.run()
# train_torch_tabular.py
import os
import argparse
import joblib
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.utils import shuffle

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import amp
import shutil

from preprocess import preprocess
from predict_nn import predict
from nn_models import *

import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_path = "./model"
results_path = "./results"

os.makedirs(model_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = X.astype(np.float32)
        self.y = None if y is None else y.astype(np.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]

class train_nn:
    def __init__(self, model_choice=None, nrows=None, reuse=False, version=None, scale_y=False):
        self.model = None
        self.model_choice = model_choice
        self.param_dist = None
        self.nrows = nrows
        self.reuse = reuse
        self.scale_y = scale_y
        self.version = version
        self.scaler = None
        self.preprocess = preprocess(test=False, nrows=self.nrows, reuse=self.reuse, version=self.version, keep_feature_names=True)
        self.criterion = nn.MSELoss()
        self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
        self.scheduler = None
        self.optimizer = None

        self.batch_size=None
        self.grad_clip=None
        self.early_stop_patience=None
        self.n_epochs=None

    def train_one_epoch(self, loader):
        self.model.train()
        running_loss = 0.0
        n = 0
        for batch in loader:
            Xb, yb = batch
            Xb = Xb.to(DEVICE)
            yb = yb.to(DEVICE)
            self.optimizer.zero_grad()
            with amp.autocast("cuda"):
                preds = self.model(Xb)
                loss = self.criterion(preds, yb)
            self.scaler.scale(loss).backward()
            if self.grad_clip:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = Xb.size(0)
            running_loss += loss.item() * bs
            n += bs
        return running_loss / n

    @torch.no_grad()
    def validate(self, loader, y_transform_inv=None):
        self.model.eval()
        preds_list = []
        y_list = []
        for batch in loader:
            Xb, yb = batch
            Xb = Xb.to(DEVICE)
            out = self.model(Xb).cpu().numpy()
            preds_list.append(out)
            y_list.append(yb.numpy())
        preds = np.concatenate(preds_list)
        ys = np.concatenate(y_list)
        if y_transform_inv is not None:
            preds_orig = y_transform_inv(preds)
            ys_orig = y_transform_inv(ys)
        else:
            preds_orig = preds
            ys_orig = ys
        mae = mean_absolute_error(ys_orig, preds_orig)
        rmse = np.sqrt(((ys_orig - preds_orig) ** 2).mean())
        return {"mae": mae, "rmse": rmse, "preds": preds}

    def save_checkpoint(self, path, extras=None):
        ckpt = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict()
        }
        if self.scaler is not None:
            ckpt["grad_scaler"] = self.scaler.state_dict()
        if extras:
            ckpt.update(extras)
        torch.save(ckpt, path)

    def load_checkpoint(self, path):
        with torch.serialization.safe_globals([StandardScaler]):
            ckpt = torch.load(path, map_location=DEVICE,weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        if self.optimizer is not None and "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.scaler is not None and "grad_scaler" in ckpt:
            self.scaler.load_state_dict(ckpt["grad_scaler"])
        return ckpt

    def get_model(self):
        match self.model_choice:
            case "dnn_v1":
                print("Using model: dnn_v1")
                self.batch_size=2048
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = dnn_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
            case "dnn_v1_ext":
                print("Using model: dnn_v1_ext")
                self.batch_size=2048
                self.grad_clip=1.0
                self.early_stop_patience=30
                self.n_epochs=300
                self.model = dnn_v1_ext(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-2, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
                self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5, min_lr=5e-4)
            case "dnn_v1_ext_v2":
                print("Using model: dnn_v1_ext_v2")
                self.batch_size=2048
                self.grad_clip=1.0
                self.early_stop_patience=50
                self.n_epochs=500
                self.model = dnn_v1_ext_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                # self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=5e-5)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-2, weight_decay=5e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
                self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=10, min_lr=5e-4)
            case "dnn_v2":
                print("Using model: dnn_v2")
                self.batch_size=2048
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = dnn_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
            case "rnn_v1":
                print("Using model: rnn_v1")
                self.batch_size=1024
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = rnn_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
            case "rnn_v2":
                print("Using model: rnn_v2")
                self.batch_size=1024
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = rnn_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
            case "lstm_v1":
                print("Using model: lstm_v1")
                self.batch_size=1024
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = lstm_v1(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None
            case "lstm_v2":
                print("Using model: lstm_v2")
                self.batch_size=1024
                self.grad_clip=1.0
                self.early_stop_patience=5
                self.n_epochs=100
                self.model = lstm_v2(num_numeric=len(self.numeric_cols), num_binary=len(self.binary_cols)).to(DEVICE)
                self.optimizer = AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
                self.criterion = nn.MSELoss()
                self.scaler = amp.GradScaler("cuda") if torch.cuda.is_available() else None

    
    def run(self):        
        self.X_df, self.Y_df = self.preprocess.run()
        self.numeric_cols = [c for c in self.X_df.columns if self.X_df[c].nunique() > 2]
        self.binary_cols = [c for c in self.X_df.columns if set(self.X_df[c].unique()) <= {0, 1}]

        X_full = self.X_df.copy()
        y_full = self.Y_df.values.ravel()
        
        scaler_X_num = StandardScaler()
        X_num = scaler_X_num.fit_transform(X_full[self.numeric_cols].values)
        X_bin = X_full[self.binary_cols].astype(np.float32).values
        X_all = np.hstack([X_num, X_bin]).astype(np.float32)

        scaler_y = StandardScaler()
        y_scaled = scaler_y.fit_transform(y_full.reshape(-1,1)).ravel()
        y_inv = lambda y: scaler_y.inverse_transform(y.reshape(-1,1)).ravel()
        
        n_splits = 5
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold = 0
        fold_metrics = []

        best_fold_idx = -1
        best_fold_mae = 1e18

        timestamp = np.datetime64('now').astype('str').replace(':', '-').replace(' ', '_')
        out_dir = os.path.join(model_path, f"{self.model_choice}_{self.version}_{timestamp}")
        os.makedirs(out_dir, exist_ok=True)

        all_fold_train_losses = []
        all_fold_val_maes = []

        for train_idx, val_idx in kf.split(X_all):
            fold += 1
            print(f"Training on fold {fold}/{n_splits}")
            X_train, X_val = X_all[train_idx], X_all[val_idx]
            y_train, y_val = y_scaled[train_idx], y_scaled[val_idx]

            train_ds = TabularDataset(X_train, y_train)
            val_ds = TabularDataset(X_val, y_val)
            
            self.get_model()
            train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=4, pin_memory=True)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size*2, shuffle=False, num_workers=4, pin_memory=True)

            
            
            best_val_mae = 1e18
            epochs_no_improve = 0
            best_ckpt_path = os.path.join(out_dir, f"model_fold{fold}.pt")

            train_losses = []
            val_maes = []

            for epoch in range(1, self.n_epochs+1):
                train_loss = self.train_one_epoch(train_loader)
                val_res = self.validate(val_loader, y_transform_inv=y_inv)
                val_mae = val_res["mae"]
                if self.scheduler is not None:
                    self.scheduler.step(val_mae)
                current_lr = self.optimizer.param_groups[0]['lr']

                print(f"Epoch {epoch}: train_loss={train_loss:.6f} | val_mae={val_mae:.2f} | val_rmse={val_res['rmse']:.2f} | lr={current_lr:.6f}")
                
                train_losses.append(train_loss)
                val_maes.append(val_mae)

                if val_mae < best_val_mae - 1e-6:
                    best_val_mae = val_mae
                    epochs_no_improve = 0
                    self.save_checkpoint(best_ckpt_path, extras={"scaler_X_num": scaler_X_num, "numeric_cols": self.numeric_cols, "binary_cols": self.binary_cols, "scaler_y": scaler_y})
                    print(f"  Saved best model to {best_ckpt_path}")
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.early_stop_patience:
                        print(f"Early stopping after {epoch} epochs.")
                        break

            all_fold_train_losses.append(train_losses)
            all_fold_val_maes.append(val_maes)

            # Load best model for fold evaluation
            self.load_checkpoint(best_ckpt_path)
            val_out = self.validate(val_loader, y_transform_inv=y_inv)
            print(f"Fold {fold} best val MAE (orig scale) = {val_out['mae']:.2f}")
            fold_metrics.append(val_out['mae'])

            # track best fold
            if val_out['mae'] < best_fold_mae:
                best_fold_mae = val_out['mae']
                best_fold_idx = fold
                best_fold_ckpt = best_ckpt_path

        plt.figure(figsize=(12, 5))
        for i, train_losses in enumerate(all_fold_train_losses, 1):
            plt.plot(train_losses, label=f"Fold {i} Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss per Fold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "cv_train_loss_curves.png"))
        plt.close()

        plt.figure(figsize=(12, 5))
        for i, val_maes in enumerate(all_fold_val_maes, 1):
            plt.plot(val_maes, label=f"Fold {i} Val MAE")
        plt.xlabel("Epoch")
        plt.ylabel("MAE")
        plt.title("Validation MAE per Fold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "cv_val_mae_curves.png"))
        plt.close()

        print("=========================================")
        print("Fold MAEs:", fold_metrics)
        print("Mean MAE:", np.mean(fold_metrics))

        # Save final model from best fold
        final_model_path = os.path.join(out_dir, "model_final.pt")
        shutil.copyfile(best_fold_ckpt, final_model_path)
        print(f"Saved final model from fold {best_fold_idx} to {final_model_path}")

        # Save scalers & column lists separately for prediction
        joblib.dump(scaler_X_num, os.path.join(out_dir, "scaler_X.pkl"))
        joblib.dump(self.numeric_cols, os.path.join(out_dir, "numeric_cols.pkl"))
        joblib.dump(self.binary_cols, os.path.join(out_dir, "binary_cols.pkl"))
        joblib.dump(scaler_y, os.path.join(out_dir, "scaler_y.pkl"))

        print("Saved scalers and column info for inference.")
        
        predictor = predict(model_dir=out_dir, version=self.version, reuse=self.reuse, model_choice=self.model_choice, use_cvs=False)
        predictor.run()
        predictor_use_all_cvs = predict(model_dir=out_dir, version=self.version, reuse=self.reuse, model_choice=self.model_choice, use_cvs=True)
        predictor_use_all_cvs.run()
        return fold_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", action="store_true", help="reuse previous preprocessed data")
    parser.add_argument("--model_choice", type=str, required=True, help="model choice: dnn_v1")
    parser.add_argument("--version", type=str, required=True, help="data version to use")
    parser.add_argument("--scale_y", action="store_true", help="scale y variable")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    model_choice = args.model_choice
    version = args.version
    scale_y = args.scale_y
    if nrows == -1:
        nrows = None

    trainer = train_nn(model_choice=model_choice, nrows=nrows, reuse=reuse, version=version, scale_y=scale_y)
    trainer.run()
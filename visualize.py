import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.font_manager as fm
from matplotlib import rcParams
from preprocess import preprocess
import argparse

font_path = None
for font in fm.findSystemFonts():
    if 'NotoSansCJK' in font or 'Noto Sans CJK' in font:
        font_path = font
        break
font_prop = fm.FontProperties(fname=font_path)
rcParams['font.family'] = font_prop.get_name()

class visualization:
    def __init__(self, nrows=None, reuse=False, version=None):
        self.best_output_path = 'history/best.csv'
        self.pred_output_path = 'output/'
        self.images_path = 'image/'
        self.data_path = 'data/'
        self.version = version
        self.nrows = nrows
        self.reuse = reuse
        self.best_output_pd = pd.read_csv(self.best_output_path)
        self.preprocessor = preprocess(test=False, nrows=self.nrows, reuse=self.reuse, version=self.version, keep_feature_names=True)
        os.makedirs(self.images_path, exist_ok=True)
        self.X = None
        self.Y = None

    def plot_best_output(self):
        plt.figure(figsize=(12, 6))
        plt.plot(self.best_output_pd['編號'], self.best_output_pd['總價元'], label='Best Output', color='black')
        plt.title('最佳房價預測')
        plt.xlabel('編號')
        plt.ylabel('總價元')
        plt.legend()
        plt.savefig(os.path.join(self.images_path, 'best_output.png'))
        plt.show()

    def plot_output(self):
        # X: df[編號], Y: df[總價元]
        # self.pred_output_path
        files = [
            os.path.join(self.pred_output_path, f)
            for f in os.listdir(self.pred_output_path)
            if f.endswith(".csv") and f.startswith(f"pred_{self.version}")
        ]
        # sort files by name
        files = sorted(files)
        n_files = len(files)
        if n_files == 0:
            print(f"No prediction files found for version {self.version}")
            return

        fig, axes = plt.subplots(n_files, 1, figsize=(12, 6 * n_files), sharex=True)
        if n_files == 1:
            axes = [axes]

        for ax, file in zip(axes, files):
            df = pd.read_csv(file)
            # df = df[df['總價元'].abs() < 100000000]
            ax.set_yscale('log')
            ax.plot(df['編號'], df['總價元'], alpha=0.5, label=os.path.basename(file))
            ax.set_title(f'房價預測 - {os.path.basename(file)}')
            ax.set_xlabel('編號')
            ax.set_ylabel('總價元')
            ax.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.images_path, f'output_{self.version}.png'))
        plt.show()
    
    def plot_correlation(self, features=None, feature_type=''):
        if self.X is None or self.Y is None:
            self.X, self.Y = self.preprocessor.run()
            print("X shape:", self.X.shape)
            print("Y shape:", self.Y.shape)

        X, Y = self.X.copy(), self.Y.copy()
        df = pd.concat([X, Y], axis=1)
        # only take n rows
        # df = df.sample(n=min(50000, len(df)), random_state=42)
        print(f"Data shape for correlation: {df.shape}")

        target_features = None
        if features is not None:
            target_features = features
        else:
            target_features = X.columns.tolist()

            # remove constant columns
            target_features = [
                col for col in target_features
                if df[col].std() > 0 and not pd.isna(df[col].std())
            ]

            target_features = [
                col for col in target_features
                if col.startswith(feature_type)
            ]

        # drop df columns not in target_features
        df = df[target_features + ['總價元']]

        correlation_with_y = df[target_features].corrwith(df['總價元']).sort_values(ascending=False)
        # print(f"correlation_with_y:\n{correlation_with_y}")
        top_features = correlation_with_y.head(36).index.tolist()
        corr_matrix = df[top_features + ['總價元']].corr()
        
        plt.figure(figsize=(20, 16))
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Correlation Heatmap")
        plt.savefig(os.path.join(self.images_path, f'{feature_type}_correlation_heatmap_{self.version}.png'))
        plt.show()
        plt.clf()
        
        n_features = len(top_features)
        n_cols = int(np.ceil(np.sqrt(n_features)))
        n_rows = (n_features + n_cols - 1) // n_cols  # compute required rows
        plt.figure(figsize=(5 * n_cols, 4 * n_rows))
        for i, col in enumerate(top_features, 1):
            plt.subplot(n_rows, n_cols, i)
            hb = plt.hexbin(df[col], df['總價元'], 
                   gridsize=50, 
                   cmap='viridis', 
                   mincnt=1,  # show even single points
                   alpha=0.8)
            plt.colorbar(hb, label='Point Density')
            plt.title(f"{col} vs 總價元")
            plt.xlabel(col)
            plt.ylabel("總價元")

        plt.tight_layout()
        plt.savefig(os.path.join(self.images_path, f'{feature_type}_correlation_scatter_{self.version}.png'))
        plt.show()
        plt.clf()
                

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=-1, help="number of rows to read from training data")
    parser.add_argument("--reuse", action="store_true", help="reuse previous preprocessed data")
    args = parser.parse_args()

    nrows = args.nrows
    reuse = args.reuse
    if nrows == -1:
        nrows = None
    
    target_features = None
    # target_features = ["num__建物現況格局-房", "num__建物現況格局-衛", "num__建物現況格局-廳"]
    
    visualizer = visualization(nrows=nrows, reuse=reuse, version="")
    visualizer.plot_output()
    visualizer.plot_best_output()

    versions = ["v2", "v3", "v4", "v5", "v6"]
    for ver in versions:
        visualizer_ver = visualization(nrows=nrows, reuse=reuse, version=ver)
        visualizer_ver.plot_output()
        visualizer_ver.plot_correlation(target_features, feature_type='cat')
        visualizer_ver.plot_correlation(target_features, feature_type='num')
        visualizer_ver.plot_best_output()
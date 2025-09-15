import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np

class visualization:
    def __init__(self):
        self.best_output_path = 'history/best.csv'
        self.pred_output_path = 'output/'
        self.images_path = 'image/'

        self.best_output_pd = pd.read_csv(self.best_output_path)
        os.makedirs(self.images_path, exist_ok=True)

    def plot_best_output(self):
        plt.figure(figsize=(12, 6))
        plt.plot(self.best_output_pd['編號'], self.best_output_pd['總價元'], label='Best Output', color='black')
        plt.title('最佳房價預測')
        plt.xlabel('編號')
        plt.ylabel('總價元')
        plt.legend()
        plt.savefig(os.path.join(self.images_path, 'best_output.png'))
        plt.show()

    def plot_output(self,version=None):
        # X: df[編號], Y: df[總價元]
        # self.pred_output_path
        files = [
            os.path.join(self.pred_output_path, f)
            for f in os.listdir(self.pred_output_path)
            if f.endswith(".csv") and f.startswith(f"pred_{version}")
        ]
        n_files = len(files)
        if n_files == 0:
            print(f"No prediction files found for version {version}")
            return

        fig, axes = plt.subplots(n_files, 1, figsize=(12, 6 * n_files), sharex=True)
        if n_files == 1:
            axes = [axes]

        for ax, file in zip(axes, files):
            df = pd.read_csv(file)
            df['總價元'] = df['總價元'].replace(0, np.nan).fillna(method='ffill').fillna(method='bfill')
            df['總價元'] = df['總價元'] - self.best_output_pd['總價元']
            df = df[df['總價元'].abs() < 100000000]
            ax.plot(df['編號'], df['總價元'], alpha=0.5, label=os.path.basename(file))
            ax.set_title(f'房價預測 - {os.path.basename(file)}')
            ax.set_xlabel('編號')
            ax.set_ylabel('總價元')
            ax.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.images_path, f'output_{version}.png'))
        plt.show()

if __name__ == "__main__":
    visualizer = visualization()
    visualizer.plot_output(version="v4")
    visualizer.plot_output(version="v3")
    visualizer.plot_output(version="")
    visualizer.plot_best_output()
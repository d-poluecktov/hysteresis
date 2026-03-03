import os
import numpy as np
import pandas as pd

np.random.seed(42)

def read_signals(signals_dir):
    files = [f for f in os.listdir(signals_dir) if os.path.isfile(os.path.join(signals_dir, f))]

    df_list = []
    for file in files:
        file_path = os.path.join(signals_dir, file)
        df = pd.read_csv(file_path)
        df_list.append(df)

    df = pd.concat(df_list, axis=1)
    return df


for beta in ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.15", "0.25", "0.35", "0.45", "0.55", "0.65", "0.75", "0.85", "0.95", "1.0"]:
    df = pd.read_csv(f"/home/danila/python_projects/DataGen/bw_signal_beta/src/vdp_signal_disser_beta_{beta}.csv")

    noise_amplitude = np.max(np.abs(df))
    noise = noise_amplitude * np.random.normal(size=df.shape)
    df = df + noise

    df.to_csv(f"/home/danila/python_projects/DataGen/bw_signal_beta/noise/vdp_signal_disser_bw_with_noize_beta_{str(beta)}.csv", index=False)
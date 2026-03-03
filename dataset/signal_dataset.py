import os

import pandas as pd

import torch
from torch.utils.data import Dataset


class SignalDataset(Dataset):

    def __init__(self, signals_dir: str, transform=None):
        self._signals_dir = signals_dir
        self._transform = transform

        self._df = self._read_signals()

    def _read_signals(self):
        files = [f for f in os.listdir(self._signals_dir) if os.path.isfile(os.path.join(self._signals_dir, f))]

        df_list = []
        for file in files:
            file_path = os.path.join(self._signals_dir, file)
            df = pd.read_csv(file_path)
            df_list.append(df)

        df = pd.concat(df_list, axis=1)
        return df

    def __len__(self):
        return self._df.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        signal_segment = self._df.iloc[idx, :]

        if self._transform:
            signal_segment = self._transform(signal_segment)


        return signal_segment

class TestDataset(Dataset):

    def __init__(self, path_to_file: str, transform=None):
        self._transform = transform

        self._df = pd.read_csv(path_to_file)

    def __len__(self):
        return self._df.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        signal_segment = self._df.iloc[idx, :]

        if self._transform:
            signal_segment = self._transform(signal_segment)


        return signal_segment


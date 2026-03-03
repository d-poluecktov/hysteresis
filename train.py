import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

from dataset.signal_dataset import SignalDataset, TestDataset
from autoencoder import ConvAutoencoder


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = SignalDataset(signals_dir='/home/danila/python_projects/DataGen/bw_signal_beta/train', transform=None)

data_min = dataset._df.min().min()
data_max = dataset._df.max().max()



class ScaleToZeroOne:
    def __init__(self, data_min, data_max):
        self.data_min = data_min
        self.data_max = data_max

    def __call__(self, sample):

        signal = sample.values.astype(np.float32)

        if self.data_max - self.data_min == 0:
            signal = signal - self.data_min
        else:
            signal = (signal - self.data_min) / (self.data_max - self.data_min)

        signal = torch.from_numpy(signal).unsqueeze(0).type(torch.float32)
        return signal


transform = ScaleToZeroOne(data_min, data_max)
dataset = SignalDataset(signals_dir='signal_data', transform=transform)

dataset_size = len(dataset)
train_size = int(0.5 * dataset_size)
val_size = int(0.25 * dataset_size)
test_size = dataset_size - train_size - val_size

train_indices = list(range(0, train_size))
val_indices = list(range(train_size, train_size + val_size))
test_indices = list(range(train_size + val_size, dataset_size))

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)
test_dataset = Subset(dataset, test_indices)


batch_size = 128

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

for data in train_loader:
    plt.figure(figsize=(15, 5))
    plt.plot(data[0, 0], label='Normalized Input Signal', alpha=0.8)
    plt.xlabel('Sample')
    plt.ylabel('Normalized Amplitude')
    plt.show()


model = ConvAutoencoder().to(device)


criterion = nn.L1Loss()
#criterion = nn.BCELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.001)

num_epochs = 89

from prettytable import PrettyTable


def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params




count_parameters(model)



for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for data in train_loader:
        plt.figure(figsize=(15, 5))
        plt.plot(data[0], label='Normalized Input Signal', alpha=0.8)
        plt.xlabel('Sample')
        plt.ylabel('Normalized Amplitude')
        inputs = data.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, inputs)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)

    train_loss = train_loss / len(train_loader.dataset)


    model.eval()
    val_loss = 0
    with torch.no_grad():
        for data in val_loader:
            inputs = data.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            val_loss += loss.item() * inputs.size(0)

    val_loss = val_loss / len(val_loader.dataset)


    print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Validation Loss: {val_loss:.6f}')


model_save_path = 'conv_autoencoder.pth'
torch.save(model.state_dict(), model_save_path)



model.eval()
test_loss = 0
with torch.no_grad():
    for data in test_loader:
        inputs = data.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, inputs)
        test_loss += loss.item() * inputs.size(0)

test_loss = test_loss / len(test_loader.dataset)
print(f'Test Loss: {test_loss:.6f}')


sample_idx = 0

sample_input = test_dataset[sample_idx]
sample_input = sample_input.unsqueeze(0).to(device)


with torch.no_grad():
    reconstructed_output = model(sample_input)


original_signal = sample_input.squeeze().cpu().numpy()
reconstructed_signal = reconstructed_output.squeeze().cpu().numpy()


plt.figure(figsize=(15, 5))
plt.plot(original_signal, label='Normalized Input Signal', alpha=0.8)
plt.plot(reconstructed_signal, label='Reconstructed Signal', alpha=0.8)
plt.title('Comparison of Normalized Input Signal and Reconstructed Signal')
plt.xlabel('Sample Index')
plt.ylabel('Normalized Amplitude')
plt.legend()
plt.grid(True)
plt.show()



test_files_dir = '/home/danila/python_projects/DataGen/vdp_signal/test'


noise_files = [f"vdp_signal_disser_with_noize_omega_{i}.csv" for i in [ "0.4", "0.45", "0.5", "0.55", "0.6", "0.65", "0.75"]]
noise_levels = ["0.4", "0.45", "0.5",  "0.55", "0.6", "0.65", "0.7", "0.75"]  # Уровни шума в процентах


reconstruction_errors = []

for noise_file in noise_files:

    test_dataset = TestDataset(path_to_file=os.path.join(test_files_dir, noise_file), transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    print("*")

    sample_idx = 0

    sample_input = test_dataset[sample_idx]
    sample_input = sample_input.unsqueeze(0).to(device)

    with torch.no_grad():
        reconstructed_output = model(sample_input)

    original_signal = sample_input.squeeze().cpu().numpy()
    reconstructed_signal = reconstructed_output.squeeze().cpu().numpy()

    plt.figure(figsize=(15, 5))
    plt.plot(original_signal, label='Normalized Input Signal', alpha=0.8)
    #plt.plot(reconstructed_signal, label='Reconstructed Signal', alpha=0.8)
    #plt.title('Comparison of Normalized Input Signal and Reconstructed Signal')
    plt.xlabel('Sample')
    plt.ylabel('Normalized Amplitude')
    plt.legend()
    plt.grid(True)
    plt.show()


    model.eval()
    noise_reconstruction_error = []
    with torch.no_grad():
        for data in test_loader:
            inputs = data.to(device)
            outputs = model(inputs)

            loss = criterion(outputs, inputs)
            noise_reconstruction_error.append(loss.item())


    reconstruction_errors.append(noise_reconstruction_error)


plt.figure(figsize=(10, 6))

#colors = ['blue',  'red', 'lightblue',  'orange', 'purple', 'green', 'blue', 'orange', 'red', 'green']*5 + ["blue"]
#colors = ["blue"] * 51


# for i, (level, errors) in enumerate(zip(noise_levels, reconstruction_errors)):
#     plt.scatter(
#         np.full_like(errors, level),
#         errors,
#         label=f'{level}%', color=colors[i], alpha=0.7, s=10
#     )


avg_errors = [np.mean(errors) for errors in reconstruction_errors]
plt.plot(noise_levels, avg_errors, color='red', linewidth=2, marker='o')


plt.title("Autoencoder")
plt.xlabel("Omega level")
plt.ylabel("Reconstruction Error")
plt.ylim(0, max(max(reconstruction_errors)) * 1.1)  # Диапазон оси Y
plt.grid(alpha=0.3)
plt.show()


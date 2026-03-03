# import torch
# import torch.nn as nn
#
# class ConvAutoencoder(nn.Module):
#     def __init__(self):
#         super(ConvAutoencoder, self).__init__()
#
#         self.encoder = nn.Sequential(
#             nn.Conv1d(in_channels=1, out_channels=10, kernel_size=100, stride=1),
#             #nn.LayerNorm([10, 401]),
#             nn.LeakyReLU(negative_slope=0.01),
#
#             nn.Conv1d(in_channels=10, out_channels=5, kernel_size=50, stride=1, padding=0),
#             #nn.LayerNorm([5, 352]),
#             nn.LeakyReLU(negative_slope=0.01),
#
#             nn.Conv1d(in_channels=5, out_channels=2, kernel_size=25, stride=1, padding=0),
#             #nn.LayerNorm([2, 328]),
#             nn.Sigmoid()
#         )
#
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose1d(in_channels=2, out_channels=5, kernel_size=25, stride=1, padding=0),
#             nn.LeakyReLU(negative_slope=0.01),
#
#             nn.ConvTranspose1d(in_channels=5, out_channels=10, kernel_size=50, stride=1, padding=0),
#             nn.LeakyReLU(negative_slope=0.01),
#
#             nn.ConvTranspose1d(in_channels=10, out_channels=1, kernel_size=100, stride=1, padding=0),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         x = self.encoder(x)
#         x = self.decoder(x)
#         return x

#     #0.021495


import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL.ImagePalette import negative


# class ConvAutoencoder(nn.Module):
#     def __init__(self):
#         super(ConvAutoencoder, self).__init__()
#
#
#         self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
#         self.ln1 = nn.LayerNorm([16, 500])
#
#
#         self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
#
#         self.ln2 = nn.LayerNorm([32, 500])
#
#
#         self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
#
#         self.ln3 = nn.LayerNorm([64, 500])
#
#
#
#
#         self.deconv1 = nn.ConvTranspose1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
#
#         self.ln4 = nn.LayerNorm([64, 500])
#
#
#         self.deconv2 = nn.ConvTranspose1d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1)
#         self.ln5 = nn.LayerNorm([32, 500])
#
#
#         self.deconv3 = nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1)
#         self.ln6 = nn.LayerNorm([16, 500])
#
#         self.output_layer = nn.Conv1d(in_channels=16, out_channels=1, kernel_size=1)
#
#     def forward(self, x):
#
#         x1 = F.leaky_relu(self.ln1(self.conv1(x)), negative_slope=0.01)
#         x2 = F.leaky_relu(self.ln2(self.conv2(x1)), negative_slope=0.01)
#         x3 = F.leaky_relu(self.ln3(self.conv3(x2)), negative_slope=0.01)
#         x4 = F.leaky_relu(self.ln4(self.deconv1(x3)), negative_slope=0.01)
#         x5 = F.leaky_relu(self.ln5(self.deconv2(x4)), negative_slope=0.01)
#         x6 = F.leaky_relu(self.ln6(self.deconv3(x5)), negative_slope=0.01)
#         x7 = self.output_layer(x6)
#         return x7


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # Encoder layers
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.ln1 = nn.LayerNorm([16, 500])

        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.ln2 = nn.LayerNorm([32, 500])

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.ln3 = nn.LayerNorm([64, 500])

        # Attention layer
        self.attn = nn.Linear(64, 1)

        # Decoder layers
        self.deconv1 = nn.ConvTranspose1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.ln4 = nn.LayerNorm([64, 500])

        self.deconv2 = nn.ConvTranspose1d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.ln5 = nn.LayerNorm([32, 500])

        self.deconv3 = nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.ln6 = nn.LayerNorm([16, 500])

        self.output_layer = nn.Conv1d(in_channels=16, out_channels=1, kernel_size=1)

    def forward(self, x):

        x1 = F.leaky_relu(self.ln1(self.conv1(x)), negative_slope=0.01)
        x2 = F.leaky_relu(self.ln2(self.conv2(x1)), negative_slope=0.01)
        x3 = F.leaky_relu(self.ln3(self.conv3(x2)), negative_slope=0.01) #(batch_size, channels, batch_size) (batch_size, 64, 500)

        x3_permuted = x3.permute(0, 2, 1)  #(batch_size, seq_len, channels) (batch_size, 500, 64)
        scores = self.attn(x3_permuted)     #(batch_size, seq_len, 1) (batch_size, 500, 1)
        attention_weights = F.softmax(scores, dim=1)  #(batch_size, seq_len, 1) (batch_size, 500, 1)
        context_vector = (attention_weights * x3_permuted).sum(dim=1)  #(batch_size, channels)
        context_vector_expanded = context_vector.unsqueeze(2).repeat(1, 1, x3.size(2))  #(batch_size, channels, seq_len)
        x3_attn = x3 + context_vector_expanded


        x4 = F.leaky_relu(self.ln4(self.deconv1(x3_attn)), negative_slope=0.01)
        x5 = F.leaky_relu(self.ln5(self.deconv2(x4)), negative_slope=0.01)
        x6 = F.leaky_relu(self.ln6(self.deconv3(x5)), negative_slope=0.01)
        x7 = self.output_layer(x6)
        return x7

    #Без всего - 0.020761
    #Layer Norm - 0.012279
    #Pool - 0.027178
    #LN + Attention - 0.003918



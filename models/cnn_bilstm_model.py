
import torch
import torch.nn as nn


class CNNBiLSTMForecaster(nn.Module):
    def __init__(
        self,
        n_features=14,
        cnn_channels=32,
        hidden_size=64,
        kernel_size=3,
        num_layers=1,
        dropout=0.2
    ):
        super().__init__()

        padding = kernel_size // 2

        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=n_features,
                out_channels=cnn_channels,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.bilstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        # x: [batch, geçmiş saat, bölge, özellik]
        batch_size, time_steps, n_zones, n_features = x.shape

        # Bölge dizilerini CNN'e ver
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size * n_zones, n_features, time_steps)

        # CNN çıktısını BiLSTM'nin beklediği sıraya çevir
        x = self.cnn(x).transpose(1, 2)

        _, (hidden, _) = self.bilstm(x)

        # İleri ve geri LSTM son durumlarını birleştir
        representation = torch.cat([hidden[-2], hidden[-1]], dim=1)
        prediction = self.output_layer(self.dropout(representation))

        return prediction.reshape(batch_size, n_zones)

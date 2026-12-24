
import torch
import torch.nn as nn


class CNNForecaster(nn.Module):
    def __init__(
        self,
        n_features=14,
        hidden_channels=32,
        kernel_size=3,
        dropout=0.2
    ):
        super().__init__()

        padding = kernel_size // 2

        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=n_features,
                out_channels=hidden_channels,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(
                in_channels=hidden_channels,
                out_channels=hidden_channels * 2,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.output_layer = nn.Linear(hidden_channels * 2, 1)

    def forward(self, x):
        # x: [batch, geçmiş saat, bölge, özellik]
        batch_size, time_steps, n_zones, n_features = x.shape

        # Her bölgenin zaman dizisini CNN'e ayrı örnek olarak verir
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size * n_zones, n_features, time_steps)

        x = self.cnn(x).squeeze(-1)
        x = self.output_layer(x)

        # Çıktı: her örnekte 275 bölge için bir sonraki saat tahmini
        return x.reshape(batch_size, n_zones)

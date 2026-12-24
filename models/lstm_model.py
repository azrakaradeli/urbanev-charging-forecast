
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        n_features=14,
        hidden_size=64,
        num_layers=1,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: [batch, geçmiş saat, bölge, özellik]
        batch_size, time_steps, n_zones, n_features = x.shape

        # Her bölgenin zaman dizisini LSTM'e ayrı örnek olarak verir
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size * n_zones, time_steps, n_features)

        sequence_output, _ = self.lstm(x)
        last_hour_output = sequence_output[:, -1, :]

        prediction = self.output_layer(
            self.dropout(last_hour_output)
        )

        # Çıktı: her örnekte 275 bölge için bir sonraki saat tahmini
        return prediction.reshape(batch_size, n_zones)

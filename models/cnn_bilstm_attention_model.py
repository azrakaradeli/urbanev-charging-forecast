
import torch
import torch.nn as nn


class CNNBiLSTMAttentionForecaster(nn.Module):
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

        # Her geçmiş saat için öğrenilebilir attention puanı
        self.attention_score = nn.Linear(hidden_size * 2, 1)

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_size * 2, 1)

    def forward(self, x, return_attention=False):
        # x: [batch, geçmiş saat, bölge, özellik]
        batch_size, time_steps, n_zones, n_features = x.shape

        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size * n_zones, n_features, time_steps)

        # CNN yerel zaman örüntülerini çıkarır
        x = self.cnn(x).transpose(1, 2)

        # BiLSTM geçmiş saatlerin sırasını işler
        sequence_output, _ = self.bilstm(x)

        # Attention saat ağırlıklarını hesaplar
        scores = self.attention_score(sequence_output).squeeze(-1)
        weights = torch.softmax(scores, dim=1)

        # Ağırlıklı zaman özeti
        context = torch.sum(
            sequence_output * weights.unsqueeze(-1),
            dim=1
        )

        prediction = self.output_layer(self.dropout(context))
        prediction = prediction.reshape(batch_size, n_zones)

        if return_attention:
            weights = weights.reshape(batch_size, n_zones, time_steps)
            return prediction, weights

        return prediction

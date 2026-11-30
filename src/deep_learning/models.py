"""Neural network architectures for fixed-length ECG beats."""

import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(values) + self.skip(values))


class ResidualCNN1D(nn.Module):
    """Compact residual network that learns local ECG morphology."""

    def __init__(self, num_classes: int = 5, base_channels: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        if base_channels < 1 or not 0 <= dropout < 1:
            raise ValueError("CNN channels must be positive and dropout must be in [0, 1).")
        self.features = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            ResidualBlock1D(base_channels, base_channels),
            ResidualBlock1D(base_channels, base_channels * 2, stride=2),
            ResidualBlock1D(base_channels * 2, base_channels * 4, stride=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(base_channels * 4, num_classes))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(values))


class ECGTransformer(nn.Module):
    """Small encoder Transformer over overlapping learned waveform patches."""

    def __init__(
        self, num_classes: int = 5, d_model: int = 64, max_tokens: int = 96, patch_stride: int = 2,
        num_layers: int = 2, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model < 4 or d_model % 4 or num_layers < 1 or not 0 <= dropout < 1:
            raise ValueError(
                "Transformer width must be a positive multiple of four. "
                "Layer count must be positive, and dropout must be in [0, 1)."
            )
        self.stem = nn.Conv1d(1, d_model, kernel_size=7, stride=patch_stride, padding=3)
        self.position = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        nn.init.normal_(self.position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Keep dropout in the residual and feed-forward paths and allow fused attention.
        encoder_layer.self_attn.dropout = 0.0
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_model, num_classes))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(values).transpose(1, 2)
        if tokens.shape[1] > self.position.shape[1]:
            raise ValueError("Input waveform is longer than the configured positional embedding.")
        tokens = self.encoder(tokens + self.position[:, : tokens.shape[1]])
        pooled = self.norm(tokens).mean(dim=1)
        return self.classifier(pooled)


MODEL_FACTORIES = {
    "residual_cnn_1d": ResidualCNN1D,
    "ecg_transformer": ECGTransformer,
}

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class MaskedBCEWithLogitsLoss(nn.Module):
    def forward(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        masked = loss * mask
        denominator = mask.sum().clamp_min(1.0)
        return masked.sum() / denominator


class TabularMLP(nn.Module):
    def __init__(self, in_features: int, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        last = in_features
        for width in hidden:
            layers.extend(
                [
                    nn.Linear(last, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            last = width
        self.net = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_features = last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.proj = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride)
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        x = F.gelu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        return F.gelu(x + residual)


class ECGResNetEncoder(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(64, 64, stride=1, dropout=dropout),
            ResidualBlock1D(64, 128, stride=2, dropout=dropout),
            ResidualBlock1D(128, 128, stride=1, dropout=dropout),
            ResidualBlock1D(128, 256, stride=2, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.out_features = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


class NumericFeatureTokenizer(nn.Module):
    """Tokenize scalar tabular features with a learnable feature-specific affine map."""

    def __init__(self, n_features: int, token_dim: int, dropout: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, token_dim))
        self.bias = nn.Parameter(torch.zeros(n_features, token_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return self.dropout(torch.cat([cls, tokens], dim=1))


class TabularTransformerEncoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        token_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ):
        super().__init__()
        if token_dim % heads != 0:
            raise ValueError("model.token_dim must be divisible by model.attention_heads.")
        self.tokenizer = NumericFeatureTokenizer(n_features, token_dim, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(token_dim)
        self.out_features = token_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        encoded = self.encoder(tokens)
        return self.norm(encoded[:, 0])


class ECGPatchTransformerEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        token_dim: int,
        depth: int,
        heads: int,
        dropout: float,
        signal_length: int,
        patch_size: int,
        patch_stride: int,
    ):
        super().__init__()
        if token_dim % heads != 0:
            raise ValueError("model.token_dim must be divisible by model.attention_heads.")
        self.patch_embed = nn.Conv1d(
            in_channels,
            token_dim,
            kernel_size=patch_size,
            stride=patch_stride,
            padding=patch_size // 2,
        )
        max_patches = signal_length // max(patch_stride, 1) + 4
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_patches + 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(token_dim)
        self.out_features = token_dim
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        pos = self.pos_embedding
        if pos.shape[1] != tokens.shape[1]:
            pos = F.interpolate(
                pos.transpose(1, 2),
                size=tokens.shape[1],
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        encoded = self.encoder(tokens + pos[:, : tokens.shape[1]])
        return self.norm(encoded[:, 0])


class ModalityAttentionFusion(nn.Module):
    def __init__(self, token_dim: int, heads: int, dropout: float):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )

    def forward(self, modality_tokens: list[torch.Tensor]) -> torch.Tensor:
        tokens = torch.stack(modality_tokens, dim=1)
        query = self.query.expand(tokens.shape[0], -1, -1)
        attended, _ = self.attention(query, tokens, tokens, need_weights=False)
        fused = self.norm(attended.squeeze(1))
        return self.norm(fused + self.ffn(fused))


class GatedMultimodalNet(nn.Module):
    def __init__(
        self,
        tabular_features: int,
        targets: int,
        signal_channels: int,
        model_type: str = "multimodal",
        tabular_hidden: list[int] | None = None,
        ecg_embedding_dim: int = 128,
        fusion_dim: int = 128,
        dropout: float = 0.2,
        use_ecg: bool = True,
    ):
        super().__init__()
        self.model_type = model_type
        self.use_ecg = use_ecg and model_type == "multimodal"
        tabular_hidden = tabular_hidden or [128, 64]

        self.tabular = TabularMLP(tabular_features, tabular_hidden, dropout)
        self.ecg = (
            ECGResNetEncoder(signal_channels, ecg_embedding_dim, dropout)
            if self.use_ecg
            else None
        )

        input_dim = self.tabular.out_features + (ecg_embedding_dim if self.ecg is not None else 0)
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(nn.Linear(input_dim, fusion_dim), nn.Sigmoid())
        self.output = nn.Linear(fusion_dim, targets)

    def forward(self, tabular: torch.Tensor, ecg: torch.Tensor | None = None) -> torch.Tensor:
        pieces = [self.tabular(tabular)]
        if self.ecg is not None:
            if ecg is None:
                raise ValueError("ECG tensor is required for multimodal model.")
            pieces.append(self.ecg(ecg))
        joined = torch.cat(pieces, dim=1)
        fused = self.fusion(joined) * self.gate(joined)
        return self.output(fused)


class TransformerMultimodalNet(nn.Module):
    def __init__(
        self,
        tabular_features: int,
        targets: int,
        signal_channels: int,
        signal_length: int,
        token_dim: int,
        transformer_layers: int,
        attention_heads: int,
        dropout: float,
        fusion_dim: int,
        ecg_patch_size: int,
        ecg_patch_stride: int,
        use_ecg: bool = True,
    ):
        super().__init__()
        self.use_ecg = use_ecg
        self.tabular = TabularTransformerEncoder(
            n_features=tabular_features,
            token_dim=token_dim,
            depth=transformer_layers,
            heads=attention_heads,
            dropout=dropout,
        )
        self.ecg = (
            ECGPatchTransformerEncoder(
                in_channels=signal_channels,
                token_dim=token_dim,
                depth=transformer_layers,
                heads=attention_heads,
                dropout=dropout,
                signal_length=signal_length,
                patch_size=ecg_patch_size,
                patch_stride=ecg_patch_stride,
            )
            if use_ecg
            else None
        )
        self.fusion = ModalityAttentionFusion(token_dim, attention_heads, dropout)
        self.output = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, targets),
        )

    def forward(self, tabular: torch.Tensor, ecg: torch.Tensor | None = None) -> torch.Tensor:
        modality_tokens = [self.tabular(tabular)]
        if self.ecg is not None:
            if ecg is None:
                raise ValueError("ECG tensor is required for multimodal transformer model.")
            modality_tokens.append(self.ecg(ecg))
        fused = self.fusion(modality_tokens)
        return self.output(fused)


def create_model(config: dict[str, Any], tabular_features: int, targets: int) -> nn.Module:
    model_cfg = config["model"]
    data_cfg = config["data"]
    model_type = str(model_cfg.get("type", "multimodal"))
    if model_type in {"multimodal_transformer", "advanced_multimodal"}:
        return TransformerMultimodalNet(
            tabular_features=tabular_features,
            targets=targets,
            signal_channels=int(data_cfg.get("signal_channels", 12)),
            signal_length=int(data_cfg.get("signal_length", 1000)),
            token_dim=int(model_cfg.get("token_dim", 128)),
            transformer_layers=int(model_cfg.get("transformer_layers", 2)),
            attention_heads=int(model_cfg.get("attention_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.2)),
            fusion_dim=int(model_cfg.get("fusion_dim", 128)),
            ecg_patch_size=int(model_cfg.get("ecg_patch_size", 25)),
            ecg_patch_stride=int(model_cfg.get("ecg_patch_stride", 10)),
            use_ecg=bool(data_cfg.get("use_ecg", True)),
        )

    return GatedMultimodalNet(
        tabular_features=tabular_features,
        targets=targets,
        signal_channels=int(data_cfg.get("signal_channels", 12)),
        model_type=model_type,
        tabular_hidden=[int(x) for x in model_cfg.get("tabular_hidden", [128, 64])],
        ecg_embedding_dim=int(model_cfg.get("ecg_embedding_dim", 128)),
        fusion_dim=int(model_cfg.get("fusion_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        use_ecg=bool(data_cfg.get("use_ecg", True)),
    )

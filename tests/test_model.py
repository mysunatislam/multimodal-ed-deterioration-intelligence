import torch

from mdsed.models import MaskedBCEWithLogitsLoss, create_model


def test_multimodal_model_forward_and_masked_loss():
    config = {
        "data": {"signal_channels": 12, "use_ecg": True},
        "model": {
            "type": "multimodal",
            "tabular_hidden": [16],
            "ecg_embedding_dim": 16,
            "fusion_dim": 16,
            "dropout": 0.1,
        },
    }
    model = create_model(config, tabular_features=10, targets=3)
    logits = model(torch.randn(4, 10), torch.randn(4, 12, 128))
    labels = torch.randint(0, 2, (4, 3)).float()
    mask = torch.ones_like(labels)
    mask[0, 0] = 0
    loss = MaskedBCEWithLogitsLoss()(logits, labels, mask)

    assert logits.shape == (4, 3)
    assert torch.isfinite(loss)


def test_transformer_multimodal_model_forward():
    config = {
        "data": {"signal_channels": 12, "signal_length": 128, "use_ecg": True},
        "model": {
            "type": "multimodal_transformer",
            "token_dim": 16,
            "transformer_layers": 1,
            "attention_heads": 4,
            "fusion_dim": 16,
            "ecg_patch_size": 15,
            "ecg_patch_stride": 8,
            "dropout": 0.1,
        },
    }
    model = create_model(config, tabular_features=10, targets=3)
    logits = model(torch.randn(4, 10), torch.randn(4, 12, 128))

    assert logits.shape == (4, 3)

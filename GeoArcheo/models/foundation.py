# models/foundation.py
#
# PURPOSE:
#   Load Prithvi-EO-2.0 via TerraTorch (IBM's official loading library).
#   Freeze ALL its weights.
#   Given an image batch → return embedding.

import torch
import torch.nn as nn
import yaml
from terratorch.registry import BACKBONE_REGISTRY

from utils.config import load_config
cfg = load_config()


class PrithviBackbone(nn.Module):

    def __init__(self):
        super().__init__()

        print("Loading Prithvi-EO-2.0 via TerraTorch...")
        print(cfg['model']['prithvi_name'])

        # TerraTorch handles download + architecture + weight loading in one call
        self.encoder = BACKBONE_REGISTRY.build(
            cfg['model']['prithvi_name'],
            pretrained=True,
        )

        # FREEZE all weights
        total_frozen = 0
        for param in self.encoder.parameters():
            param.requires_grad = False
            total_frozen += param.numel()
        print(f"Prithvi loaded. {total_frozen:,} weights frozen.")

    def forward(self, images):
        features = self.encoder(images)
        last_features = features[-1]
        embedding = last_features[:, 0, :]
        return embedding


# ── TEST THIS FILE ALONE ─────────────────────────────────────
if __name__ == "__main__":
    model = PrithviBackbone()

    fake = torch.randn(
        2,
        cfg['image']['bands'],
        cfg['image']['size'],
        cfg['image']['size']
    )

    out = model(fake)
    print(f"Input:  {fake.shape}")
    print(f"Output: {out.shape}")
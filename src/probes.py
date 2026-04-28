"""
probes.py — 4 lightweight probe heads for intermediate predictions.

Prediction points (5 total):
    Probe 0: after layer1  (64-ch,  32×32)
    Probe 1: after layer2  (128-ch, 16×16)
    Probe 2: after layer3  (256-ch, 8×8)
    Probe 3: after layer4  (512-ch, 4×4)
    Final:   original fc   (the existing classifier)
"""

import torch
import torch.nn as nn


class ProbeHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, feature_map):
        x = self.pool(feature_map)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class ProbeNetwork(nn.Module):
    LAYER_CHANNELS = [64, 128, 256, 512]

    def __init__(self, backbone, num_classes: int = 10):
        super().__init__()
        self.backbone = backbone
        self._freeze_backbone()
        self.probes = nn.ModuleList([
            ProbeHead(channels, num_classes)
            for channels in self.LAYER_CHANNELS
        ])
        probe_params = sum(p.numel() for p in self.probes.parameters())
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        print(f"[probes] Created {len(self.probes)} probe heads")
        print(f"[probes] Probe parameters:    {probe_params:,}")
        print(f"[probes] Backbone parameters:  {backbone_params:,} (frozen)")

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        print("[probes] Backbone frozen")

    def forward(self, x):
        """Returns (final_logits, probe_logits)."""
        with torch.no_grad():
            final_logits, features = self.backbone.forward_features(x)
        probe_logits = [
            probe(feat.detach())
            for probe, feat in zip(self.probes, features)
        ]
        return final_logits, probe_logits

    def get_all_predictions(self, x):
        """Returns all 5 predictions [probe0..probe3, final] shallow→deep."""
        final_logits, probe_logits = self.forward(x)
        return probe_logits + [final_logits]

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

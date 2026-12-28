"""Shared multi-scale vision backbone for the rarity ONNX model (and its fine-tuner).

Wraps a timm ConvNeXt-family model so each 224x224 crop embeds to 1280-d: the pooled stage-4 output
(512-d, what a plain backbone returns) concatenated with channel mean+std statistics of the stride-8
and stride-16 stage maps. Those mid-level texture statistics keep 1-2px whitening nicks, hairline
scratches and foil embossing that the final 7x7 pool averages away.

    bb = MultiScaleBackbone()                       # trainable, ONNX-exportable
    feats = bb(crops)                               # (n, 3, 224, 224) -> (n, 1280)
"""

import timm
import torch
from torch import nn

# ConvNeXtV2-Pico with FCMAE self-supervised pretraining: the same tiny CNN family and INT8 speed as
# convnext_pico.d1_in1k, but its features preserve local wear and texture better than supervised IN1k.
ARCH = "convnextv2_pico.fcmae_ft_in1k"
# Stage indices (stride-8 and stride-16 maps) whose channel mean+std join the pooled stride-32 output.
MS_STAGES = (1, 2)


class MultiScaleBackbone(nn.Module):
    """ConvNeXt-family backbone emitting pooled stage-4 features plus mid-stage mean+std texture stats."""

    def __init__(self, arch: str = ARCH, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        x = bb.stem(x)
        parts: list[torch.Tensor] = []
        for i, stage in enumerate(bb.stages):
            x = stage(x)
            if i in MS_STAGES:
                mean = x.mean(dim=(2, 3))
                var = ((x * x).mean(dim=(2, 3)) - mean * mean).clamp_min(0.0)
                parts += [mean, var.sqrt()]
        return torch.cat([bb.forward_head(bb.norm_pre(x)), *parts], dim=1)

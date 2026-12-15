"""Model factory (timm, ImageNet-pretrained, single-logit output)."""
import timm
import torch.nn as nn

MODELS = {
    "efficientnet_b0": "efficientnet_b0",
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "eva02_tiny": "eva02_tiny_patch14_224",
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    return timm.create_model(MODELS[name], pretrained=pretrained, num_classes=1)

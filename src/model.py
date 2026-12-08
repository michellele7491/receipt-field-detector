"""One baseline architecture; pretrained weights are downloaded only when requested."""

import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d


def freeze_batchnorm(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            with torch.no_grad():
                frozen.weight.copy_(child.weight)
                frozen.bias.copy_(child.bias)
                frozen.running_mean.copy_(child.running_mean)
                frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            freeze_batchnorm(child)


def build_model(min_size=640, max_size=1024, pretrained=False):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
        box_score_thresh=0.001,
        box_detections_per_img=100,
    )
    # Keep architecture identical for pretrained training and offline checkpoint reload.
    freeze_batchnorm(model)
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 1e-5
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 5)
    # Explicit policy independent of whether pretrained weights were downloaded.
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad_(name.startswith(('layer2.', 'layer3.', 'layer4.')))
    return model


def load_checkpoint(path, device="cpu", allow_smoke=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    if checkpoint.get("smoke") and not allow_smoke:
        raise ValueError("Smoke checkpoint is not a trained product model")
    cfg = checkpoint["config"]
    model = build_model(cfg["min_size"], cfg["max_size"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint

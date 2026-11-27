from __future__ import annotations
from pathlib import Path
import torch
from torchvision import models


def architecture(name: str, classes: int, pretrained: bool = False) -> torch.nn.Module:
    if name == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = torch.nn.Linear(model.fc.in_features, classes)
    elif name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, classes)
    elif name == 'jaco_cnn':
        if pretrained: raise ValueError('JaCo CNN has no ImageNet weights')
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(), torch.nn.Linear(128, classes))
    else:
        raise ValueError(f'Unsupported architecture: {name}')
    return model


def load_model(name: str, path: str | Path, config: dict, device: str = 'cpu') -> tuple[torch.nn.Module, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing coconut-trained checkpoint: {path}. See README for training.')
    blob = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(blob, dict) or 'state_dict' not in blob or 'metadata' not in blob:
        raise ValueError('Checkpoint requires state_dict and metadata; raw ImageNet weights are rejected')
    meta = blob['metadata']
    if meta.get('architecture') != name or meta.get('classes') != config['classes']:
        raise ValueError('Checkpoint architecture or ordered classes differ from config.yaml')
    if meta.get('preprocessing') != config['preprocessing']:
        raise ValueError('Checkpoint preprocessing differs from config.yaml')
    model = architecture(name, len(config['classes']))
    model.load_state_dict(blob['state_dict'], strict=True)
    return model.to(device).eval(), meta


def target_layer(model: torch.nn.Module, name: str):
    if name == 'resnet50': return model.layer4[-1]
    if name == 'efficientnet_b0': return model.features[-1]
    if name == 'jaco_cnn': return model[6]
    raise ValueError(f'Unsupported architecture: {name}')

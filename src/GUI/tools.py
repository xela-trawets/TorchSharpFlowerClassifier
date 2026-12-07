import torch
from torchvision.models import resnet18, ResNet18_Weights

weights = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
torch.save(weights, "resnet18_imagenet1k.pth")

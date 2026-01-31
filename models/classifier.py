import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class MultiLabelResNet(nn.Module):
    def __init__(self, num_classes=20, pretrained=True):
        super(MultiLabelResNet, self).__init__()
        
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = resnet50(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)  # logits, use sigmoid later if needed

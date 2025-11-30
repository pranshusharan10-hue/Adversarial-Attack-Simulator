"""
CNN Model Architecture for CIFAR-10 Classification
"""

import torch
import torch.nn as nn
import torchvision.models as models


class SimpleCNN(nn.Module):
    """
    Simple CNN for CIFAR-10 classification
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU(inplace=True)
        
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        self.relu5 = nn.ReLU(inplace=True)
        
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu6 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.pool1(self.relu2(self.bn2(self.conv2(x))))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool2(self.relu4(self.bn4(self.conv4(x))))
        x = self.relu5(self.bn5(self.conv5(x)))
        x = self.pool3(self.relu6(self.bn6(self.conv6(x))))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
    
    def get_features(self, x):
        """Extract intermediate features for Grad-CAM"""
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.relu5(self.bn5(self.conv5(x)))
        x = self.relu6(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        return x


def get_resnet18(num_classes=10, pretrained=False):
    """
    Get ResNet18 model for CIFAR-10
    
    Args:
        num_classes: Number of output classes (10 for CIFAR-10)
        pretrained: Whether to use pretrained weights
        
    Returns:
        ResNet18 model
    """
    model = models.resnet18(pretrained=pretrained)
    
    # Modify first layer for CIFAR-10 (32x32 images instead of 224x224)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # Remove maxpool for smaller images
    
    # Modify final layer for CIFAR-10 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model


def get_model(model_type='resnet18', num_classes=10, pretrained=False):
    """
    Get model based on type
    
    Args:
        model_type: 'resnet18' or 'simple_cnn'
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights (only for ResNet)
        
    Returns:
        Model instance
    """
    if model_type == 'resnet18':
        return get_resnet18(num_classes, pretrained)
    elif model_type == 'simple_cnn':
        return SimpleCNN(num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


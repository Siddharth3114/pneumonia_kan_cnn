"""
KAN-CNN Hybrid Model for Pneumonia Detection
Combines CNN feature extraction with KAN-based classification
Architecture: ResNet-like CNN backbone + KAN classifier head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.kan_layer import KANLinear, KANBlock


class ConvBlock(nn.Module):
    """Enhanced convolutional block with batch norm and residual"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class AttentionModule(nn.Module):
    """Channel + Spatial attention for focusing on relevant regions"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel attention
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        # Spatial attention
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Channel attention
        ca = self.channel_att(x).view(x.size(0), x.size(1), 1, 1)
        x = x * ca
        
        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        return x * sa


class CNNBackbone(nn.Module):
    """CNN feature extractor with residual blocks and attention"""
    
    def __init__(self, in_channels=3):
        super().__init__()
        
        # Initial feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Residual blocks with increasing depth
        self.layer1 = nn.Sequential(
            ConvBlock(64, 64),
            ConvBlock(64, 64),
        )
        self.att1 = AttentionModule(64)
        
        self.layer2 = nn.Sequential(
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 128),
            ConvBlock(128, 128),
        )
        self.att2 = AttentionModule(128)
        
        self.layer3 = nn.Sequential(
            ConvBlock(128, 256, stride=2),
            ConvBlock(256, 256),
            ConvBlock(256, 256),
            ConvBlock(256, 256),
        )
        self.att3 = AttentionModule(256)
        
        self.layer4 = nn.Sequential(
            ConvBlock(256, 512, stride=2),
            ConvBlock(512, 512),
        )
        self.att4 = AttentionModule(512)
        
        # Global feature aggregation
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.global_max = nn.AdaptiveMaxPool2d(1)
        
        # Feature dimension: 512 * 2 (avg + max pooling)
        self.feature_dim = 1024
    
    def forward(self, x):
        x = self.stem(x)
        
        x = self.layer1(x)
        x = self.att1(x)
        
        x = self.layer2(x)
        x = self.att2(x)
        
        x = self.layer3(x)
        x = self.att3(x)
        
        x = self.layer4(x)
        x = self.att4(x)
        
        # Combine avg and max pooling
        avg_feat = self.global_avg(x).flatten(1)
        max_feat = self.global_max(x).flatten(1)
        
        return torch.cat([avg_feat, max_feat], dim=1)


class KANClassifier(nn.Module):
    """KAN-based classification head"""
    
    def __init__(self, in_features, num_classes=2, grid_size=5, dropout=0.4):
        super().__init__()
        
        self.classifier = nn.Sequential(
            KANBlock(in_features, 512, grid_size=grid_size, dropout=dropout),
            KANBlock(512, 256, grid_size=grid_size, dropout=dropout),
            KANBlock(256, 128, grid_size=grid_size, dropout=dropout * 0.75),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)


class KAN_CNN_Pneumonia(nn.Module):
    """
    KAN-CNN Hybrid Network for Pneumonia Detection
    
    Architecture:
    - CNN Backbone (ResNet-like with attention) for spatial feature extraction
    - KAN Classifier head for non-linear decision boundary
    - Combines benefits of CNN's local feature extraction with KAN's 
      expressive power through learnable activation functions
    """
    
    def __init__(self, num_classes=2, grid_size=5, dropout=0.4, pretrained_backbone=False):
        super().__init__()
        
        self.backbone = CNNBackbone(in_channels=3)
        self.kan_classifier = KANClassifier(
            in_features=self.backbone.feature_dim,
            num_classes=num_classes,
            grid_size=grid_size,
            dropout=dropout
        )
        
        # Dropout for regularization
        self.feature_dropout = nn.Dropout(dropout * 0.5)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract CNN features
        features = self.backbone(x)
        features = self.feature_dropout(features)
        
        # KAN classification
        logits = self.kan_classifier(features)
        
        return logits
    
    def get_feature_maps(self, x):
        """For visualization/CAM analysis"""
        return self.backbone.layer4(
            self.backbone.att3(
                self.backbone.layer3(
                    self.backbone.att2(
                        self.backbone.layer2(
                            self.backbone.att1(
                                self.backbone.layer1(
                                    self.backbone.stem(x)
                                )
                            )
                        )
                    )
                )
            )
        )


def create_model(num_classes=2, grid_size=5, dropout=0.4):
    """Factory function to create the KAN-CNN model"""
    model = KAN_CNN_Pneumonia(
        num_classes=num_classes,
        grid_size=grid_size,
        dropout=dropout
    )
    return model


if __name__ == '__main__':
    # Test model architecture
    model = create_model()
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"Model output shape: {out.shape}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

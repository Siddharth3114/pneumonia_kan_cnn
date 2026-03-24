"""
Training utilities: loss functions, schedulers, early stopping, checkpointing
"""

import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    Focuses learning on hard examples by down-weighting easy ones
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(weight=alpha, reduction='none')
    
    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingLoss(nn.Module):
    """Label smoothing to prevent overconfidence"""
    
    def __init__(self, num_classes=2, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.weight = weight
    
    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.num_classes - 1)
        
        # Create smooth label distribution
        one_hot = torch.zeros_like(pred).scatter_(1, target.unsqueeze(1), 1)
        smooth_labels = one_hot * confidence + (1 - one_hot) * smooth_val
        
        log_prob = nn.functional.log_softmax(pred, dim=1)
        loss = -(smooth_labels * log_prob).sum(dim=1)
        
        if self.weight is not None:
            w = self.weight[target]
            loss = loss * w
        
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combines Focal Loss + Label Smoothing for robust training
    """
    
    def __init__(self, class_weights=None, gamma=2.0, smoothing=0.1, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.focal = FocalLoss(alpha=class_weights, gamma=gamma)
        self.smooth = LabelSmoothingLoss(smoothing=smoothing, weight=class_weights)
    
    def forward(self, inputs, targets):
        return self.alpha * self.focal(inputs, targets) + \
               (1 - self.alpha) * self.smooth(inputs, targets)


class EarlyStopping:
    """Early stopping with best model checkpointing"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='max', save_path='best_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.save_path = save_path
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0
        self.should_stop = False
    
    def __call__(self, score, model, epoch):
        if self.best_score is None:
            self.best_score = score
            self._save(model)
            self.best_epoch = epoch
            return False
        
        improved = (self.mode == 'max' and score > self.best_score + self.min_delta) or \
                   (self.mode == 'min' and score < self.best_score - self.min_delta)
        
        if improved:
            self.best_score = score
            self._save(model)
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        
        return False
    
    def _save(self, model):
        os.makedirs(os.path.dirname(self.save_path) if os.path.dirname(self.save_path) else '.', exist_ok=True)
        torch.save(model.state_dict(), self.save_path)
    
    def load_best(self, model, device):
        sd = torch.load(self.save_path, map_location=device, weights_only=False)
        sd = {k: v.clone().contiguous() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
        model.load_state_dict(sd)
        return model


class WarmupCosineScheduler:
    """Warmup + Cosine Annealing LR scheduler"""
    
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, base_lr=0.001):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    def _get_lr(self):
        if self.current_epoch <= self.warmup_epochs:
            return self.base_lr * self.current_epoch / max(1, self.warmup_epochs)
        
        progress = (self.current_epoch - self.warmup_epochs) / \
                   max(1, self.total_epochs - self.warmup_epochs)
        cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine_decay


class AverageMeter:
    """Track running averages for loss and metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, path):
    """Save full training checkpoint"""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, device='cpu'):
    """Load training checkpoint"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    sd = checkpoint['model_state_dict']
    sd = {k: v.clone().contiguous() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    model.load_state_dict(sd)
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint.get('epoch', 0), checkpoint.get('best_val_acc', 0)


def get_optimizer(model, lr=1e-3, weight_decay=1e-4):
    """Get AdamW optimizer with separate param groups"""
    # Separate backbone and classifier params for different LRs
    backbone_params = list(model.backbone.parameters())
    classifier_params = list(model.kan_classifier.parameters())
    
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': lr * 0.1},       # Lower LR for backbone
        {'params': classifier_params, 'lr': lr},             # Higher LR for classifier
    ], weight_decay=weight_decay)

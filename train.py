"""
Main training script for KAN-CNN Pneumonia Detection
Usage: python train.py --data_dir data/chest_xray --epochs 50
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.kan_cnn import create_model
from utils.data_utils import get_dataloaders, get_class_weights
from utils.train_utils import (
    CombinedLoss, EarlyStopping, AverageMeter,
    save_checkpoint, load_checkpoint, get_optimizer, WarmupCosineScheduler
)


def parse_args():
    parser = argparse.ArgumentParser(description='KAN-CNN Pneumonia Detection Training')
    parser.add_argument('--data_dir', type=str, default='data/chest_xray',
                        help='Path to chest_xray dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Base learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for optimizer')
    parser.add_argument('--grid_size', type=int, default=5,
                        help='Grid size for KAN B-spline')
    parser.add_argument('--dropout', type=float, default=0.4,
                        help='Dropout rate')
    parser.add_argument('--patience', type=int, default=12,
                        help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    loss_meter = AverageMeter()
    all_preds, all_labels = [], []
    
    start = time.time()
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision if available
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Track metrics
        loss_meter.update(loss.item(), images.size(0))
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        # Progress update
        if (batch_idx + 1) % 20 == 0:
            elapsed = time.time() - start
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss_meter.avg:.4f} "
                  f"Time: {elapsed:.1f}s", end='\r')
    
    acc = accuracy_score(all_labels, all_preds)
    print()
    return loss_meter.avg, acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    all_preds, all_labels, all_probs = [], [], []
    
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss_meter.update(loss.item(), images.size(0))
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)
        
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    metrics = {
        'loss': loss_meter.avg,
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
        'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
    }
    
    return metrics


def train(args):
    set_seed(args.seed)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print("KAN-CNN Pneumonia Detection - Training")
    print('='*60)
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    print(f"\nLoading data from: {args.data_dir}")
    data = get_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=True
    )
    
    # Create model
    print("\nInitializing KAN-CNN Model...")
    model = create_model(
        num_classes=2,
        grid_size=args.grid_size,
        dropout=args.dropout
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Loss function with class weights
    class_weights = get_class_weights(data['train_dataset'], device)
    print(f"\nClass weights: NORMAL={class_weights[0]:.3f}, PNEUMONIA={class_weights[1]:.3f}")
    
    criterion = CombinedLoss(
        class_weights=class_weights,
        gamma=2.0,
        smoothing=0.1,
        alpha=0.6
    )
    
    # Optimizer
    optimizer = get_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=5,
        total_epochs=args.epochs,
        min_lr=1e-7,
        base_lr=args.lr
    )
    
    # Early stopping
    best_model_path = os.path.join(args.save_dir, 'best_model.pth')
    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=0.001,
        mode='max',
        save_path=best_model_path
    )
    
    # Resume from checkpoint if specified
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_val_acc = load_checkpoint(args.resume, model, optimizer, device)
        print(f"\nResuming from epoch {start_epoch}, best val acc: {best_val_acc:.4f}")
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_precision': [], 'val_recall': [], 'val_f1': []
    }
    
    print(f"\n{'='*60}")
    print(f"Starting training for {args.epochs} epochs")
    print('='*60)
    
    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = scheduler.step()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, data['train'], criterion, optimizer, device, epoch
        )
        
        # Validate
        val_metrics = validate(model, data['val'], criterion, device)
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_precision'].append(val_metrics['precision'])
        history['val_recall'].append(val_metrics['recall'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Print epoch results
        print(f"\nEpoch {epoch:3d}/{args.epochs} | LR: {current_lr:.2e}")
        print(f"  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"  Val   → Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} "
              f"| F1: {val_metrics['f1']:.4f}")
        
        # Early stopping check
        stop = early_stopping(val_metrics['accuracy'], model, epoch)
        
        if early_stopping.best_epoch == epoch:
            print(f"  ★ New best model! Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': early_stopping.best_score,
            }, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pth'))
        
        if stop:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            print(f"Best model was at epoch {early_stopping.best_epoch} "
                  f"with val accuracy: {early_stopping.best_score:.4f}")
            break
    
    # Save training history
    history_path = os.path.join(args.save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to: {history_path}")
    
    # Load best model and evaluate on test set
    print(f"\n{'='*60}")
    print("Loading best model for final test evaluation...")
    model = early_stopping.load_best(model, device)
    
    # Also save final model
    final_model_path = os.path.join(args.save_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    
    # Test evaluation
    test_metrics = validate(model, data['test'], criterion, device)
    
    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print('='*60)
    print(f"Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")
    print('='*60)
    
    if test_metrics['accuracy'] >= 0.93:
        print("Target accuracy of 93% ACHIEVED!")
    else:
        print(f"Target accuracy: 93% | Achieved: {test_metrics['accuracy']*100:.2f}%")
        print("  Try: more epochs, larger batch size, or --resume to continue training")
    
    # Save test results
    test_results = {
        'test_accuracy': test_metrics['accuracy'],
        'test_precision': test_metrics['precision'],
        'test_recall': test_metrics['recall'],
        'test_f1': test_metrics['f1'],
        'best_val_accuracy': early_stopping.best_score,
        'best_epoch': early_stopping.best_epoch,
        'total_epochs': epoch,
    }
    
    results_path = os.path.join(args.save_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2)
    print(f"\nTest results saved to: {results_path}")
    print(f"Best model saved to:   {best_model_path}")
    
    return test_metrics


if __name__ == '__main__':
    args = parse_args()
    train(args)

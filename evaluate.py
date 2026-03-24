"""
Comprehensive Evaluation Script for KAN-CNN Pneumonia Detection
Computes: Accuracy, Precision, Recall, F1 Score + confusion matrix, classification report

Usage:
    python evaluate.py --data_dir data/chest_xray --model_path results/best_model.pth
    python evaluate.py --data_dir data/chest_xray --model_path results/best_model.pth --use_tta
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.kan_cnn import create_model
from utils.data_utils import get_dataloaders, get_val_transform, get_tta_transforms


def parse_args():
    parser = argparse.ArgumentParser(description='KAN-CNN Pneumonia Detection - Evaluation')
    parser.add_argument('--data_dir', type=str, default='data/chest_xray',
                        help='Path to chest_xray dataset directory')
    parser.add_argument('--model_path', type=str, default='results/best_model.pth',
                        help='Path to trained model weights')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--use_tta', action='store_true',
                        help='Use Test-Time Augmentation (improves accuracy)')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Which split to evaluate on')
    parser.add_argument('--save_dir', type=str, default='results',
                        help='Directory to save evaluation results')
    parser.add_argument('--grid_size', type=int, default=5,
                        help='Grid size for KAN (must match training)')
    parser.add_argument('--dropout', type=float, default=0.4,
                        help='Dropout rate (must match training)')
    return parser.parse_args()


def run_inference(model, loader, device, use_tqdm=True):
    """Standard inference - returns predictions, labels, and probabilities"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    iterator = tqdm(loader, desc="Evaluating", ncols=80) if use_tqdm else loader
    
    with torch.no_grad():
        for images, labels in iterator:
            images = images.to(device, non_blocking=True)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs)
    )


def run_tta_inference(model, dataset, batch_size, device):
    """
    Test-Time Augmentation: run multiple augmented versions and average predictions
    Typically improves accuracy by 0.5-2%
    """
    from torch.utils.data import DataLoader
    from torchvision import datasets
    import copy
    
    tta_transforms = get_tta_transforms()
    all_probs = []
    
    print(f"\nRunning TTA with {len(tta_transforms)} augmentations...")
    
    for i, transform in enumerate(tta_transforms):
        # Create dataset with this transform
        tta_dataset = copy.copy(dataset)
        tta_dataset.transform = transform
        
        loader = DataLoader(
            tta_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        model.eval()
        probs_list = []
        labels_list = []
        
        with torch.no_grad():
            for images, labels in tqdm(loader, desc=f"  TTA {i+1}/{len(tta_transforms)}", ncols=70):
                images = images.to(device, non_blocking=True)
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                probs_list.extend(probs.cpu().numpy())
                if i == 0:
                    labels_list.extend(labels.numpy())
        
        all_probs.append(np.array(probs_list))
    
    # Average predictions across augmentations
    avg_probs = np.mean(all_probs, axis=0)
    preds = np.argmax(avg_probs, axis=1)
    labels = labels_list
    
    return np.array(preds), np.array(labels), avg_probs


def print_banner(text, char='=', width=65):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_metrics_table(metrics, class_names):
    """Pretty print metrics table"""
    print_banner("EVALUATION RESULTS")
    
    # Main metrics
    print(f"\n{'Metric':<20} {'Score':>10} {'Percentage':>12}")
    print("-" * 45)
    
    key_metrics = [
        ('Accuracy',  metrics['accuracy']),
        ('Precision', metrics['precision_weighted']),
        ('Recall',    metrics['recall_weighted']),
        ('F1 Score',  metrics['f1_weighted']),
    ]
    
    for name, val in key_metrics:
        status = "✅" if val >= 0.93 else "📊"
        print(f"{name:<20} {val:>10.4f} {val*100:>11.2f}%  {status if name=='Accuracy' else ''}")
    
    print("\n" + "-" * 45)
    print(f"{'AUC-ROC':<20} {metrics.get('auc_roc', 0):>10.4f}")
    print(f"{'Avg Precision':<20} {metrics.get('avg_precision', 0):>10.4f}")
    
    # Per-class metrics
    print_banner("PER-CLASS METRICS", char='-')
    print(f"\n{'Class':<15} {'Precision':>12} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 60)
    
    for cls_name, cls_metrics in metrics['per_class'].items():
        print(f"{cls_name:<15} {cls_metrics['precision']:>12.4f} "
              f"{cls_metrics['recall']:>10.4f} "
              f"{cls_metrics['f1']:>10.4f} "
              f"{cls_metrics['support']:>10}")
    
    # Confusion Matrix
    print_banner("CONFUSION MATRIX", char='-')
    cm = np.array(metrics['confusion_matrix'])
    
    print(f"\n{'':>15}", end='')
    print(f"  Predicted")
    print(f"{'':>15}", end='')
    for name in class_names:
        print(f"  {name:>10}", end='')
    print()
    print(f"{'':>15}" + "-" * (13 * len(class_names) + 2))
    
    for i, row in enumerate(cm):
        print(f"Actual {class_names[i]:>8} |", end='')
        for val in row:
            print(f"  {val:>10}", end='')
        print()
    
    # Derived confusion matrix metrics
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    if cm.shape == (2, 2):
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print_banner("CLINICAL METRICS (Binary Classification)", char='-')
        print(f"  Sensitivity (TPR / Recall):  {sensitivity:.4f} ({sensitivity*100:.2f}%)")
        print(f"  Specificity (TNR):           {specificity:.4f} ({specificity*100:.2f}%)")
        print(f"  PPV (Positive Predictive):   {ppv:.4f} ({ppv*100:.2f}%)")
        print(f"  NPV (Negative Predictive):   {npv:.4f} ({npv*100:.2f}%)")
        print(f"\n  True Positives (TP):  {tp}")
        print(f"  True Negatives (TN):  {tn}")
        print(f"  False Positives (FP): {fp}  (Normal → Pneumonia)")
        print(f"  False Negatives (FN): {fn}  (Pneumonia → Normal) ← Critical in medical AI")


def compute_all_metrics(preds, labels, probs, class_names):
    """Compute comprehensive metrics"""
    metrics = {}
    
    # Core metrics
    metrics['accuracy']           = accuracy_score(labels, preds)
    metrics['precision_weighted'] = precision_score(labels, preds, average='weighted', zero_division=0)
    metrics['recall_weighted']    = recall_score(labels, preds, average='weighted', zero_division=0)
    metrics['f1_weighted']        = f1_score(labels, preds, average='weighted', zero_division=0)
    
    metrics['precision_macro']    = precision_score(labels, preds, average='macro', zero_division=0)
    metrics['recall_macro']       = recall_score(labels, preds, average='macro', zero_division=0)
    metrics['f1_macro']           = f1_score(labels, preds, average='macro', zero_division=0)
    
    # AUC-ROC (binary)
    try:
        if probs.shape[1] == 2:
            metrics['auc_roc']       = roc_auc_score(labels, probs[:, 1])
            metrics['avg_precision'] = average_precision_score(labels, probs[:, 1])
    except Exception:
        metrics['auc_roc']       = 0.0
        metrics['avg_precision'] = 0.0
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Per-class metrics
    p_per_class = precision_score(labels, preds, average=None, zero_division=0)
    r_per_class = recall_score(labels, preds, average=None, zero_division=0)
    f_per_class = f1_score(labels, preds, average=None, zero_division=0)
    support     = np.bincount(labels)
    
    metrics['per_class'] = {}
    for i, cls_name in enumerate(class_names):
        metrics['per_class'][cls_name] = {
            'precision': float(p_per_class[i]),
            'recall':    float(r_per_class[i]),
            'f1':        float(f_per_class[i]),
            'support':   int(support[i]) if i < len(support) else 0
        }
    
    return metrics


def evaluate(args):
    print_banner("KAN-CNN PNEUMONIA DETECTION - EVALUATION")
    print(f"\n  Model:    {args.model_path}")
    print(f"  Data:     {args.data_dir}")
    print(f"  Split:    {args.split}")
    print(f"  TTA:      {'Enabled' if args.use_tta else 'Disabled'}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device:   {device}")
    
    # Verify model exists
    if not os.path.exists(args.model_path):
        print(f"\n❌ Model not found: {args.model_path}")
        print("  Please train the model first: python train.py")
        sys.exit(1)
    
    # Load data
    print(f"\nLoading dataset...")
    data = get_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False
    )
    
    class_names = data['class_names']
    eval_loader = data[args.split]
    eval_dataset = data[f'{args.split}_dataset']
    
    print(f"Evaluating on {args.split} split: {len(eval_dataset):,} images")
    
    # Load model
    print(f"\nLoading model weights...")
    model = create_model(
        num_classes=len(class_names),
        grid_size=args.grid_size,
        dropout=0.0  # No dropout during evaluation
    ).to(device)
    
    try:
        state_dict = torch.load(args.model_path, map_location=device, weights_only=False)
        # Clone any non-contiguous buffers before loading
        state_dict = {k: v.clone().contiguous() if isinstance(v, torch.Tensor) else v 
                      for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=True)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)
    
    model.eval()
    
    # Run inference
    print()
    start_time = time.time()
    
    if args.use_tta:
        preds, labels, probs = run_tta_inference(
            model, eval_dataset, args.batch_size, device
        )
    else:
        preds, labels, probs = run_inference(model, eval_loader, device)
    
    inference_time = time.time() - start_time
    throughput = len(labels) / inference_time
    
    # Compute metrics
    metrics = compute_all_metrics(preds, labels, probs, class_names)
    metrics['inference_time_sec'] = inference_time
    metrics['throughput_imgs_per_sec'] = throughput
    metrics['num_samples'] = len(labels)
    metrics['model_path'] = args.model_path
    metrics['split'] = args.split
    metrics['tta_used'] = args.use_tta
    
    # Print results
    print_metrics_table(metrics, class_names)
    
    # SKLearn full report
    print_banner("SKLEARN CLASSIFICATION REPORT", char='-')
    print(classification_report(labels, preds, target_names=class_names))
    
    # Timing
    print_banner("INFERENCE STATS", char='-')
    print(f"  Total samples:     {len(labels):,}")
    print(f"  Inference time:    {inference_time:.2f}s")
    print(f"  Throughput:        {throughput:.1f} images/sec")
    print(f"  Avg per image:     {1000/throughput:.2f}ms")
    
    # Goal check
    print_banner("ACCURACY TARGET CHECK")
    target = 0.93
    achieved = metrics['accuracy']
    
    if achieved >= target:
        print(f"\n  ✅ TARGET MET: {achieved*100:.2f}% >= {target*100:.1f}%")
    else:
        gap = target - achieved
        print(f"\n  ⚠  TARGET MISSED: {achieved*100:.2f}% < {target*100:.1f}%")
        print(f"     Gap: {gap*100:.2f}% — Try TTA (--use_tta) or more training epochs")
    
    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    suffix = '_tta' if args.use_tta else ''
    results_path = os.path.join(args.save_dir, f'eval_{args.split}{suffix}.json')
    
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj
    
    import json
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=convert_numpy)
    
    print(f"\n  Results saved to: {results_path}")
    print('='*65)
    
    return metrics


if __name__ == '__main__':
    args = parse_args()
    metrics = evaluate(args)
    
    # Exit with success/failure code for CI/CD pipelines
    sys.exit(0 if metrics['accuracy'] >= 0.93 else 1)

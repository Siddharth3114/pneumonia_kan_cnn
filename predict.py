"""
Single image prediction script
Usage: python predict.py --image path/to/xray.jpg --model_path results/best_model.pth
"""

import os
import sys
import argparse

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.kan_cnn import create_model
from utils.data_utils import get_val_transform


def parse_args():
    parser = argparse.ArgumentParser(description='Predict pneumonia from single X-ray image')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to X-ray image (jpg/png)')
    parser.add_argument('--model_path', type=str, default='results/best_model.pth',
                        help='Path to trained model weights')
    parser.add_argument('--grid_size', type=int, default=5)
    return parser.parse_args()


def predict_single(image_path, model_path, grid_size=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = create_model(num_classes=2, grid_size=grid_size, dropout=0.0).to(device)
    sd = torch.load(model_path, map_location=device, weights_only=False)
    sd = {k: v.clone().contiguous() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    
    class_names = ['NORMAL', 'PNEUMONIA']
    transform = get_val_transform()
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)[0]
        pred_idx = output.argmax(dim=1).item()
    
    pred_class = class_names[pred_idx]
    confidence = probs[pred_idx].item()
    
    print(f"\n{'='*50}")
    print(f"Image: {image_path}")
    print(f"{'='*50}")
    print(f"Prediction: {pred_class}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"\nClass probabilities:")
    for cls, prob in zip(class_names, probs):
        bar = '█' * int(prob * 30)
        print(f"  {cls:<12} {prob*100:6.2f}%  {bar}")
    print('='*50)
    
    return pred_class, confidence


if __name__ == '__main__':
    args = parse_args()
    predict_single(args.image, args.model_path, args.grid_size)

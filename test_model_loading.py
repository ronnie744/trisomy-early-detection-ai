import os
import sys
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
from pathlib import Path

# Add the project directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import model classes from urls.py
from config.urls import build_supervised_model, UltrasoundAutoencoder

def test_model_loading():
    print("Testing TrisomyGate model loading...")
    
    # Check model file exists
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'trisomy_gate_v5.pth')
    print(f"Model path: {model_path}")
    print(f"Model exists: {os.path.exists(model_path)}")
    
    if not os.path.exists(model_path):
        print("ERROR: Model file not found!")
        return False
    
    try:
        # Load the checkpoint
        print("Loading checkpoint...")
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        # Build models
        print("Building supervised model...")
        sup_model = build_supervised_model(pretrained=False)
        print("Building autoencoder...")
        ae_model = UltrasoundAutoencoder()
        
        # Load state dicts
        print("Loading supervised state dict...")
        sup_model.load_state_dict(checkpoint['supervised_state_dict'])
        print("Loading autoencoder state dict...")
        ae_model.load_state_dict(checkpoint['autoencoder_state_dict'])
        
        # Get model parameters
        print(f"Supervised model parameters: {checkpoint.get('fusion_alpha', 'NOT_FOUND')}")
        print(f"Use AE signal: {checkpoint.get('use_ae_signal', 'NOT_FOUND')}")
        print(f"Clinical threshold: {checkpoint.get('clinical_threshold', 'NOT_FOUND')}")
        print(f"Invalid threshold: {checkpoint.get('invalid_threshold', 'NOT_FOUND')}")
        
        print("SUCCESS: Models loaded successfully!")
        return True
        
    except Exception as e:
        print(f"ERROR loading models: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_yolo_loading():
    print("\nTesting YOLO model loading...")
    
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'nt_yolo.pt')
    print(f"YOLO model path: {model_path}")
    print(f"YOLO model exists: {os.path.exists(model_path)}")
    
    if not os.path.exists(model_path):
        print("ERROR: YOLO model file not found!")
        return False
    
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print("SUCCESS: YOLO model loaded successfully!")
        return True
    except Exception as e:
        print(f"ERROR loading YOLO model: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_model_loading()
    test_yolo_loading()

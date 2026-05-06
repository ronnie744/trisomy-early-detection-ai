import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pathlib import Path
from django.conf import settings


class CNNService:
    def __init__(self):
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = ["Normal", "T13", "T18", "T21"]
        self.label_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_label = {i: c for c, i in self.label_to_idx.items()}
        self.trisomy_group = {"T13": 13, "T18": 18, "T21": 21}
        self.risk_level = {"Normal": "Low", "T13": "High", "T18": "High", "T21": "High"}
        
        # Image preprocessing
        self.image_size = 300
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])
    
    def load_model(self, model_path=None):
        """Load EfficientNet-B3 model with custom classifier"""
        if model_path is None:
            model_path = Path(settings.BASE_DIR) / 'models' / 'trisomy_gate_v5.pth'
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"CNN model not found at {model_path}")
        
        try:
            # Load the actual model from checkpoint
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # Handle different model structures
            if 'supervised_state_dict' in checkpoint:
                # This is the trisomy_gate_v5 model structure
                # Load the actual model architecture from the checkpoint
                self.model = models.efficientnet_b3(pretrained=False)
                in_features = self.model.classifier[1].in_features
                
                # Update classifier to match our classes
                self.model.classifier[1] = nn.Sequential(
                    nn.Dropout(p=0.35),
                    nn.Linear(in_features, len(self.classes))
                )
                
                # Load the supervised state dict
                self.model.load_state_dict(checkpoint['supervised_state_dict'], strict=False)
                print(f"Loaded supervised classifier from {model_path}")
            else:
                # Try direct loading with EfficientNet-B3
                self.model = models.efficientnet_b3(pretrained=False)
                in_features = self.model.classifier[1].in_features
                
                # Update classifier to match our classes
                self.model.classifier[1] = nn.Sequential(
                    nn.Dropout(p=0.35),
                    nn.Linear(in_features, len(self.classes))
                )
                
                # Load state dict
                self.model.load_state_dict(checkpoint, strict=False)
            
            self.model.to(self.device)
            self.model.eval()
            
            print(f"CNN model loaded successfully from {model_path}")
            return True
            
        except Exception as e:
            print(f"Error loading CNN model: {e}")
            raise e
    
    def predict(self, image_path):
        """Predict trisomy class from karyotype image"""
        if self.model is None:
            self.load_model()
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                logits = self.model(image_tensor)
                probabilities = F.softmax(logits, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
                
            predicted_label = self.idx_to_label[predicted_class.item()]
            confidence_score = confidence.item()
            
            # Get all class probabilities
            all_probs = probabilities.cpu().numpy()[0]
            class_probabilities = {
                self.classes[i]: float(all_probs[i]) 
                for i in range(len(self.classes))
            }
            
            # Add comprehensive logging
            print(f"CNN prediction: {predicted_label}")
            print(f"CNN confidence: {confidence_score:.3f}")
            print(f"Class probabilities: {class_probabilities}")
            print(f"Target group: {self.trisomy_group.get(predicted_label, None)}")
            
            return {
                'prediction': predicted_label,
                'confidence': confidence_score,
                'risk_level': self.risk_level[predicted_label],
                'class_probabilities': class_probabilities,
                'target_group': self.trisomy_group.get(predicted_label, None)
            }
            
        except Exception as e:
            print(f"Error in CNN prediction: {e}")
            raise e
    
    def get_model_info(self):
        """Get model performance information"""
        return {
            'model_name': 'EfficientNet-B3',
            'classes': self.classes,
            'accuracy': '~69.5%',
            'macro_f1': '~0.3456',
            'limitation': 'Dataset is highly imbalanced. Normal samples dominate. T13/T18/T21 have fewer real examples. The hybrid validation system helps improve reliability.'
        }


# Global CNN service instance
cnn_service = CNNService()

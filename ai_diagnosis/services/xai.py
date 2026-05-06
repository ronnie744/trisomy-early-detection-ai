import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from django.conf import settings
from .cnn import cnn_service


class XAIService:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def generate_gradcam(self, image_path, target_layer_name='features.8.0', save_path=None):
        """
        Generate Grad-CAM heatmap for CNN explainability
        
        Args:
            image_path: Path to input image
            target_layer_name: Target layer for Grad-CAM (EfficientNet feature layer)
            save_path: Path to save heatmap image
        
        Returns:
            Dictionary with heatmap URL and generation info
        """
        try:
            if cnn_service.model is None:
                cnn_service.load_model()
            
            model = cnn_service.model
            model.eval()
            
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            original_size = image.size
            
            # Preprocess for model
            input_tensor = cnn_service.transform(image).unsqueeze(0).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = F.softmax(logits, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
                predicted_label = cnn_service.idx_to_label[predicted_class.item()]
            
            # Register hooks for Grad-CAM
            gradients = {}
            activations = {}
            
            def forward_hook(module, input, output):
                activations['target'] = output
            
            def backward_hook(module, grad_input, grad_output):
                gradients['target'] = grad_output[0]
            
            # Find target layer
            target_layer = None
            for name, module in model.named_modules():
                if target_layer_name in name:
                    target_layer = module
                    break
            
            if target_layer is None:
                # Fallback to last feature layer
                for name, module in reversed(list(model.named_modules())):
                    if 'features' in name and hasattr(module, 'weight'):
                        target_layer = module
                        break
            
            if target_layer is None:
                raise ValueError("Could not find suitable target layer for Grad-CAM")
            
            # Register hooks
            forward_handle = target_layer.register_forward_hook(forward_hook)
            backward_handle = target_layer.register_backward_hook(backward_hook)
            
            try:
                # Forward pass
                output = model(input_tensor)
                
                # Zero gradients
                model.zero_grad()
                
                # Backward pass for predicted class
                class_score = output[0, predicted_class.item()]
                class_score.backward(retain_graph=True)
                
                # Get gradients and activations
                target_gradients = gradients['target']
                target_activations = activations['target']
                
                # Generate weights
                weights = torch.mean(target_gradients, dim=(2, 3), keepdim=True)
                
                # Generate heatmap
                cam = torch.sum(weights * target_activations, dim=1)
                cam = F.relu(cam)
                
                # Normalize and resize
                cam = cam - cam.min()
                cam = cam / cam.max()
                cam = cam.squeeze().cpu().numpy()
                
                # Resize to original image size
                cam_resized = cv2.resize(cam, original_size)
                
                # Apply colormap
                heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                
                # Create overlay
                original_image = np.array(image)
                overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
                
                # Save heatmap if path provided
                if save_path:
                    Image.fromarray(overlay).save(save_path)
                
                return {
                    "heatmap_url": save_path,
                    "heatmap_generated": True,
                    "predicted_class": predicted_label,
                    "confidence": confidence.item(),
                    "target_layer": target_layer_name if target_layer_name else "auto-detected",
                    "message": "Grad-CAM heatmap generated successfully"
                }
                
            finally:
                # Clean up hooks
                forward_handle.remove()
                backward_handle.remove()
                
        except Exception as e:
            print(f"Error generating Grad-CAM: {e}")
            return {
                "heatmap_url": None,
                "heatmap_generated": False,
                "predicted_class": None,
                "confidence": 0.0,
                "target_layer": target_layer_name,
                "message": f"Error generating Grad-CAM: {str(e)}"
            }
    
    def generate_saliency_map(self, image_path, save_path=None):
        """
        Generate saliency map as alternative XAI method
        
        Args:
            image_path: Path to input image
            save_path: Path to save saliency map
        
        Returns:
            Dictionary with saliency map info
        """
        try:
            if cnn_service.model is None:
                cnn_service.load_model()
            
            model = cnn_service.model
            model.eval()
            
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            original_size = image.size
            
            # Preprocess for model (with gradients)
            input_tensor = cnn_service.transform(image).unsqueeze(0).to(self.device)
            input_tensor.requires_grad_()
            
            # Forward pass
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
            
            # Backward pass
            model.zero_grad()
            class_score = output[0, predicted_class.item()]
            class_score.backward()
            
            # Get gradients
            gradients = input_tensor.grad.data.squeeze().cpu().numpy()
            
            # Convert to absolute values and normalize
            saliency = np.abs(gradients)
            saliency = np.max(saliency, axis=0)
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
            
            # Resize to original image size
            saliency_resized = cv2.resize(saliency, original_size)
            
            # Apply colormap
            saliency_colored = cv2.applyColorMap(np.uint8(255 * saliency_resized), cv2.COLORMAP_HOT)
            saliency_colored = cv2.cvtColor(saliency_colored, cv2.COLOR_BGR2RGB)
            
            # Create overlay
            original_image = np.array(image)
            overlay = cv2.addWeighted(original_image, 0.7, saliency_colored, 0.3, 0)
            
            # Save saliency map if path provided
            if save_path:
                Image.fromarray(overlay).save(save_path)
            
            return {
                "saliency_url": save_path,
                "saliency_generated": True,
                "predicted_class": cnn_service.idx_to_label[predicted_class.item()],
                "confidence": confidence.item(),
                "message": "Saliency map generated successfully"
            }
            
        except Exception as e:
            print(f"Error generating saliency map: {e}")
            return {
                "saliency_url": None,
                "saliency_generated": False,
                "predicted_class": None,
                "confidence": 0.0,
                "message": f"Error generating saliency map: {str(e)}"
            }
    
    def get_xai_info(self):
        """Get XAI method information"""
        return {
            "gradcam": {
                "method": "Gradient-weighted Class Activation Mapping",
                "purpose": "Visualize which regions the CNN focuses on for prediction",
                "how": "Uses gradients of the target class flowing into the final convolutional layer"
            },
            "saliency": {
                "method": "Saliency Maps",
                "purpose": "Show pixel-level importance for prediction",
                "how": "Computes gradients of the target class with respect to input pixels"
            },
            "note": "XAI helps explain CNN decisions visually, increasing trust and interpretability in medical AI."
        }


# Global XAI service instance
xai_service = XAIService()

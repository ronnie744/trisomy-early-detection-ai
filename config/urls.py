"""
URL configuration for config project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import timm
from ultralytics import YOLO
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

# TrisomyGateV5 constants and classes
IMAGE_SIZE = 224
AE_SIZE = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

ae_eval_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((AE_SIZE, AE_SIZE)),
    transforms.ToTensor(),
])

tta_transforms_list = [
    eval_transforms,
    transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
                        transforms.RandomHorizontalFlip(p=1.0),
                        transforms.ToTensor(),
                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]),
    transforms.Compose([transforms.Resize((int(IMAGE_SIZE*1.08), int(IMAGE_SIZE*1.08))),
                        transforms.CenterCrop(IMAGE_SIZE),
                        transforms.ToTensor(),
                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]),
    transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
                        transforms.ColorJitter(brightness=0.10, contrast=0.10),
                        transforms.ToTensor(),
                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]),
    transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
                        transforms.RandomRotation(degrees=5),
                        transforms.ToTensor(),
                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]),
]

def build_supervised_model(pretrained=True):
    """
    EfficientNet-B0 with custom 2-class head.
    Dropout increased slightly vs v4 for better regularization.
    """
    model = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=0)
    in_features = model.num_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.45),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.35),
        nn.Linear(256, 2),
    )
    return model

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.net(x)

class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, output_padding=0):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1,
                               output_padding=output_padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UltrasoundAutoencoder(nn.Module):
    """
    CNN Autoencoder for anomaly detection.
    Input  : (B, 1, 128, 128) — grayscale
    Output : (B, 1, 128, 128) — reconstruction
    Bottleneck: (B, 256, 8, 8) — 16384-dim latent
    No skip connections (intentional) — bottleneck must encode structure.
    """
    def __init__(self):
        super().__init__()
        # Encoder: 128→64→32→16→8
        self.enc1 = ConvBlock(1,   32,  stride=2)
        self.enc2 = ConvBlock(32,  64,  stride=2)
        self.enc3 = ConvBlock(64,  128, stride=2)
        self.enc4 = ConvBlock(128, 256, stride=2)
        self.bottleneck = nn.Sequential(
            ConvBlock(256, 256, stride=1),
            ConvBlock(256, 256, stride=1),
        )
        # Decoder: 8→16→32→64→128
        self.dec4 = DeconvBlock(256, 128)
        self.dec3 = DeconvBlock(128,  64)
        self.dec2 = DeconvBlock( 64,  32)
        self.dec1 = DeconvBlock( 32,  16)
        self.out_conv = nn.Sequential(
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        x = self.enc1(x); x = self.enc2(x)
        x = self.enc3(x); x = self.enc4(x)
        return self.bottleneck(x)

    def decode(self, z):
        z = self.dec4(z); z = self.dec3(z)
        z = self.dec2(z); z = self.dec1(z)
        return self.out_conv(z)

    def forward(self, x): return self.decode(self.encode(x))

@torch.no_grad()
def clinical_predict_v5(
    image_input,
    sup_model,
    ae_model,
    device,
    alpha,
    use_ae,
    standard_thresh,
    invalid_thresh,
    re_low,
    re_high,
    use_tta=True
):
    """
    v5 hybrid clinical inference.

    Outputs:
        STANDARD     → valid plane, proceed to NT measurement
        NON-STANDARD → adjust fetal position, retake scan
        INVALID      → image quality too low, retake
    """
    sup_model.eval(); ae_model.eval()
    img = (Image.open(image_input).convert('RGB')
           if isinstance(image_input, str) else image_input.convert('RGB'))

    # Supervised score (TTA or single pass)
    if use_tta:
        probs_list = []
        for t in tta_transforms_list:
            tensor = t(img).unsqueeze(0).to(device)
            probs_list.append(torch.softmax(sup_model(tensor), dim=1)[0].cpu().numpy())
        sup_probs = np.mean(probs_list, axis=0)
    else:
        tensor    = eval_transforms(img).unsqueeze(0).to(device)
        sup_probs = torch.softmax(sup_model(tensor), dim=1)[0].cpu().numpy()
    p_std_sup = float(sup_probs[1])

    # Autoencoder RE
    ae_tensor = ae_eval_transforms(img).unsqueeze(0).to(device)
    recon     = ae_model(ae_tensor)
    re        = F.mse_loss(recon, ae_tensor).item()
    re_norm   = float(np.clip((re - re_low) / (re_high - re_low + 1e-8), 0.0, 1.0))
    p_std_ae  = 1.0 - re_norm

    # Fused score (or supervised-only if AE not useful)
    if use_ae:
        p_fused = alpha * p_std_sup + (1 - alpha) * p_std_ae
    else:
        p_fused = p_std_sup  # pure supervised

    # Decision
    confidence = max(p_fused, 1 - p_fused)
    if confidence < invalid_thresh:
        decision = 'INVALID'
        action   = 'Image quality too low. Retake the scan.'
    elif p_fused >= standard_thresh:
        decision = 'STANDARD'
        action   = 'Valid standard plane. Proceed to NT measurement.'
    else:
        decision = 'NON-STANDARD'
        action   = 'Fetal position incorrect. Adjust and retake.'

    return {
        'decision'          : decision,
        'confidence'        : f'{p_fused:.1%}',
        'action'            : action,
        'p_standard_sup'    : round(p_std_sup, 4),
        'p_standard_ae'     : round(p_std_ae, 4),
        'p_standard_fused'  : round(p_fused, 4),
        'reconstruction_err': round(re, 6),
        'use_ae'            : use_ae,
    }

# NT YOLO functions
def choose_nt_box(boxes, strategy="highest_conf"):
    if boxes is None or len(boxes) == 0:
        return None

    conf = boxes.conf.detach().cpu().numpy()
    xyxy = boxes.xyxy.detach().cpu().numpy()

    if strategy == "highest_conf":
        return int(np.argmax(conf))

    if strategy == "largest_area":
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        return int(np.argmax(areas))

    if strategy == "conf_area":
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        score = conf * np.sqrt(np.maximum(areas, 1))
        return int(np.argmax(score))

    raise ValueError(f"Unknown strategy: {strategy}")

def predict_nt(image_path, model, conf=0.10, iou=0.5, strategy="highest_conf"):
    results = model.predict(
        source=str(image_path),
        imgsz=640,  # cfg.imgsz, adjust as needed
        conf=conf,
        iou=iou,
        device="cpu",  # DEVICE, adjust as needed
        verbose=False,
    )

    r = results[0]
    n_boxes = len(r.boxes) if r.boxes is not None else 0

    if n_boxes == 0:
        return {
            "fname": Path(image_path).name,
            "status": "NO_DETECTION",
            "n_boxes": 0,
            "confidence": None,
            "box_xyxy": None,
            "nt_height_px": None,
            "all_boxes_xyxy": [],
            "all_conf": [],
        }

    idx = choose_nt_box(r.boxes, strategy=strategy)

    all_boxes = r.boxes.xyxy.detach().cpu().numpy()
    all_conf = r.boxes.conf.detach().cpu().numpy()

    x1, y1, x2, y2 = all_boxes[idx]
    h_px = float(y2 - y1)
    conf_val = float(all_conf[idx])

    return {
        "fname": Path(image_path).name,
        "status": "DETECTED",
        "n_boxes": int(n_boxes),
        "confidence": conf_val,
        "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
        "nt_height_px": h_px,
        "all_boxes_xyxy": all_boxes.tolist(),
        "all_conf": all_conf.tolist(),
    }

def get_mm_per_pixel(image_path):
    # Return (scale, source). None means measurement in mm is unavailable.
    # Valid options would include:
    # 1. DICOM PixelSpacing / ImagerPixelSpacing metadata, if preserved.
    # 2. A visible ultrasound scale bar extracted reliably.
    # 3. A known calibrated acquisition protocol.
    allow_uncalibrated_demo_mm = False  # cfg.allow_uncalibrated_demo_mm
    demo_mm_per_px = 0.1  # cfg.demo_mm_per_px
    if allow_uncalibrated_demo_mm:
        return demo_mm_per_px, "DEMO_FIXED_MM_PER_PX_NOT_CLINICAL"
    return None, "UNAVAILABLE_NO_CALIBRATION"

def clinical_gate(
    prediction: Dict[str, Any],
    image_path,
    gestational_age_weeks: Optional[float] = None,
    crl_mm: Optional[float] = None,
    clinician_reviewed: bool = False,
):
    mm_per_px, scale_source = get_mm_per_pixel(image_path)

    gate = {
        "fname": Path(image_path).name,
        "clinical_status": "BLOCKED_NOT_CLINICAL",
        "reasons": [],
        "scale_source": scale_source,
        "nt_height_px": prediction.get("nt_height_px"),
        "nt_mm": None,
        "risk_label": "UNKNOWN_BLOCKED",
        "requires_clinician_review": True,
    }

    if prediction.get("status") != "DETECTED":
        gate["reasons"].append("No NT detection.")
        return gate

    min_detection_conf_for_clinical = 0.30  # cfg.min_detection_conf_for_clinical
    if prediction.get("confidence") is None or prediction["confidence"] < min_detection_conf_for_clinical:
        gate["reasons"].append(
            f"Detection confidence below clinical minimum: {prediction.get('confidence')} < {min_detection_conf_for_clinical}"
        )

    if mm_per_px is None:
        gate["reasons"].append("Missing valid pixel-to-mm calibration.")

    if gestational_age_weeks is None and crl_mm is None:
        gate["reasons"].append("Missing gestational age or CRL clinical context.")

    if not clinician_reviewed:
        gate["reasons"].append("Clinician review not completed.")

    if mm_per_px is not None and prediction.get("nt_height_px") is not None:
        nt_mm = prediction["nt_height_px"] * mm_per_px
        gate["nt_mm"] = float(nt_mm)

    if len(gate["reasons"]) == 0:
        gate["clinical_status"] = "PASS_REVIEW_REQUIRED"
        nt_high_risk_mm = 3.0  # cfg.nt_high_risk_mm
        gate["risk_label"] = (
            "HIGH_RISK_BY_NT_THRESHOLD"
            if gate["nt_mm"] is not None and gate["nt_mm"] >= nt_high_risk_mm
            else "LOW_RISK_BY_NT_THRESHOLD"
        )

    return gate

# Global model variables (will be loaded on first request)
trisomy_gate_models = None
nt_yolo_model = None

def load_trisomy_gate_models():
    global trisomy_gate_models
    if trisomy_gate_models is not None:
        return trisomy_gate_models
    
    # TODO: Replace with actual model paths
    model_path = os.path.join(settings.BASE_DIR, 'models', 'trisomy_gate_v5.pth')
    
    if not os.path.exists(model_path):
        # Return None if model not found - will use fallback
        return None
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        sup_model = build_supervised_model(pretrained=False)
        ae_model = UltrasoundAutoencoder()
        sup_model.load_state_dict(checkpoint['supervised_state_dict'])
        ae_model.load_state_dict(checkpoint['autoencoder_state_dict'])
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        sup_model.to(device)
        ae_model.to(device)
        sup_model.eval()
        ae_model.eval()
        
        trisomy_gate_models = {
            'sup_model': sup_model,
            'ae_model': ae_model,
            'device': device,
            'alpha': checkpoint.get('fusion_alpha', 0.7),
            'use_ae': checkpoint.get('use_ae_signal', True),
            'standard_thresh': checkpoint.get('clinical_threshold', 0.65),
            'invalid_thresh': checkpoint.get('invalid_threshold', 0.55),
            're_low': checkpoint.get('re_low', 0.001),
            're_high': checkpoint.get('re_high', 0.01),
        }
        return trisomy_gate_models
    except Exception as e:
        print(f"Error loading TrisomyGate models: {e}")
        return None

def load_nt_yolo_model():
    global nt_yolo_model
    if nt_yolo_model is not None:
        return nt_yolo_model
    
    # TODO: Replace with actual model path
    model_path = os.path.join(settings.BASE_DIR, 'models', 'nt_yolo.pt')
    
    if not os.path.exists(model_path):
        # Return None if model not found - will use fallback
        return None
    
    try:
        model = YOLO(model_path)
        nt_yolo_model = model
        return model
    except Exception as e:
        print(f"Error loading NT YOLO model: {e}")
        return None

def home(request):
    return render(request, 'index.html')

@csrf_exempt
def predict_standard(request):
    if request.method == 'POST':
        try:
            # Get uploaded image
            if 'image' not in request.FILES:
                return JsonResponse({'error': 'No image uploaded'}, status=400)
            
            image_file = request.FILES['image']
            
            # Save temporary file
            temp_path = os.path.join(settings.BASE_DIR, 'temp', f'temp_{image_file.name}')
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
            
            with open(temp_path, 'wb+') as f:
                for chunk in image_file.chunks():
                    f.write(chunk)
            
            try:
                # Try to load and use real model
                models = load_trisomy_gate_models()
                if models:
                    result = clinical_predict_v5(
                        temp_path,
                        sup_model=models['sup_model'],
                        ae_model=models['ae_model'],
                        device=models['device'],
                        alpha=models['alpha'],
                        use_ae=models['use_ae'],
                        standard_thresh=models['standard_thresh'],
                        invalid_thresh=models['invalid_thresh'],
                        re_low=models['re_low'],
                        re_high=models['re_high'],
                        use_tta=True
                    )
                    return JsonResponse(result)
                else:
                    # Fallback to random if model not available
                    import random
                    result = random.choice(['STANDARD', 'NON-STANDARD', 'INVALID'])
                    confidence = round(random.uniform(0.5, 1.0), 2)
                    return JsonResponse({
                        'decision': result,
                        'confidence': f'{confidence:.1%}',
                        'action': 'Model not loaded - using placeholder',
                        'p_standard_sup': confidence,
                        'p_standard_ae': confidence,
                        'p_standard_fused': confidence,
                        'reconstruction_err': 0.005,
                        'use_ae': True,
                    })
            finally:
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Invalid method'}, status=400)

@csrf_exempt
def predict_trisomy_ultrasound(request):
    if request.method == 'POST':
        try:
            # Get uploaded image
            if 'image' not in request.FILES:
                return JsonResponse({'error': 'No image uploaded'}, status=400)
            
            image_file = request.FILES['image']
            
            # Save temporary file
            temp_path = os.path.join(settings.BASE_DIR, 'temp', f'temp_{image_file.name}')
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
            
            with open(temp_path, 'wb+') as f:
                for chunk in image_file.chunks():
                    f.write(chunk)
            
            try:
                # Try to load and use real model
                model = load_nt_yolo_model()
                if model:
                    prediction = predict_nt(temp_path, model, conf=0.10, iou=0.5, strategy="highest_conf")
                    gate = clinical_gate(prediction, temp_path, gestational_age_weeks=None, crl_mm=None, clinician_reviewed=False)
                    
                    return JsonResponse({
                        'status': prediction['status'],
                        'confidence': prediction.get('confidence'),
                        'nt_height_px': prediction.get('nt_height_px'),
                        'clinical_status': gate['clinical_status'],
                        'risk_label': gate['risk_label'],
                        'reasons': gate['reasons'],
                        'nt_mm': gate.get('nt_mm'),
                        'requires_clinician_review': gate['requires_clinician_review'],
                    })
                else:
                    # Fallback to random if model not available
                    import random
                    status = random.choice(['DETECTED', 'NO_DETECTION'])
                    confidence = round(random.uniform(0.5, 1.0), 2) if status == 'DETECTED' else None
                    return JsonResponse({
                        'status': status,
                        'confidence': confidence,
                        'nt_height_px': random.uniform(10, 30) if status == 'DETECTED' else None,
                        'clinical_status': 'BLOCKED_NOT_CLINICAL',
                        'risk_label': 'UNKNOWN_BLOCKED',
                        'reasons': ['Model not loaded - using placeholder'],
                        'nt_mm': None,
                        'requires_clinician_review': True,
                    })
            finally:
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Invalid method'}, status=400)

@csrf_exempt
def predict_trisomy_karyotype(request):
    if request.method == 'POST':
        # Placeholder for model 3: Trisomy Detection from Karyotype
        # TODO: Implement karyotype model
        import random
        result = random.choice(['Detected', 'Not Detected'])
        confidence = round(random.uniform(0.5, 1.0), 2)
        return JsonResponse({'result': result, 'confidence': confidence})
    return JsonResponse({'error': 'Invalid method'}, status=400)

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', home, name='home'),
    path('ai_diagnosis/', include('ai_diagnosis.urls')),
    path('api/predict_standard/', predict_standard, name='predict_standard'),
    path('api/predict_trisomy_ultrasound/', predict_trisomy_ultrasound, name='predict_trisomy_ultrasound'),
    path('api/predict_trisomy_karyotype/', predict_trisomy_karyotype, name='predict_trisomy_karyotype'),
]

if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

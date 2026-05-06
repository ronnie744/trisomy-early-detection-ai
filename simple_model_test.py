import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm

# Define the model classes directly to avoid Django import issues
def build_supervised_model(pretrained=True):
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
        print(f"Fusion alpha: {checkpoint.get('fusion_alpha', 'NOT_FOUND')}")
        print(f"Use AE signal: {checkpoint.get('use_ae_signal', 'NOT_FOUND')}")
        print(f"Clinical threshold: {checkpoint.get('clinical_threshold', 'NOT_FOUND')}")
        print(f"Invalid threshold: {checkpoint.get('invalid_threshold', 'NOT_FOUND')}")
        print(f"RE low: {checkpoint.get('re_low', 'NOT_FOUND')}")
        print(f"RE high: {checkpoint.get('re_high', 'NOT_FOUND')}")
        
        print("SUCCESS: Models loaded successfully!")
        return True, checkpoint
        
    except Exception as e:
        print(f"ERROR loading models: {e}")
        import traceback
        traceback.print_exc()
        return False, None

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
    success, checkpoint = test_model_loading()
    test_yolo_loading()
    
    if success and checkpoint:
        print(f"\nModel parameters found:")
        for key, value in checkpoint.items():
            if isinstance(value, (int, float, bool, str)):
                print(f"  {key}: {value}")

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter
from django.conf import settings
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class YOLOService:
    def __init__(self):
        self.model = None
        self.device = 'cuda' if YOLO and Path('/dev/nvidia0').exists() else 'cpu'
        self.imgsz = 640
        self.use_mock = False
        
        # YOLO class names as specified in notebook (exact order from cell 9)
        self.yolo_names = [
            "A1", "C10", "C11", "C12", "D13", "D14", "D15", "E16", "E17", "E18", 
            "F19", "A2", "F20", "G21", "G22", "A3", "B4", "B5", "C6", "C7", 
            "C8", "C9", "X", "Y"
        ]
        
        self.yolo_name_to_id = {name: i for i, name in enumerate(self.yolo_names)}
    
    def normalize_group_name(self, name):
        """Convert YOLO label to chromosome group number (exact logic from notebook cell 10)"""
        s = str(name).strip()
        digits = ''.join([c for c in s if c.isdigit()])
        if digits:
            return int(digits)
        return s
    
    def load_model(self, model_path=None):
        """Load YOLO model for chromosome detection"""
        if model_path is None:
            model_path = Path(settings.BASE_DIR) / 'models' / 'nt_yolo.pt'
        
        if not Path(model_path).exists():
            print(f"YOLO model not found at {model_path}, using mock service")
            self.use_mock = True
            return True
        
        try:
            self.model = YOLO(str(model_path))
            
            # Check if it's a COCO model (wrong model)
            if any('person' in str(name) for name in self.model.names.values()):
                print("⚠️ WARNING: Loading COCO model instead of chromosome model!")
                print("Please copy your trained chromosome YOLO model to:")
                print(f"  {model_path}")
                print("Using mock service for now...")
                self.use_mock = True
                return True
            
            # Check if it has chromosome labels
            has_chromosome_labels = any(label in str(self.model.names.values()) 
                                      for label in ['D13', 'E18', 'G21', 'A1'])
            
            if has_chromosome_labels:
                print(f"✅ YOLO chromosome model loaded successfully from {model_path}")
                self.use_mock = False
                return True
            else:
                print("⚠️ Model doesn't contain chromosome labels, using mock service")
                self.use_mock = True
                return True
            
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Using mock service for now...")
            self.use_mock = True
            return True
    
    def detect_chromosomes(self, image_path, conf=0.20, iou=0.45, save_detection_path=None):
        """Detect chromosomes in karyotype image"""
        if self.model is None:
            self.load_model()
        
        try:
            image_path = Path(image_path)
            image = np.array(Image.open(image_path).convert("RGB"))
            
            # Use mock detection if wrong model loaded
            if self.use_mock or not YOLO or self.model is None:
                return self._mock_detection(image, save_detection_path)
            
            # Check if model has chromosome labels
            has_chromosome_labels = any(label in str(self.model.names.values()) 
                                      for label in ['D13', 'E18', 'G21', 'A1'])
            
            if not has_chromosome_labels:
                print("⚠️ Using mock detection - model doesn't have chromosome labels")
                return self._mock_detection(image, save_detection_path)
            
            # Run real YOLO detection
            results = self.model.predict(
                source=str(image_path),
                conf=conf,
                iou=iou,
                imgsz=self.imgsz,
                verbose=False,
                device=self.device
            )
            
            result = results[0]
            annotated = result.plot()[:, :, ::-1]  # BGR to RGB
            
            # Process detections
            detections = []
            group_counts = Counter()
            
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    class_name = list(self.model.names.values())[class_id] if class_id < len(self.model.names) else f"class_{class_id}"
                    confidence = float(box.conf.item())
                    
                    # Normalize group name
                    group = self.normalize_group_name(class_name)
                    group_counts[group] += 1
                    
                    detections.append({
                        "class_id": class_id,
                        "class_name": class_name,
                        "group": group,
                        "confidence": confidence,
                        "bbox": box.xyxy[0].cpu().numpy().tolist()
                    })
            
            # Save annotated image if path provided
            if save_detection_path:
                Image.fromarray(annotated).save(save_detection_path)
            
            return {
                "status": "ok",
                "image": image,
                "annotated": annotated,
                "detections": detections,
                "group_counts": dict(group_counts),
                "num_detected": len(detections),
                "message": "real_yolo"
            }
            
        except Exception as e:
            print(f"Error in YOLO detection: {e}")
            return self._mock_detection(image, save_detection_path)
    
    def _mock_detection(self, image, save_detection_path=None):
        """Mock chromosome detection for testing when real model not available"""
        print("🔧 Using mock chromosome detection for testing")
        
        # Generate realistic mock detections
        h, w = image.shape[:2]
        
        # Create mock chromosome detections (24 pairs = 48 chromosomes total)
        mock_detections = []
        group_counts = Counter()
        
        # Generate mock bounding boxes for each chromosome group
        for i, class_name in enumerate(self.yolo_names):
            # Each chromosome group should have 2 chromosomes (normal) or sometimes 3 (trisomy)
            count = 2
            if class_name in ['D13', 'E18', 'G21'] and np.random.random() < 0.3:  # 30% chance of trisomy
                count = 3
            
            group = self.normalize_group_name(class_name)
            group_counts[group] = count
            
            # Generate mock detections
            for j in range(count):
                # Random position in image
                x1 = np.random.randint(50, w - 150)
                y1 = np.random.randint(50, h - 150)
                x2 = x1 + np.random.randint(80, 120)
                y2 = y1 + np.random.randint(40, 80)
                
                mock_detections.append({
                    "class_id": i,
                    "class_name": class_name,
                    "group": group,
                    "confidence": round(np.random.uniform(0.7, 0.95), 3),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)]
                })
        
        # Create annotated image with mock detections
        annotated = image.copy()
        for det in mock_detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(annotated, det["class_name"], (int(x1), int(y1) - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Save annotated image if path provided
        if save_detection_path:
            Image.fromarray(annotated).save(save_detection_path)
        
        return {
            "status": "mock",
            "image": image,
            "annotated": annotated,
            "detections": mock_detections,
            "group_counts": dict(group_counts),
            "num_detected": len(mock_detections),
            "message": "mock_chromosome_detection"
        }
    
    def get_chromosome_counts(self, detections):
        """Extract chromosome group counts from detections"""
        group_counts = Counter()
        for detection in detections:
            group = detection["group"]
            group_counts[group] += 1
        return dict(group_counts)
    
    def get_model_info(self):
        """Get YOLO model information"""
        return {
            'model_name': 'YOLOv8',
            'classes': self.yolo_names,
            'imgsz': self.imgsz,
            'purpose': 'Chromosome group detection in karyotype images'
        }


# Global YOLO service instance
yolo_service = YOLOService()

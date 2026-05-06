import os
import json
import uuid
from pathlib import Path
from datetime import datetime
from django.conf import settings
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile

from .cnn import cnn_service
from .yolo import yolo_service  
from .validation import validation_service
from .xai import xai_service


class PipelineService:
    def __init__(self):
        self.upload_dir = Path(settings.MEDIA_ROOT) / 'uploads'
        self.detection_dir = Path(settings.MEDIA_ROOT) / 'detections'
        self.heatmap_dir = Path(settings.MEDIA_ROOT) / 'heatmaps'
        
        # Create directories if they don't exist
        for dir_path in [self.upload_dir, self.detection_dir, self.heatmap_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def generate_unique_filename(self, original_filename, prefix=""):
        """Generate unique filename for uploaded files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        name = Path(original_filename).stem
        ext = Path(original_filename).suffix
        return f"{prefix}{timestamp}_{unique_id}_{name}{ext}"
    
    def save_uploaded_file(self, uploaded_file):
        """Save uploaded file and return path"""
        filename = self.generate_unique_filename(uploaded_file.name, "upload_")
        file_path = self.upload_dir / filename
        
        # Save file
        with open(file_path, 'wb+') as destination:
            for chunk in uploaded_file.chunks():
                destination.write(chunk)
        
        return str(file_path)
    
    def run_complete_pipeline(self, image_file):
        """
        Run complete AI diagnostic pipeline
        
        Args:
            image_file: Uploaded image file
        
        Returns:
            Complete pipeline results dictionary
        """
        try:
            # Step 1: Save uploaded image
            original_image_path = self.save_uploaded_file(image_file)
            original_filename = Path(original_image_path).name
            
            # Initialize results dictionary
            results = {
                'status': 'processing',
                'timestamp': datetime.now().isoformat(),
                'original_image': f'/media/uploads/{original_filename}',
                'pipeline_steps': {}
            }
            
            # Step 2: CNN Classification
            try:
                results['pipeline_steps']['cnn'] = {'status': 'running'}
                cnn_result = cnn_service.predict(original_image_path)
                results['pipeline_steps']['cnn'] = {
                    'status': 'completed',
                    'result': cnn_result
                }
                results['prediction'] = cnn_result['prediction']
                results['confidence'] = cnn_result['confidence']
                results['risk_level'] = cnn_result['risk_level']
                results['class_probabilities'] = cnn_result['class_probabilities']
                
                # Log CNN results with full details
                print(f"CNN prediction: {cnn_result['prediction']}")
                print(f"CNN confidence: {cnn_result['confidence']:.3f}")
                print(f"Class probabilities: {cnn_result['class_probabilities']}")
                print(f"Target group: {cnn_result.get('target_group', None)}")
                print(f"CNN model path: {Path(settings.BASE_DIR) / 'models' / 'trisomy_gate_v5.pth'}")
                print(f"Original image: {original_image_path}")
            except Exception as e:
                results['pipeline_steps']['cnn'] = {
                    'status': 'error',
                    'error': str(e)
                }
                raise Exception(f"CNN classification failed: {str(e)}")
            
            # Step 3: YOLO Chromosome Detection
            try:
                results['pipeline_steps']['yolo'] = {'status': 'running'}
                
                # Generate detection image path
                detection_filename = self.generate_unique_filename(original_filename, "detection_")
                detection_image_path = self.detection_dir / detection_filename
                
                # Run YOLO detection
                yolo_result = yolo_service.detect_chromosomes(
                    original_image_path, 
                    save_detection_path=str(detection_image_path)
                )
                
                results['pipeline_steps']['yolo'] = {
                    'status': 'completed',
                    'result': yolo_result
                }
                
                # Extract key information
                results['yolo'] = {
                    'num_detected': yolo_result['num_detected'],
                    'image_url': f'/media/detections/{detection_filename}',
                    'detections': yolo_result['detections']
                }
                results['counts'] = yolo_result['group_counts']
                
                # Log YOLO results with full details
                print(f"YOLO num_detected: {yolo_result['num_detected']}")
                print(f"YOLO group_counts: {yolo_result['group_counts']}")
                print(f"YOLO detections: {yolo_result.get('detections', [])}")
                print(f"Detection image path: {detection_image_path}")
                
            except Exception as e:
                results['pipeline_steps']['yolo'] = {
                    'status': 'error',
                    'error': str(e)
                }
                raise Exception(f"YOLO detection failed: {str(e)}")
            
            # Step 4: Biological Validation
            try:
                results['pipeline_steps']['validation'] = {'status': 'running'}
                validation_result = validation_service.validate_prediction(
                    results['prediction'], 
                    results['counts']
                )
                results['pipeline_steps']['validation'] = {
                    'status': 'completed',
                    'result': validation_result
                }
                results['validation'] = validation_result
                
                # Log validation results
                print(f"Validation: {validation_result}")
                print(f"Target group: {validation_result.get('target_group', None)}")
                print(f"Validation status: {validation_result.get('status', None)}")
                
            except Exception as e:
                results['pipeline_steps']['validation'] = {
                    'status': 'error',
                    'error': str(e)
                }
                raise Exception(f"Validation failed: {str(e)}")
            
            # Step 5: Grad-CAM XAI
            try:
                results['pipeline_steps']['xai'] = {'status': 'running'}
                
                # Generate heatmap image path
                heatmap_filename = self.generate_unique_filename(original_filename, "heatmap_")
                heatmap_image_path = self.heatmap_dir / heatmap_filename
                
                # Generate Grad-CAM
                xai_result = xai_service.generate_gradcam(
                    original_image_path,
                    save_path=str(heatmap_image_path)
                )
                
                results['pipeline_steps']['xai'] = {
                    'status': 'completed',
                    'result': xai_result
                }
                
                results['xai'] = {
                    'heatmap_url': f'/media/heatmaps/{heatmap_filename}' if xai_result['heatmap_generated'] else None,
                    'heatmap_generated': xai_result['heatmap_generated'],
                    'message': xai_result['message']
                }
                
            except Exception as e:
                results['pipeline_steps']['xai'] = {
                    'status': 'error',
                    'error': str(e)
                }
                # XAI failure shouldn't break the whole pipeline
                results['xai'] = {
                    'heatmap_url': None,
                    'heatmap_generated': False,
                    'message': f"XAI generation failed: {str(e)}"
                }
            
            # Step 6: Generate final summary
            results['summary'] = self.generate_final_summary(results)
            results['status'] = 'completed'
            
            return results
            
        except Exception as e:
            results['status'] = 'error'
            results['error'] = str(e)
            return results
    
    def generate_final_summary(self, results):
        """Generate final summary of the pipeline results"""
        try:
            prediction = results.get('prediction', 'Unknown')
            confidence = results.get('confidence', 0.0)
            validation = results.get('validation', {})
            yolo_info = results.get('yolo', {})
            
            # Determine final status
            if validation.get('status') == 'VALIDATED':
                final_status = 'VALIDATED'
                status_text = f"Validated {prediction} Prediction"
            elif validation.get('status') == 'INCONCLUSIVE':
                final_status = 'INCONCLUSIVE'
                status_text = f"Inconclusive - {validation.get('message', 'Further review needed')}"
            else:
                final_status = 'ERROR'
                status_text = "Validation Error"
            
            # Create summary text
            summary_parts = [
                f"The system predicts {prediction} with {confidence:.1%} confidence.",
                f"YOLO detected {yolo_info.get('num_detected', 0)} chromosomes."
            ]
            
            if validation.get('target_group'):
                target_group = validation['target_group']
                detected_count = validation['detected_count']
                summary_parts.append(f"Group {target_group} count: {detected_count}.")
            
            if validation.get('status') == 'VALIDATED':
                summary_parts.append("The CNN prediction was biologically validated.")
            elif validation.get('status') == 'INCONCLUSIVE':
                summary_parts.append(f"Validation result: {validation.get('message', 'Inconclusive')}.")
            
            summary_text = " ".join(summary_parts)
            
            return {
                'final_status': final_status,
                'status_text': status_text,
                'text': summary_text,
                'prediction': prediction,
                'confidence': confidence,
                'target_chromosome_group': validation.get('target_group'),
                'detected_count': validation.get('detected_count'),
                'validation_status': validation.get('status'),
                'validation_message': validation.get('message')
            }
            
        except Exception as e:
            return {
                'final_status': 'ERROR',
                'status_text': 'Summary Generation Error',
                'text': f"Error generating summary: {str(e)}",
                'prediction': None,
                'confidence': 0.0,
                'target_chromosome_group': None,
                'detected_count': None,
                'validation_status': None,
                'validation_message': None
            }
    
    def get_pipeline_info(self):
        """Get information about the AI pipeline"""
        return {
            'name': 'AI-Powered Trisomy Type Diagnosis Pipeline',
            'description': 'Complete multi-stage AI diagnostic pipeline for trisomy classification from karyotype images',
            'steps': [
                {
                    'step': 1,
                    'name': 'CNN Classification',
                    'model': 'EfficientNet-B3',
                    'purpose': 'Predict trisomy class (Normal/T13/T18/T21)',
                    'accuracy': '~69.5%'
                },
                {
                    'step': 2,
                    'name': 'YOLO Chromosome Detection',
                    'model': 'YOLOv8',
                    'purpose': 'Detect and group individual chromosomes',
                    'output': 'Chromosome group counts'
                },
                {
                    'step': 3,
                    'name': 'Biological Validation',
                    'method': 'Chromosome counting verification',
                    'purpose': 'Validate CNN prediction with biological evidence',
                    'rules': [
                        'T21 + group 21 count = 3 → VALIDATED',
                        'T18 + group 18 count = 3 → VALIDATED',
                        'T13 + group 13 count = 3 → VALIDATED',
                        'Normal + no trisomy groups with count >= 3 → VALIDATED'
                    ]
                },
                {
                    'step': 4,
                    'name': 'Grad-CAM XAI',
                    'method': 'Gradient-weighted Class Activation Mapping',
                    'purpose': 'Explain CNN decision visually',
                    'output': 'Heatmap overlay'
                }
            ],
            'note': 'This system combines CNN classification, YOLO chromosome detection, chromosome counting, and Grad-CAM explainability. The final decision is not based only on classification; it is biologically validated by checking chromosome copy number.'
        }


# Global pipeline service instance
pipeline_service = PipelineService()

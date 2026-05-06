from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
import json
import traceback

from .services.pipeline import pipeline_service


def diagnosis_dashboard(request):
    """
    Main diagnosis dashboard page
    """
    return render(request, 'ai_diagnosis/diagnosis_dashboard.html')


@csrf_exempt
@require_http_methods(["POST"])
def analyze_image(request):
    """
    API endpoint for complete AI analysis pipeline
    """
    try:
        # Check if image was uploaded
        if 'image' not in request.FILES:
            return JsonResponse({
                'error': 'No image uploaded',
                'status': 'error'
            }, status=400)
        
        image_file = request.FILES['image']
        
        # Validate file type
        allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
        if image_file.content_type not in allowed_types:
            return JsonResponse({
                'error': 'Invalid file type. Please upload JPEG or PNG image.',
                'status': 'error'
            }, status=400)
        
        # Validate file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        if image_file.size > max_size:
            return JsonResponse({
                'error': 'File too large. Maximum size is 10MB.',
                'status': 'error'
            }, status=400)
        
        # Run complete pipeline
        results = pipeline_service.run_complete_pipeline(image_file)
        
        # Format response according to specification
        if results['status'] == 'completed':
            # Calculate final diagnosis
            final_diagnosis = "INCONCLUSIVE"
            if results['validation']['status'] == 'VALIDATED':
                final_diagnosis = f"BIOLOGICALLY CONFIRMED TRISOMY {results['prediction']}"
            elif results['prediction'] == 'Normal':
                final_diagnosis = "LIKELY NORMAL"
            else:
                final_diagnosis = f"INCONCLUSIVE - CNN suggests {results['prediction']}"
            
            response = {
                "cnn_suggestion": results['prediction'],
                "confidence": round(results['confidence'], 2),
                "risk_level": results['risk_level'],
                "counts": results['counts'],
                "validation": results['validation'],
                "final_diagnosis": final_diagnosis,
                "yolo": {
                    "num_detected": results['yolo']['num_detected'],
                    "image_url": results['yolo']['image_url']
                },
                "xai": {
                    "heatmap_url": results['xai']['heatmap_url']
                },
                "summary": results['summary'],
                "status": "success"
            }
        else:
            response = {
                'error': results.get('error', 'Pipeline failed'),
                'status': 'error',
                'pipeline_steps': results.get('pipeline_steps', {})
            }
        
        return JsonResponse(response)
        
    except Exception as e:
        print(f"Error in analyze_image: {str(e)}")
        print(traceback.format_exc())
        
        return JsonResponse({
            'error': f'Analysis failed: {str(e)}',
            'status': 'error'
        }, status=500)


@require_http_methods(["GET"])
def pipeline_info(request):
    """
    Get information about the AI pipeline
    """
    try:
        info = pipeline_service.get_pipeline_info()
        return JsonResponse({
            'info': info,
            'status': 'success'
        })
    except Exception as e:
        return JsonResponse({
            'error': f'Failed to get pipeline info: {str(e)}',
            'status': 'error'
        }, status=500)


@require_http_methods(["GET"])
def health_check(request):
    """
    Health check endpoint for the AI diagnosis service
    """
    try:
        # Check if models are available
        from .services.cnn import cnn_service
        from .services.yolo import yolo_service
        
        cnn_available = cnn_service.model is not None
        yolo_available = yolo_service.model is not None
        
        return JsonResponse({
            'status': 'healthy',
            'services': {
                'cnn': 'available' if cnn_available else 'not_loaded',
                'yolo': 'available' if yolo_available else 'not_loaded'
            }
        })
    except Exception as e:
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e)
        }, status=500)

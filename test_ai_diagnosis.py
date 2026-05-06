#!/usr/bin/env python
"""
Test script to validate AI diagnosis implementation against notebook
"""

import os
import sys
import django
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
django.setup()

def test_label_normalization():
    """Test label normalization matches notebook exactly"""
    print("🧪 Testing Label Normalization...")
    
    from ai_diagnosis.services.yolo import yolo_service
    
    test_cases = [
        ("D13", 13),
        ("E18", 18), 
        ("G21", 21),
        ("A1", 1),
        ("C10", 10),
        ("X", "X"),
        ("Y", "Y"),
        ("A2", 2),
        ("F19", 19),
    ]
    
    for input_name, expected in test_cases:
        result = yolo_service.normalize_group_name(input_name)
        status = "✅" if result == expected else "❌"
        print(f"  {status} {input_name} → {result} (expected: {expected})")
        
        if result != expected:
            print(f"    ❌ MISMATCH: Got {result}, expected {expected}")
            return False
    
    return True

def test_validation_logic():
    """Test validation logic matches requirements exactly"""
    print("\n🧪 Testing Validation Logic...")
    
    from ai_diagnosis.services.validation import validation_service
    
    test_cases = [
        # (prediction, counts, expected_status, expected_target, expected_count)
        ("T21", {"21": 3, "18": 2, "13": 2}, "VALIDATED", 21, 3),
        ("T21", {"21": 2, "18": 2, "13": 2}, "INCONCLUSIVE", 21, 2),
        ("T18", {"18": 3, "21": 2, "13": 2}, "VALIDATED", 18, 3),
        ("T13", {"13": 3, "21": 2, "18": 2}, "VALIDATED", 13, 3),
        ("Normal", {"21": 2, "18": 2, "13": 2}, "VALIDATED", None, None),
        ("Normal", {"21": 3, "18": 2, "13": 2}, "INCONCLUSIVE", None, None),
        ("Normal", {"21": 2, "18": 3, "13": 2}, "INCONCLUSIVE", None, None),
        ("Normal", {"21": 2, "18": 2, "13": 3}, "INCONCLUSIVE", None, None),
    ]
    
    for prediction, counts, expected_status, expected_target, expected_count in test_cases:
        result = validation_service.validate_prediction(prediction, counts)
        
        status_match = result["status"] == expected_status
        target_match = result["target_group"] == expected_target
        count_match = result["detected_count"] == expected_count
        
        overall_match = status_match and target_match and count_match
        status = "✅" if overall_match else "❌"
        
        print(f"  {status} {prediction} + {counts}")
        print(f"    Result: {result['status']}, target={result['target_group']}, count={result['detected_count']}")
        print(f"    Expected: {expected_status}, target={expected_target}, count={expected_count}")
        
        if not overall_match:
            print(f"    ❌ VALIDATION LOGIC MISMATCH")
            print(f"    Debug: Full result = {result}")
            return False
    
    return True

def test_yolo_class_names():
    """Test YOLO class names match notebook exactly"""
    print("\n🧪 Testing YOLO Class Names...")
    
    from ai_diagnosis.services.yolo import yolo_service
    
    # Expected from notebook cell 9
    expected_names = [
        "A1", "C10", "C11", "C12", "D13", "D14", "D15", "E16", "E17", "E18", 
        "F19", "A2", "F20", "G21", "G22", "A3", "B4", "B5", "C6", "C7", 
        "C8", "C9", "X", "Y"
    ]
    
    actual_names = yolo_service.yolo_names
    
    match = actual_names == expected_names
    status = "✅" if match else "❌"
    
    print(f"  {status} YOLO class names match notebook")
    
    if not match:
        print(f"    ❌ Expected: {expected_names}")
        print(f"    ❌ Actual:   {actual_names}")
        return False
    
    return True

def test_constants():
    """Test constants match notebook"""
    print("\n🧪 Testing Constants...")
    
    from ai_diagnosis.services.cnn import cnn_service
    from ai_diagnosis.services.validation import validation_service
    
    # Test classes
    expected_classes = ["Normal", "T13", "T18", "T21"]
    classes_match = cnn_service.classes == expected_classes
    
    # Test trisomy groups
    expected_trisomy_groups = {"T13": 13, "T18": 18, "T21": 21}
    trisomy_match = validation_service.trisomy_group == expected_trisomy_groups
    
    # Test image size
    expected_image_size = 300
    size_match = cnn_service.image_size == expected_image_size
    
    overall_match = classes_match and trisomy_match and size_match
    status = "✅" if overall_match else "❌"
    
    print(f"  {status} Constants match notebook")
    print(f"    Classes: {classes_match}")
    print(f"    Trisomy groups: {trisomy_match}")
    print(f"    Image size: {size_match}")
    
    if not overall_match:
        print(f"    ❌ CONSTANTS MISMATCH")
        return False
    
    return True

def test_file_paths():
    """Test file paths are correctly configured"""
    print("\n🧪 Testing File Paths...")
    
    from django.conf import settings
    from pathlib import Path
    
    # Check media directories exist
    media_root = Path(settings.MEDIA_ROOT)
    uploads_dir = media_root / 'uploads'
    detections_dir = media_root / 'detections'
    heatmaps_dir = media_root / 'heatmaps'
    
    paths_exist = all([
        media_root.exists(),
        uploads_dir.exists(),
        detections_dir.exists(),
        heatmaps_dir.exists()
    ])
    
    status = "✅" if paths_exist else "❌"
    print(f"  {status} Media directories exist")
    print(f"    Media root: {media_root}")
    print(f"    Uploads: {uploads_dir}")
    print(f"    Detections: {detections_dir}")
    print(f"    Heatmaps: {heatmaps_dir}")
    
    if not paths_exist:
        print(f"    ❌ MISSING DIRECTORIES")
        return False
    
    return True

def main():
    """Run all validation tests"""
    print("🚨 AI DIAGNOSIS VALIDATION AGAINST NOTEBOOK")
    print("=" * 60)
    
    tests = [
        test_constants,
        test_yolo_class_names,
        test_label_normalization,
        test_validation_logic,
        test_file_paths,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  ❌ Test failed with error: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED - Implementation matches notebook!")
        return True
    else:
        print("❌ SOME TESTS FAILED - Implementation needs fixes!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

#!/usr/bin/env python
"""
Debug validation logic issue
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

def debug_validation():
    """Debug the validation logic issue"""
    print("🔍 DEBUGGING VALIDATION LOGIC")
    
    from ai_diagnosis.services.validation import validation_service
    
    # Test case that's failing
    prediction = "T21"
    counts = {"21": 3, "18": 2, "13": 2}
    
    print(f"Input: prediction={prediction}, counts={counts}")
    print(f"Counts type: {type(counts)}")
    print(f"Keys in counts: {list(counts.keys())}")
    print(f"Key types: {[type(k) for k in counts.keys()]}")
    
    # Check trisomy groups
    print(f"Trisomy groups: {validation_service.trisomy_group}")
    print(f"Target group for T21: {validation_service.trisomy_group[prediction]}")
    print(f"Target group type: {type(validation_service.trisomy_group[prediction])}")
    
    # Manual lookup
    target_group = validation_service.trisomy_group[prediction]
    detected_count = counts.get(target_group, 0)
    
    print(f"Manual lookup: target_group={target_group}, detected_count={detected_count}")
    print(f"Expected: target_group=21, detected_count=3")
    
    # Run actual validation
    result = validation_service.validate_prediction(prediction, counts)
    print(f"Validation result: {result}")

if __name__ == "__main__":
    debug_validation()

from collections import Counter


class ValidationService:
    def __init__(self):
        self.trisomy_group = {"T13": 13, "T18": 18, "T21": 21}
        self.normal_count = 2
        self.trisomy_count = 3
    
    def validate_prediction(self, prediction, group_counts):
        """
        Biological validation of CNN prediction using chromosome counting
        
        Args:
            prediction: CNN prediction (Normal, T13, T18, T21)
            group_counts: Dictionary of chromosome group counts from YOLO
        
        Returns:
            validation_result: Dictionary with validation status and details
        """
        print(f"VALIDATION INPUT: prediction={prediction}, group_counts={group_counts}")
        try:
            validation_result = {
                "status": "INCONCLUSIVE",
                "message": "",
                "target_group": None,
                "detected_count": None,
                "expected_count": None,
                "validation_rule": ""
            }
            
            if prediction == "Normal":
                # For normal prediction, no trisomy group should have count >= 3
                trisomy_groups = [13, 18, 21]
                has_trisomy = any(
                    group_counts.get(str(group), group_counts.get(group, 0)) >= self.trisomy_count 
                    for group in trisomy_groups
                )
                
                if not has_trisomy:
                    validation_result["status"] = "VALIDATED"
                    validation_result["message"] = "Normal prediction confirmed: No trisomy groups detected with 3+ chromosomes."
                    validation_result["validation_rule"] = "Normal: No groups 13/18/21 have count >= 3"
                else:
                    # Find which group has trisomy
                    problematic_groups = [
                        f"group {group} = {group_counts.get(str(group), group_counts.get(group, 0))}"
                        for group in trisomy_groups
                        if group_counts.get(str(group), group_counts.get(group, 0)) >= self.trisomy_count
                    ]
                    validation_result["message"] = f"Normal prediction inconclusive: {', '.join(problematic_groups)} detected."
                    validation_result["validation_rule"] = "Normal: All groups 13/18/21 must have count < 3"
            
            elif prediction in self.trisomy_group:
                # For trisomy prediction, check if corresponding group has count = 3
                target_group = self.trisomy_group[prediction]
                # Handle both string and integer keys in group_counts
                detected_count = group_counts.get(str(target_group), group_counts.get(target_group, 0))
                
                validation_result["target_group"] = target_group
                validation_result["detected_count"] = detected_count
                validation_result["expected_count"] = self.trisomy_count
                
                if detected_count == self.trisomy_count:
                    validation_result["status"] = "VALIDATED"
                    validation_result["message"] = f"Prediction {prediction} confirmed because chromosome group {target_group} appears {detected_count} times."
                    validation_result["validation_rule"] = f"{prediction}: Group {target_group} count = {self.trisomy_count}"
                    print(f"VALIDATION SUCCESS: {prediction} confirmed - Group {target_group} count = {detected_count}")
                else:
                    validation_result["status"] = "INCONCLUSIVE"
                    validation_result["message"] = f"Prediction {prediction} not confirmed: chromosome group {target_group} appears {detected_count} times (expected {self.trisomy_count})."
                    validation_result["validation_rule"] = f"{prediction}: Group {target_group} count must equal {self.trisomy_count}"
                    print(f"VALIDATION INCONCLUSIVE: {prediction} - Group {target_group} count = {detected_count} (expected {self.trisomy_count})")
            
            else:
                validation_result["message"] = f"Unknown prediction: {prediction}"
                validation_result["validation_rule"] = "Unknown prediction class"
            
            return validation_result
            
        except Exception as e:
            print(f"Error in validation: {e}")
            return {
                "status": "ERROR",
                "message": f"Validation error: {str(e)}",
                "target_group": None,
                "detected_count": None,
                "expected_count": None,
                "validation_rule": "Error occurred"
            }
    
    def get_summary_statistics(self, group_counts):
        """Get summary statistics for chromosome counts"""
        try:
            total_chromosomes = sum(group_counts.values())
            important_groups = {13, 18, 21}
            
            important_counts = {
                f"group {group}": group_counts.get(group, 0)
                for group in important_groups
            }
            
            return {
                "total_detected": total_chromosomes,
                "important_groups": important_counts,
                "has_trisomy": any(
                    group_counts.get(group, 0) >= self.trisomy_count
                    for group in important_groups
                )
            }
            
        except Exception as e:
            print(f"Error getting summary statistics: {e}")
            return {
                "total_detected": 0,
                "important_groups": {},
                "has_trisomy": False
            }
    
    def explain_validation_process(self):
        """Return explanation of the validation process"""
        return {
            "process": "Biological validation uses chromosome counting to verify CNN predictions.",
            "rules": [
                "T21 + group 21 count = 3 → VALIDATED",
                "T18 + group 18 count = 3 → VALIDATED", 
                "T13 + group 13 count = 3 → VALIDATED",
                "Normal + no group 13/18/21 has count >= 3 → VALIDATED",
                "Otherwise → INCONCLUSIVE"
            ],
            "note": "Grouping identifies the chromosome group detected by YOLO, while counting calculates how many chromosomes exist in each group."
        }


# Global validation service instance
validation_service = ValidationService()

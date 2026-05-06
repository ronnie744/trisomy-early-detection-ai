// AI Diagnosis Dashboard JavaScript - Multi-Stage Pipeline

document.addEventListener('DOMContentLoaded', function() {
    console.log('Document ready - initializing upload');
    
    let selectedFile = null;
    
    // Get DOM elements
    const uploadZone = document.getElementById('uploadZone');
    const imageInput = document.getElementById('imageInput');
    const imagePreview = document.getElementById('imagePreview');
    const previewImg = document.getElementById('previewImg');
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    console.log('DOM elements found:');
    console.log('uploadZone:', uploadZone);
    console.log('imageInput:', imageInput);
    console.log('imagePreview:', imagePreview);
    console.log('previewImg:', previewImg);
    console.log('analyzeBtn:', analyzeBtn);

    // Upload zone click
    if (uploadZone) {
        uploadZone.addEventListener('click', function() {
            console.log('Upload zone clicked');
            if (imageInput) {
                imageInput.click();
            }
        });
    }

    // File input change
    if (imageInput) {
        imageInput.addEventListener('change', function(e) {
            console.log('File input changed');
            console.log('Files:', e.target.files);
            
            if (e.target.files && e.target.files.length > 0) {
                selectedFile = e.target.files[0];
                console.log('Selected file:', selectedFile.name);
                
                // Show preview
                const reader = new FileReader();
                reader.onload = function(event) {
                    if (previewImg) {
                        previewImg.src = event.target.result;
                    }
                    if (uploadZone) {
                        uploadZone.style.display = 'none';
                    }
                    if (imagePreview) {
                        imagePreview.style.display = 'block';
                    }
                };
                reader.readAsDataURL(selectedFile);
                
                // Enable analyze button
                if (analyzeBtn) {
                    analyzeBtn.disabled = false;
                }
            }
        });
    }

    // Analyze button click
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', function(e) {
            e.preventDefault();
            console.log('Analyze button clicked');
            
            if (!selectedFile) {
                alert('Please select an image first');
                return;
            }
            
            console.log('Starting analysis with file:', selectedFile.name);
            
            // Show loading
            analyzeBtn.textContent = '🔄 Analyzing...';
            analyzeBtn.disabled = true;
            
            // Create form data
            const formData = new FormData();
            formData.append('image', selectedFile);
            
            // Send AJAX request
            fetch('/ai_diagnosis/api/analyze/', {
                method: 'POST',
                body: formData,
                headers: {
                    'X-CSRFToken': getCookie('csrftoken')
                }
            })
            .then(response => response.json())
            .then(data => {
                console.log('FULL RESPONSE JSON:', JSON.stringify(data, null, 2));
                console.log('FINAL RESPONSE:', JSON.stringify(data, null, 2));
                
                // Show results section
                document.getElementById('resultsSection').style.display = 'block';
                
                // Display final diagnosis with proper AI decision logic
                displayFinalDiagnosis(data);
                
                // Display biological validation
                displayBiologicalValidation(data);
                
                // Display YOLO image
                console.log('YOLO data available:', !!data.yolo, data.yolo?.image_url);
                if (data.yolo && data.yolo.image_url) {
                    const yoloContainer = document.getElementById('yoloImageContainer');
                    if (yoloContainer) {
                        yoloContainer.innerHTML = `
                            <img src="${data.yolo.image_url}" class="img-fluid rounded" alt="YOLO Detection" style="max-height: 400px; object-fit: contain;">
                            <div class="mt-3 text-center">
                                <small class="text-muted">Chromosome detection: ${data.yolo.num_detected || 0} chromosomes found</small>
                            </div>
                        `;
                    }
                } else {
                    // Show YOLO unavailable message
                    const yoloContainer = document.getElementById('yoloImageContainer');
                    if (yoloContainer) {
                        yoloContainer.innerHTML = '<p class="text-muted text-center">YOLO detection unavailable</p>';
                    }
                }
                
                // Display heatmap
                console.log('XAI data available:', !!data.xai, data.xai?.heatmap_url);
                if (data.xai && data.xai.heatmap_url) {
                    const heatmapContainer = document.getElementById('heatmapContainer');
                    if (heatmapContainer) {
                        heatmapContainer.innerHTML = `
                            <img src="${data.xai.heatmap_url}" class="img-fluid rounded" alt="Grad-CAM Heatmap" style="max-height: 400px; object-fit: contain;">
                            <div class="mt-3 text-center">
                                <small class="text-muted">Highlighted regions influenced CNN prediction</small>
                            </div>
                        `;
                    }
                } else {
                    // Hide Grad-CAM section completely
                    const heatmapContainer = document.getElementById('heatmapContainer');
                    if (heatmapContainer) {
                        heatmapContainer.style.display = 'none';
                    }
                }
                
                // Display chromosome counting chart
                if (data.counts) {
                    displayChromosomeChart(data);
                } else {
                    // Hide chart section if no data
                    const chartContainer = document.getElementById('countsChart');
                    if (chartContainer) {
                        chartContainer.style.display = 'none';
                    }
                }
                
                // Hide loading spinner
                analyzeBtn.textContent = '🚀 Start AI Analysis';
                analyzeBtn.disabled = false;
            })
            .catch(error => {
                console.error('Analysis error:', error);
                alert('Analysis failed: ' + error.message);
            })
            .finally(() => {
                // Reset button
                analyzeBtn.textContent = '🚀 Start AI Analysis';
                analyzeBtn.disabled = false;
            });
        });
    }
});

// Display final diagnosis with proper AI decision logic
function displayFinalDiagnosis(data) {
    const cnnSuggestion = data.cnn_suggestion || 'Unknown';
    const confidence = data.confidence || 0;
    const validation = data.validation || {};
    const counts = data.counts || {};
    const finalDiagnosis = data.final_diagnosis || 'INCONCLUSIVE';
    
    // Determine diagnosis class based on final diagnosis
    let diagnosisClass = '';
    if (finalDiagnosis.includes('CONFIRMED')) {
        diagnosisClass = 'confirmed';
    } else if (finalDiagnosis.includes('NORMAL')) {
        diagnosisClass = 'normal';
    } else {
        diagnosisClass = 'inconclusive';
    }
    
    let finalDiagnosisText = '';
    
    // Smart AI decision logic: CNN + Chromosome Counting + Biological Validation
    const isTrisomy13 = cnnSuggestion === 'T13' && (counts['13'] === 3);
    const isTrisomy18 = cnnSuggestion === 'T18' && (counts['18'] === 3);
    const isTrisomy21 = cnnSuggestion === 'T21' && (counts['21'] === 3);
    const isLikelyNormal = cnnSuggestion === 'Normal' && 
                           (counts['13'] <= 2) && 
                           (counts['18'] <= 2) && 
                           (counts['21'] <= 2);
    
    if (isTrisomy13) {
        finalDiagnosisText = 'Biologically Confirmed Trisomy 13';
        diagnosisClass = 'status-confirmed';
    } else if (isTrisomy18) {
        finalDiagnosisText = 'Biologically Confirmed Trisomy 18';
        diagnosisClass = 'status-confirmed';
    } else if (isTrisomy21) {
        finalDiagnosisText = 'Biologically Confirmed Trisomy 21';
        diagnosisClass = 'status-confirmed';
    } else if (isLikelyNormal) {
        finalDiagnosisText = 'Biologically Confirmed Normal';
        diagnosisClass = 'status-confirmed';
    } else {
        finalDiagnosisText = 'Biological Validation Inconclusive';
        diagnosisClass = 'status-inconclusive';
    }
    
    // Low confidence override
    if (confidence < 0.50 && !isTrisomy13 && !isTrisomy18 && !isTrisomy21) {
        finalDiagnosisText = 'Biological Validation Inconclusive';
        diagnosisClass = 'status-inconclusive';
    }
    
    // Update final diagnosis
    const predictionValue = document.getElementById('predictionValue');
    if (predictionValue) {
        predictionValue.textContent = finalDiagnosis;
        predictionValue.className = 'diagnosis-result ' + diagnosisClass;
    }
    
    // Update detailed information
    const predictionText = document.getElementById('predictionText');
    if (predictionText) {
        let confidenceText = cnnSuggestion;
        if (confidence < 0.50) {
            confidenceText += ' (Low confidence)';
        }
        predictionText.textContent = confidenceText;
    }
    
    const confidenceValue = document.getElementById('confidenceValue');
    if (confidenceValue) {
        const confidencePercent = (confidence * 100).toFixed(1);
        let confidenceDisplay = confidencePercent + '%';
        if (confidence < 0.50) {
            confidenceDisplay += ' (Low confidence)';
        }
        confidenceValue.textContent = confidenceDisplay;
    }
    
    // Update validation status in details
    const validationStatusEl = document.getElementById('validationStatus');
    if (validationStatusEl) {
        validationStatusEl.textContent = validation.status;
        validationStatusEl.className = 'detail-value ' + (validation.status === 'VALIDATED' ? 'status-confirmed' : 'status-inconclusive');
    }
}

// Display biological validation details
function displayBiologicalValidation(data) {
    const validation = data.validation || {};
    const counts = data.counts || {};
    const validationStatus = validation.status || 'UNKNOWN';
    
    console.log('Validation status:', validationStatus);
    console.log('Validation target_group:', validation.target_group);
    console.log('Validation detected_count:', validation.detected_count);
    console.log('Validation full object:', validation);
    console.log('Type of validationStatus:', typeof validationStatus);
    console.log('ValidationStatus string:', String(validationStatus));
    
    let validationHTML = '';
    
    if (validation && validation.status === "VALIDATED") {
        validationHTML = `
            <div class="validation-success">
                <div class="validation-check">✅</div>
                <div class="validation-details">
                    <h3 class="validation-title">Biological Validation Confirmed</h3>
                    <div class="validation-rules">
                        <div class="rule-item">
                            <span class="rule-check">✔</span>
                            <span class="rule-text">Group ${validation.target_group} chromosome count = ${validation.detected_count}</span>
                        </div>
                        <div class="rule-item">
                            <span class="rule-check">✔</span>
                            <span class="rule-text">Matches ${validation.validation_rule}</span>
                        </div>
                    </div>
                    <div class="validation-summary">
                        <strong>FINAL STATUS:</strong> Biologically Confirmed
                    </div>
                </div>
            </div>
        `;
    } else {
        validationHTML = `
            <div class="validation-inconclusive">
                <div class="validation-check">⚠️</div>
                <div class="validation-details">
                    <h3 class="validation-title">Biological Validation Not Confirmed</h3>
                    <div class="validation-rules">
                        <div class="rule-item">
                            <span class="rule-check">❌</span>
                            <span class="rule-text">Group ${validation.target_group} chromosome count = ${validation.detected_count}</span>
                        </div>
                        <div class="rule-item">
                            <span class="rule-check">❌</span>
                            <span class="rule-text">Expected: ${validation.validation_rule}</span>
                        </div>
                    </div>
                    <div class="validation-summary">
                        <strong>FINAL STATUS:</strong> Biologically Inconclusive
                    </div>
                </div>
            </div>
        `;
    }
    
    const validationContent = document.getElementById('biologicalValidationContent');
    if (validationContent) {
        validationContent.innerHTML = validationHTML;
    }
    
    // Update validation status in details
    const validationMessage = document.getElementById('validationMessage');
    if (validationMessage) {
        validationMessage.textContent = validation.message || validationStatus;
    }
    
    const validationStatusEl = document.getElementById('validationStatus');
    if (validationStatusEl) {
        validationStatusEl.textContent = validationStatus;
        validationStatusEl.className = 'detail-value ' + (validationStatus === 'VALIDATED' ? 'status-confirmed' : 'status-inconclusive');
    }
}

// Display chromosome counting chart
function displayChromosomeChart(data) {
    const counts = data.counts || {};
    const validation = data.validation || {};
    
    // Prepare data for chart
    const groups = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', 'X', 'Y'];
    const chartData = groups.map(group => ({
        group: group,
        count: counts[group] || 0,
        isTrisomy: validation.target_group == parseInt(group) && validation.status === 'VALIDATED'
    }));
    
    // Get chart context
    const ctx = document.getElementById('countsChart');
    if (!ctx) return;
    
    // Destroy existing chart if it exists
    if (window.chromosomeChart) {
        window.chromosomeChart.destroy();
    }
    
    // Create new chart
    window.chromosomeChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: chartData.map(d => `Group ${d.group}`),
            datasets: [{
                label: 'Chromosome Count',
                data: chartData.map(d => d.count),
                backgroundColor: chartData.map(d => d.isTrisomy ? '#e74c3c' : '#95a5a6'),
                borderColor: chartData.map(d => d.isTrisomy ? '#c0392b' : '#7f8c8d'),
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                title: {
                    display: true,
                    text: 'Chromosome Count per Group',
                    font: {
                        size: 16,
                        weight: 'bold'
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 5,
                    ticks: {
                        stepSize: 1
                    }
                }
            }
        }
    });
    
    // Add explanation
    const explanationHTML = `
        <div class="counting-explanation">
            <div class="explanation-text">
                <strong>Chromosome Count Analysis:</strong> Each chromosome group should normally appear 2 times. 
                ${validation.target_group ? `Group ${validation.target_group} appears ${validation.detected_count} times.` : ''}
            </div>
        </div>
    `;
    
    const explanationContainer = document.getElementById('countingExplanation');
    if (explanationContainer) {
        explanationContainer.innerHTML = explanationHTML;
    }
}

// Helper function to get CSRF token
function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
        const cookies = document.cookie.split(';');
        for (let i = 0; i < cookies.length; i++) {
            const cookie = cookies[i].trim();
            if (cookie.substring(0, name.length + 1) === (name + '=')) {
                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                break;
            }
        }
    }
    return cookieValue;
}

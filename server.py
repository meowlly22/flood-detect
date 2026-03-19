import os
import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Response, status
from fastapi.responses import HTMLResponse

app = FastAPI(title="Flood Detection Inference API")

# Initialize model variable
model = None
model_path = os.environ.get("MODEL_PATH", "my_model")

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(model_path):
        print(f"Warning: Model path '{model_path}' does not exist. Inference will not work.")
    else:
        print(f"Loading model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully.")

@app.get("/", response_class=HTMLResponse)
async def main():
    content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Satellite Flood Detection</title>
    <style>
        :root {
            --primary: #00c17a;
            --primary-light: #e6f9f2;
            --text-main: #1f2937;
            --text-muted: #6b7280;
            --border: #e5e7eb;
            --bg-body: #f3f4f6;
        }
        body { 
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
            background-color: var(--bg-body); 
            color: var(--text-main);
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            padding: 20px;
            box-sizing: border-box;
        }
        .container {
            background: white;
            width: 100%;
            max-width: 500px;
            border-radius: 16px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.05);
            padding: 32px;
            box-sizing: border-box;
        }
        .header {
            display: flex;
            align-items: center;
            margin-bottom: 24px;
        }
        .header-icon {
            background: var(--bg-body);
            width: 40px;
            height: 40px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-right: 16px;
            font-size: 20px;
        }
        h1 { 
            font-size: 1.25rem; 
            margin: 0 0 4px 0;
            font-weight: 600;
        }
        p {
            margin: 0;
            color: var(--text-muted);
            font-size: 0.875rem;
        }
        .dropzone {
            border: 2px dashed #a7f3d0;
            border-radius: 12px;
            padding: 40px 20px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
            background-color: #f8fafc;
            margin-bottom: 24px;
        }
        .dropzone:hover, .dropzone.dragover {
            background-color: var(--primary-light);
            border-color: var(--primary);
        }
        .dropzone input[type=file] {
            position: absolute;
            inset: 0;
            opacity: 0;
            cursor: pointer;
            width: 100%;
            height: 100%;
        }
        .file-icon {
            font-size: 32px;
            margin-bottom: 12px;
        }
        .btn-submit {
            background-color: var(--primary);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.875rem;
            cursor: pointer;
            width: 100%;
            transition: background 0.2s;
        }
        .btn-submit:hover:not(:disabled) {
            background-color: #00a66a;
        }
        .btn-submit:disabled {
            background-color: #9ca3af;
            cursor: not-allowed;
            opacity: 0.7;
        }
        
        /* Progress Status */
        .status-container {
            display: none;
            background: var(--bg-body);
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 24px;
            position: relative;
        }
        .status-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.875rem;
            margin-bottom: 12px;
            font-weight: 500;
        }
        .status-header span.filename {
            color: var(--text-main);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 70%;
        }
        .status-header span.percent {
            color: var(--text-muted);
        }
        .progress-track {
            height: 8px;
            background: #e5e7eb;
            border-radius: 4px;
            overflow: hidden;
        }
        .progress-bar {
            height: 100%;
            width: 0%;
            background: var(--primary);
            border-radius: 4px;
            transition: width 0.3s ease;
        }
        .status-text {
            font-size: 0.75rem;
            color: var(--text-muted);
            margin-top: 8px;
            font-style: italic;
        }

        /* Result Container */
        .result-container {
            display: none;
            margin-top: 24px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            animation: fadeIn 0.5s ease;
        }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        
        .result-container.flood {
            background-color: #fef2f2;
            border: 1px solid #fecaca;
        }
        .result-container.no-flood {
            background-color: #f0fdf4;
            border: 1px solid #bbf7d0;
        }
        .result-icon {
            font-size: 40px;
            margin-bottom: 12px;
        }
        .result-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin: 0 0 8px 0;
        }
        .result-container.flood .result-title { color: #b91c1c; }
        .result-container.no-flood .result-title { color: #15803d; }
        .prob-bar-container {
            height: 6px;
            background: rgba(0,0,0,0.05);
            border-radius: 3px;
            margin: 12px 0 4px 0;
            overflow: hidden;
        }
        .prob-bar {
            height: 100%;
            border-radius: 3px;
        }
        .result-container.flood .prob-bar { background: #ef4444; }
        .result-container.no-flood .prob-bar { background: #22c55e; }
        .prob-text {
            font-size: 0.75rem;
            color: var(--text-muted);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-icon">📡</div>
            <div>
                <h1>Analyze Satellite Image</h1>
                <p>Upload TIFF/Image files to check for flooding.</p>
            </div>
        </div>
        
        <form id="uploadForm">
            <div class="dropzone" id="dropzone">
                <div class="file-icon">📄</div>
                <div style="font-weight: 500; margin-bottom: 4px;">Drag image here to analyze.</div>
                <div style="font-size: 0.75rem; color: var(--text-muted);">or click to browse local files</div>
                <input type="file" id="fileInput" name="image" accept="image/*,.tif,.tiff" required>
            </div>
            
            <div class="status-container" id="statusContainer">
                <div class="status-header">
                    <span class="filename" id="statusFilename">File.tif</span>
                    <span class="percent" id="statusPercent">0%</span>
                </div>
                <div class="progress-track">
                    <div class="progress-bar" id="progressBar"></div>
                </div>
                <div class="status-text" id="statusText">Uploading...</div>
            </div>

            <button type="submit" class="btn-submit" id="submitBtn" disabled>Analyze Image</button>
        </form>

        <div class="result-container" id="resultContainer">
            <div class="result-icon" id="resultIcon">🌊</div>
            <h2 class="result-title" id="resultTitle">FLOOD DETECTED</h2>
            <div class="prob-bar-container">
                <div class="prob-bar" id="resultBar" style="width: 0%"></div>
            </div>
            <div class="prob-text" id="resultProbText">Confidence: 0%</div>
        </div>
    </div>

    <script>
        const fileInput = document.getElementById('fileInput');
        const submitBtn = document.getElementById('submitBtn');
        const dropzone = document.getElementById('dropzone');
        
        const statusContainer = document.getElementById('statusContainer');
        const statusFilename = document.getElementById('statusFilename');
        const progressBar = document.getElementById('progressBar');
        const statusPercent = document.getElementById('statusPercent');
        const statusText = document.getElementById('statusText');
        
        const resultContainer = document.getElementById('resultContainer');
        const resultIcon = document.getElementById('resultIcon');
        const resultTitle = document.getElementById('resultTitle');
        const resultBar = document.getElementById('resultBar');
        const resultProbText = document.getElementById('resultProbText');

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                submitBtn.disabled = false;
                statusFilename.textContent = e.target.files[0].name;
                dropzone.style.borderColor = 'var(--primary)';
                dropzone.style.backgroundColor = 'var(--primary-light)';
                dropzone.querySelector('div:nth-child(2)').textContent = 'Selected: ' + e.target.files[0].name;
                resultContainer.style.display = 'none';
                statusContainer.style.display = 'none';
            } else {
                submitBtn.disabled = true;
                dropzone.style.borderColor = '#a7f3d0';
                dropzone.style.backgroundColor = '#f8fafc';
                dropzone.querySelector('div:nth-child(2)').textContent = 'Drag image here to analyze.';
            }
        });

        // Drag events
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, preventDefaults, false)
        });
        function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }
        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.add('dragover'), false)
        });
        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.remove('dragover'), false)
        });

        const steps = [
            { p: 15, text: "Uploading secure payload..." },
            { p: 35, text: "Extracting geospatial tensors..." },
            { p: 60, text: "Splitting RGB/NIR layers..." },
            { p: 80, text: "Analyzing semantic features..." },
            { p: 95, text: "Computing model probabilities..." },
            { p: 100, text: "Finalizing results..." }
        ];

        document.getElementById('uploadForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            if (!fileInput.files.length) return;

            // UI Reset & Setup
            submitBtn.disabled = true;
            dropzone.style.display = 'none';
            statusContainer.style.display = 'block';
            resultContainer.style.display = 'none';
            progressBar.style.width = '0%';
            statusPercent.textContent = '0%';
            statusText.textContent = 'Initializing...';
            
            const formData = new FormData();
            formData.append('image', fileInput.files[0]);

            // Start API Request
            const fetchPromise = fetch('/infer', { method: 'POST', body: formData }).then(r => r.json());

            // Fake Animation Timeline
            let currentStep = 0;
            const animationPromise = new Promise(resolve => {
                const interval = setInterval(() => {
                    if (currentStep >= steps.length) {
                        clearInterval(interval);
                        resolve();
                        return;
                    }
                    const step = steps[currentStep];
                    progressBar.style.width = step.p + '%';
                    statusPercent.textContent = step.p + '%';
                    statusText.textContent = step.text;
                    currentStep++;
                }, 600); // 600ms per step = ~3.6 seconds fake delay
            });

            try {
                // Wait for BOTH the actual inference and the fake animation to finish
                const [data] = await Promise.all([fetchPromise, animationPromise]);
                
                statusContainer.style.display = 'none';
                dropzone.style.display = 'block'; // bring back dropzone for next time
                fileInput.value = ''; // reset
                submitBtn.disabled = true;
                dropzone.querySelector('div:nth-child(2)').textContent = 'Drag image here to analyze.';
                dropzone.style.borderColor = '#a7f3d0';
                dropzone.style.backgroundColor = '#f8fafc';

                resultContainer.style.display = 'block';
                if (data.prediction === 'FLOOD DETECTED') {
                    resultContainer.className = 'result-container flood';
                    resultIcon.textContent = '🌊';
                    resultTitle.textContent = 'FLOOD DETECTED';
                    const prob = (data.flood_probability * 100).toFixed(1);
                    resultBar.style.width = prob + '%';
                    resultProbText.textContent = `Confidence: ${prob}%`;
                } else if (data.prediction === 'NO FLOOD') {
                    resultContainer.className = 'result-container no-flood';
                    resultIcon.textContent = '✅';
                    resultTitle.textContent = 'NO FLOOD';
                    const prob = (data.no_flood_probability * 100).toFixed(1);
                    resultBar.style.width = prob + '%';
                    resultProbText.textContent = `Confidence: ${prob}%`;
                } else {
                    throw new Error(data.error || 'Unknown error');
                }
            } catch (err) {
                statusContainer.style.display = 'none';
                dropzone.style.display = 'block';
                resultContainer.style.display = 'block';
                resultContainer.className = 'result-container flood'; // using red style for error
                resultIcon.textContent = '⚠️';
                resultTitle.textContent = 'ERROR';
                resultBar.style.width = '0%';
                resultProbText.textContent = err.message || 'Failed to connect to server';
                submitBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
    """
    return HTMLResponse(content=content)

@app.post("/infer")
async def infer(response: Response, image: UploadFile = File(...)):
    global model
    if model is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"error": "Model is not loaded. Please ensure the model file is available at the correct path."}
    
    try:
        # Read the uploaded image file
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            response.status_code = status.HTTP_400_BAD_REQUEST
            return {"error": "Invalid image file provided."}

        # Resize to match the model input shape (1, 512, 512, 3)
        if img.shape != (512, 512, 3):
            img = cv2.resize(img, (512, 512))

        # Add batch dimension and convert to float32
        input_tensor = np.expand_dims(img, axis=0).astype('float32')

        # Run inference
        predictions = model.predict(input_tensor)
        
        no_flood_prob = float(predictions[0][0])
        flood_prob = float(predictions[0][1])
        
        result_class = "FLOOD DETECTED" if flood_prob > 0.5 else "NO FLOOD"

        return {
            "prediction": result_class,
            "flood_probability": flood_prob,
            "no_flood_probability": no_flood_prob
        }
    except Exception as e:
        response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

document.addEventListener("DOMContentLoaded", () => {
    const video = document.getElementById("webcam");
    const captureCanvas = document.getElementById("capture-canvas");
    const ctx = captureCanvas.getContext("2d", { willReadFrequently: true });

    const statusText = document.getElementById("status-text");
    const predictedChar = document.getElementById("predicted-char");
    const confidenceVal = document.getElementById("confidence-val");
    const confidenceBar = document.getElementById("confidence-bar");
    const sequenceText = document.getElementById("sequence-text");
    const roiBox = document.querySelector(".roi-box");

    let isPredicting = false;
    let sequence = "";

    // Config
    const CONFIDENCE_THRESHOLD = 0.6;
    const PREDICTION_INTERVAL_MS = 250;

    // Logic state
    let lastResult = "";
    let consecutiveCount = 0;
    let lastAppendedChar = "";
    let lastAppendTime = 0;

    // Start Webcam
    async function initWebcam() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 1280, height: 720, facingMode: "user" }
            });
            video.srcObject = stream;

            // Wait for video to be ready
            video.onloadedmetadata = () => {
                captureCanvas.width = video.videoWidth;
                captureCanvas.height = video.videoHeight;
                // Start prediction loop
                setInterval(captureAndPredict, PREDICTION_INTERVAL_MS);
            };
        } catch (err) {
            console.error("Error accessing webcam: ", err);
            statusText.textContent = "CAMERA ERROR";
            statusText.style.color = "var(--warning)";
        }
    }

    async function captureAndPredict() {
        if (isPredicting || video.readyState !== 4) return;
        isPredicting = true;

        try {
            // Draw current video frame to canvas
            ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

            // Calculate ROI (Matching Python: 250x250 at 50,50)
            // Wait, we can just send the cropped ROI or the full image. 
            // Our backend expects the full image and crops it?
            // Actually, in python `roi = frame[y1:y2, x1:x2]`. 
            // In our python backend, I forgot to crop!
            // Wait, let me just crop it here in JS before sending.

            // ROI specs from python: x=50, y=50, size=250.
            // But browser video scaling might differ.
            // Let's grab the ROI specifically from the video dimensions.
            const roiSize = 350; // slightly larger for web
            const roiX = (captureCanvas.width / 2) - (roiSize / 2);
            const roiY = (captureCanvas.height / 2) - (roiSize / 2);

            // Create a temporary canvas for the cropped ROI
            const tempCanvas = document.createElement("canvas");
            tempCanvas.width = roiSize;
            tempCanvas.height = roiSize;
            const tempCtx = tempCanvas.getContext("2d");
            tempCtx.drawImage(
                captureCanvas,
                roiX, roiY, roiSize, roiSize,
                0, 0, roiSize, roiSize
            );

            const imageData = tempCanvas.toDataURL("image/jpeg", 0.8);

            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: imageData })
            });

            if (!response.ok) {
                if (response.status === 503) {
                    statusText.textContent = "MODEL TRAINING...";
                    statusText.style.color = "var(--warning)";
                }
                throw new Error("API Error");
            }

            const data = await response.json();
            handlePrediction(data.label, data.confidence);

            statusText.textContent = "SYSTEM ACTIVE";
            statusText.style.color = "var(--success)";

        } catch (err) {
            // Silently fail, could be model not ready
        } finally {
            isPredicting = false;
        }
    }

    function handlePrediction(label, confidence) {
        if (!label) return;

        // Update UI
        if (confidence >= CONFIDENCE_THRESHOLD) {
            predictedChar.textContent = label;
            confidenceVal.textContent = Math.round(confidence * 100) + "%";
            confidenceBar.style.width = (confidence * 100) + "%";
            roiBox.classList.add("active");

            // Animate char pop
            predictedChar.classList.remove("pop");
            void predictedChar.offsetWidth; // trigger reflow
            predictedChar.classList.add("pop");

            // Change color based on confidence
            if (confidence > 0.8) {
                confidenceBar.style.background = "linear-gradient(90deg, #10b981, #34d399)";
            } else {
                confidenceBar.style.background = "linear-gradient(90deg, #f59e0b, #fbbf24)";
            }
        } else {
            predictedChar.textContent = "-";
            confidenceVal.textContent = "0%";
            confidenceBar.style.width = "0%";
            roiBox.classList.remove("active");
        }

        // Logic for Sequence (similar to Python script)
        if (label === lastResult) {
            consecutiveCount++;
        } else {
            consecutiveCount = 0;
        }

        if (consecutiveCount >= 2 && confidence >= CONFIDENCE_THRESHOLD) {
            const now = Date.now();
            if (label !== lastAppendedChar || (now - lastAppendTime > 2000)) {
                sequence += label;
                sequenceText.textContent = sequence;
                lastAppendedChar = label;
                lastAppendTime = now;
            }
            consecutiveCount = 0;
        }

        lastResult = label;
    }

    // Clear Button
    document.getElementById("btn-clear").addEventListener("click", () => {
        sequence = "";
        sequenceText.textContent = "";
        lastAppendedChar = "";
    });

    initWebcam();
});

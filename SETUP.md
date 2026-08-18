# Setup Guide for Sign Language Alphabet Recognizer

This guide will help you set up and run the Sign Language Alphabet Recognizer for your demo.

## Prerequisites

1. Python 3.7 or higher
2. Webcam (for live demo)
3. Virtual environment (recommended)

## Step 1: Install Dependencies

If you're using a virtual environment (recommended):

```powershell
# Create virtual environment (if not already created)
python -m venv venv

# Activate virtual environment on Windows PowerShell:
.\venv\Scripts\activate

# Install dependencies:
pip install -r requirements.txt
```

## Step 2: Train the Model

To train the high-accuracy TensorFlow 2.x vision model on all 36 classes (0-9, A-Z):

```powershell
python train.py --image_dir dataset --epochs 8 --fine_tune_epochs 3 --img_size 224
```

**Note**:
- In Windows PowerShell, multi-line continuation uses backtick (`` ` ``), not backslash (`\`). Running a single-line command as shown above is recommended.
- The training process uses MobileNetV2 transfer learning at 224x224 resolution.
- Model files are automatically saved to `logs/sign_language_model.keras` and `logs/output_labels.txt`.

## Step 3: Verify Installation

Check if the trained model files exist:

```powershell
Test-Path logs\sign_language_model.keras
Test-Path logs\output_labels.txt
```

Both should return `True`.

## Step 4: Test with an Image

Test classification on a single image file:

```powershell
python classify.py dataset/A/A1.jpg
```

## Step 5: Run Live Web UI Demo

Run the web application demo:

```powershell
.\RUN_WEB_DEMO.bat
```

Or manually via:

```powershell
python app.py
```

**Usage tips**:
- Open `http://127.0.0.1:5000` in your browser
- Allow camera permissions
- Position your hand inside the target box
- Hold the sign position steady to register it
- The recognized character will appear in the Live Prediction panel

## Troubleshooting

### Issue: "Missing expression after unary operator '--'" in PowerShell
**Solution**: In Windows PowerShell, do not copy multi-line bash commands containing backslashes (`\`). Use a single-line command instead:
```powershell
python train.py --image_dir dataset --epochs 8 --img_size 224
```

### Issue: "No module named 'tensorflow'"
**Solution**: Make sure you've activated your virtual environment and installed requirements:
```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: logs/sign_language_model.keras"
**Solution**: The model hasn't been trained yet. Run the training script (Step 2).

### Quick Demo Checklist

Before your demo, make sure:
- [ ] Dependencies are installed
- [ ] Model is trained (`logs/sign_language_model.keras` exists)
- [ ] Labels file exists (`logs/output_labels.txt` exists)
- [ ] Webcam is working
- [ ] You've tested with `python classify.py dataset/A/A1.jpg`

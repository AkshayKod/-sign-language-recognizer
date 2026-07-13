# Setup Guide for Sign Language Alphabet Recognizer

This guide will help you set up and run the Sign Language Alphabet Recognizer for your demo.

## Prerequisites

1. Python 3.7 or higher
2. Webcam (for live demo)
3. Virtual environment (recommended)

## Step 1: Install Dependencies

If you're using a virtual environment (recommended):

```bash
# Create virtual environment (if not already created)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Train the Model

**IMPORTANT**: The model needs to be trained before you can run the demo. This may take 2-3 hours depending on your system.

Run the training script:

```bash
python train.py \
  --bottleneck_dir=logs/bottlenecks \
  --how_many_training_steps=2000 \
  --model_dir=inception \
  --summaries_dir=logs/training_summaries/basic \
  --output_graph=logs/output_graph.pb \
  --output_labels=logs/output_labels.txt \
  --image_dir=./dataset
```

**Note**: The script will:
- Download the Inception v3 model (if not already present)
- Process all images in the dataset
- Train the model (this takes the most time)
- Save the trained model to `logs/output_graph.pb` and labels to `logs/output_labels.txt`

**For a quicker demo**, you can reduce training steps:
```bash
python train.py --how_many_training_steps=500 --output_graph=logs/output_graph.pb --output_labels=logs/output_labels.txt --image_dir=./dataset
```

The output files will be saved directly to the locations expected by the classification scripts, so no copying is needed.

## Step 3: Verify Installation

Check if the model files exist:
```bash
# On Windows PowerShell:
Test-Path logs\output_graph.pb
Test-Path logs\output_labels.txt

# On Linux/Mac:
test -f logs/output_graph.pb && echo "Model exists" || echo "Model missing"
test -f logs/output_labels.txt && echo "Labels exist" || echo "Labels missing"
```

Both should return `True` or show that files exist.

## Step 4: Test with an Image

Test the classification on a single image:

```bash
python classify.py path/to/test_image.jpg
```

Replace `path/to/test_image.jpg` with an actual image path from your dataset.

## Step 5: Run Live Webcam Demo

Run the webcam demo:

```bash
python classify_webcam.py
```

**Usage tips**:
- Position your hand inside the blue rectangle
- Hold the sign for a moment to register it
- The recognized letter will appear below the rectangle
- Letters will be added to the sequence window
- Press ESC to exit

## Troubleshooting

### Issue: "No module named 'tensorflow'"
**Solution**: Make sure you've activated your virtual environment and installed requirements:
```bash
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: logs/output_graph.pb"
**Solution**: The model hasn't been trained yet. Run the training script (Step 2).

### Issue: Webcam not working
**Solution**: 
- Make sure your webcam is connected and not being used by another application
- Try changing the camera index in `classify_webcam.py` (line 52): `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`

### Issue: Training is too slow
**Solution**: 
- Reduce `--how_many_training_steps` (e.g., use 500 instead of 2000)
- Use a smaller dataset for testing
- Ensure you have a GPU if available (TensorFlow will use it automatically)

### Issue: TensorFlow compatibility errors
**Solution**: Make sure you're using TensorFlow 2.10.0 as specified in requirements.txt, and the code uses compatibility mode.

## Quick Demo Checklist

Before your demo, make sure:
- [ ] Dependencies are installed
- [ ] Model is trained (`logs/output_graph.pb` exists)
- [ ] Labels file exists (`logs/output_labels.txt` exists)
- [ ] Webcam is working
- [ ] You've tested with a sample image
- [ ] You know how to position your hand in the rectangle
- [ ] You know how to exit (ESC key)

Good luck with your demo!


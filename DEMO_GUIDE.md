# Quick Demo Guide

This guide will help you quickly prepare and run your demo for your mentor.

## Before the Demo - Quick Checklist

1. **Install Dependencies** (if not already installed):
   ```bash
   # Activate virtual environment if using one
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   
   pip install -r requirements.txt
   ```

2. **Check Your Setup**:
   ```bash
   python check_setup.py
   ```
   This will tell you what's missing.

3. **Train the Model** (if not already trained):
   ```bash
   python train.py --output_graph=logs/output_graph.pb --output_labels=logs/output_labels.txt --image_dir=./dataset --how_many_training_steps=2000
   ```
   ⚠️ **This takes 2-3 hours!** Plan accordingly.
   
   For a faster test (lower accuracy):
   ```bash
   python train.py --output_graph=logs/output_graph.pb --output_labels=logs/output_labels.txt --image_dir=./dataset --how_many_training_steps=500
   ```

4. **Test the Setup**:
   - Run the setup checker: `python check_setup.py`
   - Test with a sample image: `python classify.py dataset/A/A1.jpg`
   - Test webcam: `python classify_webcam.py`

## During the Demo

### Running the Webcam Demo

1. Run: `python classify_webcam.py`
2. Two windows will open:
   - **Sign Language Recognizer**: Main camera view with blue rectangle
   - **Sequence**: Shows the recognized word/sequence

### Demo Tips

- **Positioning**: Place your hand inside the blue rectangle
- **Timing**: Hold each sign steady for a moment to register it
- **Feedback**: The recognized letter appears below the rectangle with a confidence score
- **Building words**: Letters automatically add to the sequence window
- **Special signs**:
  - "space" sign → adds a space
  - "del" sign → deletes last character
  - "nothing" sign → clears/ignores
- **Exit**: Press ESC key to close

### What to Explain

1. **Project Overview**: Sign language alphabet recognition using transfer learning
2. **Technology Stack**: Python, TensorFlow, OpenCV, Inception v3
3. **How it works**: 
   - Pre-trained Inception v3 model (trained on ImageNet)
   - Transfer learning: retrained top layer on sign language dataset
   - Real-time classification via webcam
4. **Dataset**: Show the dataset structure (29 classes: A-Z, space, del, nothing)
5. **Live Demo**: Demonstrate recognizing letters and building words

## Troubleshooting During Demo

**If webcam doesn't start:**
- Check if camera is being used by another app
- Try closing other apps using the camera
- Check camera permissions

**If recognition is slow/inaccurate:**
- Ensure good lighting
- Make sure hand is clearly visible in the rectangle
- Hold signs steady for 2-3 seconds

**If errors occur:**
- Check that model files exist: `logs/output_graph.pb` and `logs/output_labels.txt`
- Verify dependencies: `python check_setup.py`
- Check Python version (3.7+ required)

## Files Reference

- `classify_webcam.py` - Main demo script (webcam)
- `classify.py` - Test on single images
- `train.py` - Training script
- `check_setup.py` - Setup verification
- `README.md` - Full documentation
- `SETUP.md` - Detailed setup instructions

Good luck with your demo! 🎉


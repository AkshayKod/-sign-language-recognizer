# Sign Language Alphabet Recognizer

This project is a sign language alphabet recognizer using Python, OpenCV and TensorFlow for training a MobileNetV2 model, a lightweight convolutional neural network optimized for mobile and real-time classification.

The framework used for the CNN implementation leverages transfer learning using TensorFlow's Keras API:

## Quick Start for Demo

**⚠️ IMPORTANT: The model must be trained before running the demo!**

1. **Check your setup:**
   ```bash
   python check_setup.py
   ```

2. **If the model isn't trained yet**, train it first:
   ```bash
   python train.py --image_dir dataset --epochs 8
   ```

3. **Run the web demo:**
   ```powershell
   .\RUN_WEB_DEMO.bat
   ```

**Demo Tips:**
- Position your hand inside the blue rectangle on screen
- Hold the sign steady for a moment to register it
- The recognized letter appears below the rectangle
- Letters are added to the sequence window
- Press **ESC** to exit

For detailed setup instructions, see [SETUP.md](SETUP.md)

## Demo Video

You can [find the demo here](https://youtu.be/kBw-xGEIYhY)

[![Demo](http://img.youtube.com/vi/kBw-xGEIYhY/0.jpg)](http://www.youtube.com/watch?v=kBw-xGEIYhY)

## Requirements

This project uses Python 3.7+ and the following packages:
* opencv-python
* tensorflow (2.10.0)
* matplotlib
* numpy
* six

See `requirements.txt` for specific versions.

### Installation

**Using PIP (Recommended):**
```bash
# Create and activate virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Using Docker:**
```bash
docker build -t hands-classifier .
docker run -it hands-classifier bash
```

## Training

To train the model, use the following command:

```bash
python train.py --image_dir dataset --epochs 8
```

**Note:** The model files will be saved to `logs/sign_language_model.keras` and `logs/output_labels.txt`, which are the files expected by the classification scripts.

## Classification

### Test on a Single Image

To test classification on an image file:

```bash
python classify.py path/to/image.jpg
```

This will output predictions with confidence scores.

### Live Web UI Demo

To launch the beautiful Web UI for real-time recognition:

```powershell
.\RUN_WEB_DEMO.bat
```

**Usage:**
- Allow camera permissions in the browser
- Your hand must be inside the glowing target box
- Hold the sign position steady to register it
- The recognized character will appear in the Live Prediction panel
- Characters will be automatically added to the sequence window

## Project Structure

```text
.
├── dataset/              # Training images organized by character (0-9, A-Z)
├── logs/                 # Training outputs and model files
├── app.py                # Flask Backend for Web UI
├── templates/            # HTML structure for Web UI
├── static/               # CSS and JS logic for Web UI
├── train.py              # Training script (MobileNetV2 Transfer Learning)
├── classify.py           # Single image classification script
├── classify_webcam.py    # Legacy real-time webcam script
├── check_setup.py        # Setup verification script
├── SETUP.md              # Detailed setup instructions
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Troubleshooting

- **Model files not found**: Run the training script first (see Training section)
- **Webcam not working**: Make sure your camera is connected and not used by another app
- **Import errors**: Ensure all dependencies are installed: `pip install -r requirements.txt`
- **Training is slow**: Reduce `--how_many_training_steps` for faster training (lower accuracy)

For more troubleshooting help, see [SETUP.md](SETUP.md)

## License

See LICENSE file for details.

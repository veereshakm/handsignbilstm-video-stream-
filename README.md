# Real-Time Hand Sign to Speech Translator

A real-time application that recognizes hand signs from webcam video and converts them to speech. Supports 10-15 simple hand signs/words.

## Features

- Real-time hand sign recognition using MediaPipe and machine learning
- Text-to-speech conversion for recognized signs
- Simple data collection interface for training custom signs
- Easy to add new hand signs

## Installation

1. Install Python 3.8 or higher
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Collect Training Data Manually

**Important:** This project requires you to manually collect your own hand sign data. No pre-trained data is included.

Collect data for each hand sign you want to recognize:

```bash
python collect_data.py
```

Follow the on-screen instructions:
- Choose option 1 to collect data for default words, or option 2 for a custom word
- Enter the word/sign name (e.g., "hello", "yes", "no")
- Press 's' to start recording samples
- Show the hand sign clearly to the camera
- The script will automatically collect samples (default 30, you can change this)
- Press 'q' to finish collecting for that word and move to the next
- Repeat for each word (recommend 20-30 samples per word for better accuracy)

### Step 2: Train the Model

After collecting data for all your signs:

```bash
python train_model.py
```

This will create a `hand_sign_model.pkl` file with the trained classifier.

### Step 3: Run Real-Time Recognition

```bash
python main.py
```

Show hand signs to your webcam. The application will:
- Detect your hand
- Classify the sign
- Display the recognized word
- Speak the word aloud

Press 'q' to quit.

## Supported Words

The default words you can train:
- Hello
- Yes
- No
- Thank you
- Please
- Help
- Stop
- Go
- Good
- Bad
- Love
- Sorry
- OK
- Bye
- More

You can modify these in the `collect_data.py` script or add your own custom signs.

## File Structure

- `collect_data.py` - Data collection script
- `train_model.py` - Model training script
- `main.py` - Main real-time recognition application
- `utils.py` - Utility functions
- `hand_sign_model.pkl` - Trained model (created after training)
- `data/` - Training data directory (created automatically)

## Tips

- Ensure good lighting for better hand detection
- Keep your hand clearly visible in the camera frame
- Collect multiple samples (20-30) for each sign for better accuracy
- Maintain consistent hand positions while training


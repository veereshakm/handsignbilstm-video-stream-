"""
Real-time hand sign to speech translator using BiLSTM
Supports single hand and two hands detection
"""
import cv2
import numpy as np
import pickle
import pyttsx3
import time
import tensorflow as tf
from tensorflow import keras
from utils import HandDetector


class HandSignTranslatorBiLSTM:
    """Real-time hand sign recognition and speech translation using BiLSTM"""
    
    def __init__(self, model_path='hand_sign_model_bilstm.h5', 
                 label_encoder_path='label_encoder_bilstm.pkl',
                 class_names_path='class_names_bilstm.pkl',
                 sequence_length=30):
        # Load model
        try:
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded successfully from '{model_path}'")
            
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            with open(class_names_path, 'rb') as f:
                self.class_names = pickle.load(f)
            
            print(f"Recognizes {len(self.class_names)} words:")
            for i, name in enumerate(self.class_names, 1):
                print(f"  {i}. {name}")
        except FileNotFoundError as e:
            print(f"Error: Model file not found!")
            print(f"Please run 'python train_model_bilstm.py' first to train the model.")
            raise
        
        # Sequence parameters
        self.sequence_length = sequence_length
        self.sequence_buffer = []
        
        # Initialize TTS engine
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)  # Speech rate
        
        # Initialize hand detector (supports up to 2 hands)
        self.detector = HandDetector(max_num_hands=2)
        
        # Recognition state
        self.last_prediction = None
        self.last_prediction_time = 0
        self.prediction_threshold = 2.0  # seconds between predictions
        self.confidence_threshold = 0.5  # minimum confidence for prediction
    
    def add_frame_to_sequence(self, landmarks):
        """Add a frame to the sequence buffer"""
        if len(landmarks) == 126:  # 2 hands * 21 landmarks * 3
            self.sequence_buffer.append(landmarks)
            # Keep only the last sequence_length frames
            if len(self.sequence_buffer) > self.sequence_length:
                self.sequence_buffer.pop(0)
    
    def predict(self):
        """Predict hand sign from current sequence"""
        # Need at least sequence_length frames
        if len(self.sequence_buffer) < self.sequence_length:
            return None, 0.0
        
        # Prepare sequence for prediction
        sequence = np.array(self.sequence_buffer[-self.sequence_length:], dtype=np.float32)
        sequence = sequence.reshape(1, self.sequence_length, 126)  # (1, seq_len, features)
        
        # Get prediction probabilities
        probabilities = self.model.predict(sequence, verbose=0)[0]
        predicted_class_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_class_idx]
        
        if confidence < self.confidence_threshold:
            return None, confidence
        
        predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        return predicted_class, confidence
    
    def speak(self, text):
        """Convert text to speech"""
        # Replace underscores with spaces for better speech
        text = text.replace('_', ' ')
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()
    
    def run(self):
        """Run real-time recognition loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("\n" + "=" * 50)
        print("Real-time Hand Sign Recognition (BiLSTM)")
        print("=" * 50)
        print("Instructions:")
        print("- Show hand sign(s) to the camera (supports 1 or 2 hands)")
        print("- Keep the sign steady for a moment to build sequence")
        print("- Recognized words will be displayed and spoken")
        print("- Press 'q' to quit")
        print("=" * 50 + "\n")
        
        frame_count = 0
        fps_start_time = time.time()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect hands
            frame = self.detector.detect_hands(frame)
            
            # Predict if hand is detected
            prediction = None
            confidence = 0.0
            num_hands = self.detector.num_hands_detected()
            
            if self.detector.has_hand():
                landmarks = self.detector.get_all_landmarks(frame)
                if len(landmarks) == 126:
                    # Add frame to sequence
                    self.add_frame_to_sequence(landmarks)
                    
                    # Predict when we have enough frames
                    prediction, confidence = self.predict()
                    
                    # Update prediction and speak if enough time has passed
                    current_time = time.time()
                    if (prediction and 
                        prediction != self.last_prediction and 
                        (current_time - self.last_prediction_time) > self.prediction_threshold):
                        
                        self.last_prediction = prediction
                        self.last_prediction_time = current_time
                        
                        # Speak the prediction
                        print(f"Recognized: {prediction.replace('_', ' ')} (confidence: {confidence:.2%})")
                        self.speak(prediction)
            else:
                # Reset sequence if no hand detected
                if len(self.sequence_buffer) > 0:
                    self.sequence_buffer = []
            
            # Calculate FPS
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
            
            # Display prediction on frame
            if prediction:
                display_text = prediction.replace('_', ' ').upper()
                confidence_text = f"({confidence:.0%})"
                
                # Background rectangle for text
                text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
                cv2.rectangle(frame, (10, 10), (text_size[0] + 200, 100), (0, 0, 0), -1)
                
                cv2.putText(frame, display_text, (20, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.putText(frame, confidence_text, (20, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                seq_len = len(self.sequence_buffer)
                status_text = f"Building sequence: {seq_len}/{self.sequence_length}"
                cv2.putText(frame, status_text, (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Display hand count
            hands_text = f"Hands detected: {num_hands}"
            cv2.putText(frame, hands_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Display FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Display instructions
            instructions = "Press 'q' to quit"
            cv2.putText(frame, instructions, (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Hand Sign to Speech Translator (BiLSTM)', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\nApplication closed.")


def main():
    """Main entry point"""
    try:
        translator = HandSignTranslatorBiLSTM()
        translator.run()
    except FileNotFoundError:
        print("\nPlease ensure you have:")
        print("1. Collected training data (run 'python collect_data_bilstm.py')")
        print("2. Trained the model (run 'python train_model_bilstm.py')")
    except KeyboardInterrupt:
        print("\n\nApplication interrupted by user.")


if __name__ == "__main__":
    main()


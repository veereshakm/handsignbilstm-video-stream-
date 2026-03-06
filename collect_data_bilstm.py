"""
Data collection script for training BiLSTM hand sign recognition model
Collects sequences of frames for temporal modeling
"""
import cv2
import numpy as np
import os
import pickle
from utils import HandDetector


def collect_data_for_sign(word_name, num_sequences=30, sequence_length=30):
    """Collect hand sign data sequences for a specific word
    
    Args:
        word_name: Name of the hand sign word
        num_sequences: Number of sequences to collect
        sequence_length: Number of frames per sequence
    """
    
    # Create data directory if it doesn't exist
    if not os.path.exists('data_bilstm'):
        os.makedirs('data_bilstm')
    
    # Initialize hand detector (supports up to 2 hands)
    detector = HandDetector(max_num_hands=2)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Create window
    cv2.namedWindow('Hand Sign Data Collection (BiLSTM)')
    
    print(f"\n{'='*60}")
    print(f"Collecting sequences for: '{word_name.replace('_', ' ').upper()}'")
    print(f"{'='*60}")
    print("INSTRUCTIONS:")
    print("1. Make sure your hand(s) are visible in the camera")
    print("2. Show the hand sign you want to train for this word")
    print("3. Press 's' key to START recording a sequence")
    print("4. Keep showing the sign - sequence will be collected automatically")
    print("5. When done, press 'q' key to save and move to next word")
    print(f"\nEach sequence contains {sequence_length} frames")
    print("TIP: Try slight variations while keeping the same gesture!")
    print(f"{'='*60}\n")
    
    data = []
    sequence_count = 0
    recording = False
    current_sequence = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect hands
        frame = detector.detect_hands(frame)
        
        # Get landmarks for all hands (supports 1 or 2 hands)
        if detector.has_hand():
            landmarks = detector.get_all_landmarks(frame)
            if len(landmarks) == 126:  # 2 hands * 21 landmarks * 3 (x, y, z)
                if recording:
                    current_sequence.append(landmarks)
                    
                    # Check if sequence is complete
                    if len(current_sequence) >= sequence_length:
                        data.append(current_sequence[:sequence_length])
                        sequence_count += 1
                        current_sequence = []
                        recording = False
                        print(f"Sequence {sequence_count}/{num_sequences} recorded")
                        
                        if sequence_count >= num_sequences:
                            print(f"\nCompleted {num_sequences} sequences for '{word_name}'")
        else:
            # If no hand detected during recording, reset sequence
            if recording:
                current_sequence = []
                recording = False
                print("Hand lost - sequence reset. Press 's' to try again.")
        
        # Display status
        num_hands = detector.num_hands_detected()
        status_text = f"Word: {word_name} | Sequences: {sequence_count}/{num_sequences}"
        status_text += f" | Hands: {num_hands}"
        if recording:
            frames_in_seq = len(current_sequence)
            status_text += f" | Recording: {frames_in_seq}/{sequence_length}"
        
        cv2.putText(frame, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        instructions = "Press 's' to record sequence, 'q' to quit"
        cv2.putText(frame, instructions, (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Hand Sign Data Collection (BiLSTM)', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            if not recording and sequence_count < num_sequences:
                recording = True
                current_sequence = []
                print(f"Recording sequence {sequence_count + 1} for '{word_name}'...")
        
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Save data
    if len(data) > 0:
        filepath = os.path.join('data_bilstm', f'{word_name}.pkl')
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"\nSaved {len(data)} sequences to {filepath}")
        return True
    else:
        print(f"\nNo data collected for '{word_name}'")
        return False


def main():
    """Main data collection interface"""
    
    # List of words to collect data for
    default_words = [
        "hello", "yes", "no", "thank_you", "please",
        "help", "stop", "go", "good", "bad",
        "love", "sorry", "ok", "bye", "more"
    ]
    
    print("=" * 50)
    print("Hand Sign Data Collection (BiLSTM)")
    print("=" * 50)
    print("\nDefault words to collect:")
    for i, word in enumerate(default_words, 1):
        print(f"{i}. {word}")
    
    print("\nOptions:")
    print("1. Collect data for default words (one by one)")
    print("2. Enter custom word")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        words = default_words[:15]  # Limit to 15 words
    elif choice == '2':
        custom_word = input("Enter word name (use underscore for spaces, e.g., 'thank_you'): ").strip()
        words = [custom_word]
    else:
        print("Invalid choice. Using default words.")
        words = default_words[:15]
    
    num_sequences = input("Number of sequences per word (default 30): ").strip()
    num_sequences = int(num_sequences) if num_sequences.isdigit() else 30
    
    sequence_length = input("Frames per sequence (default 30): ").strip()
    sequence_length = int(sequence_length) if sequence_length.isdigit() else 30
    
    for word in words:
        print(f"\n{'='*50}")
        collect_data_for_sign(word, num_sequences, sequence_length)
        
        if len(words) > 1:
            print(f"\n✓ Saved data for '{word}'")
            continue_collect = input(f"Move to next hand sign? (y/n): ").strip().lower()
            if continue_collect != 'y':
                print("\nData collection stopped.")
                break
    
    print("\n" + "="*50)
    print("Data collection complete!")
    print("Next step: Run 'python train_model_bilstm.py' to train the BiLSTM model")
    print("="*50)


if __name__ == "__main__":
    main()


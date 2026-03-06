"""
Utility functions for hand sign recognition
"""
import cv2
import mediapipe as mp
import numpy as np


class HandDetector:
    """Hand detection and landmark extraction using MediaPipe"""
    
    def __init__(self, static_image_mode=False, max_num_hands=2, 
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
    
    def detect_hands(self, image, draw=True):
        """Detect hands in an image and optionally draw landmarks"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(image_rgb)
        
        if draw and self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        
        return image
    
    def get_landmarks(self, image, hand_number=0):
        """Extract hand landmarks as a flattened array for a single hand"""
        landmarks = []
        
        if self.results.multi_hand_landmarks:
            if len(self.results.multi_hand_landmarks) > hand_number:
                hand = self.results.multi_hand_landmarks[hand_number]
                h, w, _ = image.shape
                
                for lm in hand.landmark:
                    # Normalize coordinates to image dimensions
                    landmarks.extend([lm.x * w, lm.y * h, lm.z])
        
        return np.array(landmarks)
    
    def get_all_landmarks(self, image):
        """Extract landmarks for all detected hands as a single flattened array.
        If one hand is detected, pads with zeros. If two hands, concatenates both.
        Returns array of shape (126,) for two hands or (126,) with zeros for single hand.
        """
        landmarks = []
        num_hands = len(self.results.multi_hand_landmarks) if self.results.multi_hand_landmarks else 0
        h, w, _ = image.shape
        
        # Extract landmarks for each detected hand
        for i in range(min(num_hands, 2)):  # Max 2 hands
            hand = self.results.multi_hand_landmarks[i]
            for lm in hand.landmark:
                landmarks.extend([lm.x * w, lm.y * h, lm.z])
        
        # Pad with zeros if only one hand detected
        if num_hands == 1:
            # Add zeros for second hand (63 values)
            landmarks.extend([0.0] * 63)
        elif num_hands == 0:
            # Add zeros for both hands (126 values)
            landmarks.extend([0.0] * 126)
        
        return np.array(landmarks)
    
    def has_hand(self):
        """Check if at least one hand is detected"""
        return self.results.multi_hand_landmarks is not None and len(self.results.multi_hand_landmarks) > 0
    
    def num_hands_detected(self):
        """Return the number of hands detected"""
        if self.results.multi_hand_landmarks is None:
            return 0
        return len(self.results.multi_hand_landmarks)


def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt(np.sum((p1 - p2) ** 2))


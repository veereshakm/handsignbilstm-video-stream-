"""
Training script for BiLSTM hand sign recognition model
"""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def load_training_data():
    """Load all collected hand sign sequence data"""
    data_dir = 'data_bilstm'
    
    if not os.path.exists(data_dir):
        print("Error: 'data_bilstm' directory not found!")
        print("Please run 'python collect_data_bilstm.py' first to collect training data.")
        return None, None, None
    
    X = []  # Features (sequences)
    y = []  # Labels (words)
    
    word_files = [f for f in os.listdir(data_dir) if f.endswith('.pkl')]
    
    if len(word_files) == 0:
        print("Error: No training data found in 'data_bilstm' directory!")
        print("Please run 'python collect_data_bilstm.py' first to collect training data.")
        return None, None, None
    
    print(f"Loading data from {len(word_files)} word(s)...")
    
    for word_file in word_files:
        word_name = word_file.replace('.pkl', '')
        filepath = os.path.join(data_dir, word_file)
        
        with open(filepath, 'rb') as f:
            word_data = pickle.load(f)
        
        X.extend(word_data)
        y.extend([word_name] * len(word_data))
        
        print(f"  - {word_name}: {len(word_data)} sequences")
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    
    # Check if we have valid data
    if len(X) == 0:
        print("Error: No valid training data found!")
        return None, None, None
    
    print(f"\nTotal sequences: {len(X)}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Sequence shape: {X.shape}")  # Should be (num_sequences, sequence_length, features)
    
    return X, y


def create_bilstm_model(input_shape, num_classes):
    """Create BiLSTM model architecture"""
    
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # First BiLSTM layer with dropout
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
        ),
        
        # Second BiLSTM layer with dropout
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.3)
        ),
        
        # Dense layers
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def train_model():
    """Train the BiLSTM hand sign recognition model"""
    print("=" * 50)
    print("Training BiLSTM Hand Sign Recognition Model")
    print("=" * 50)
    
    # Load data
    X, y = load_training_data()
    
    if X is None or y is None:
        return
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)
    
    print(f"\nClasses: {label_encoder.classes_}")
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\nTraining set: {len(X_train)} sequences")
    print(f"Test set: {len(X_test)} sequences")
    print(f"Input shape: {X_train.shape[1:]}")
    
    # Create model
    input_shape = X_train.shape[1:]  # (sequence_length, features)
    model = create_bilstm_model(input_shape, num_classes)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=100,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    train_pred = model.predict(X_train, verbose=0)
    test_pred = model.predict(X_test, verbose=0)
    
    train_pred_classes = np.argmax(train_pred, axis=1)
    test_pred_classes = np.argmax(test_pred, axis=1)
    
    train_accuracy = accuracy_score(y_train, train_pred_classes)
    test_accuracy = accuracy_score(y_test, test_pred_classes)
    
    print(f"\nTraining Accuracy: {train_accuracy:.2%}")
    print(f"Test Accuracy: {test_accuracy:.2%}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, test_pred_classes, 
                              target_names=label_encoder.classes_))
    
    # Save model
    model_path = 'hand_sign_model_bilstm.h5'
    model.save(model_path)
    print(f"\nModel saved to '{model_path}'")
    
    # Save label encoder and class names
    label_encoder_path = 'label_encoder_bilstm.pkl'
    with open(label_encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"Label encoder saved to '{label_encoder_path}'")
    
    class_names = label_encoder.classes_.tolist()
    class_path = 'class_names_bilstm.pkl'
    with open(class_path, 'wb') as f:
        pickle.dump(class_names, f)
    print(f"Class names saved to '{class_path}'")
    
    print("\n" + "=" * 50)
    print("Training complete!")
    print("You can now run 'python main_bilstm.py' for real-time recognition")
    print("=" * 50)


if __name__ == "__main__":
    train_model()


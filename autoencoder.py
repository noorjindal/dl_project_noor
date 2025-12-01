"""
Autoencoder Model for Anomaly Detection
Uses reconstruction error to identify anomalous transactions
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model


class AnomalyDetector:
    """
    Autoencoder-based anomaly detector for credit card transactions.
    """
    
    def __init__(self, input_dim, encoding_dim=14, hidden_dims=[16, 14]):
        """
        Initialize the autoencoder.
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of the encoding (bottleneck)
            hidden_dims: List of hidden layer dimensions
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build the autoencoder architecture.
        Structure: Input -> Encoder -> Bottleneck -> Decoder -> Output
        """
        # Input layer
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        encoded = input_layer
        for dim in self.hidden_dims:
            encoded = layers.Dense(dim, activation='relu')(encoded)
            encoded = layers.BatchNormalization()(encoded)
            encoded = layers.Dropout(0.2)(encoded)
        
        # Bottleneck (encoding)
        encoded = layers.Dense(self.encoding_dim, activation='relu', name='encoding')(encoded)
        
        # Decoder
        decoded = encoded
        for dim in reversed(self.hidden_dims):
            decoded = layers.Dense(dim, activation='relu')(decoded)
            decoded = layers.BatchNormalization()(decoded)
            decoded = layers.Dropout(0.2)(decoded)
        
        # Output layer (reconstruction)
        decoded = layers.Dense(self.input_dim, activation='linear', name='output')(decoded)
        
        # Create model
        self.model = Model(input_layer, decoded)
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the autoencoder model.
        
        Args:
            learning_rate: Learning rate for optimizer
        """
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='mse',  # Mean Squared Error for reconstruction
            metrics=['mae']  # Mean Absolute Error
        )
        
        print("Model compiled successfully!")
        print(self.model.summary())
    
    def train(self, X_train, epochs=50, batch_size=32, validation_split=0.1, verbose=1):
        """
        Train the autoencoder on normal transactions.
        
        Args:
            X_train: Training data (normal transactions only)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Proportion of data for validation
            verbose: Verbosity level
        """
        if self.model is None:
            self.compile_model()
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train the model
        self.history = self.model.fit(
            X_train, X_train,  # Autoencoder: input = target
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose,
            shuffle=True
        )
        
        return self.history
    
    def predict(self, X):
        """
        Reconstruct input data.
        
        Args:
            X: Input data
        
        Returns:
            Reconstructed data
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X, verbose=0)
    
    def calculate_reconstruction_error(self, X):
        """
        Calculate reconstruction error (MSE) for each sample.
        Higher error indicates potential anomaly.
        
        Args:
            X: Input data
        
        Returns:
            Array of reconstruction errors
        """
        X_pred = self.predict(X)
        mse = np.mean(np.square(X - X_pred), axis=1)
        return mse
    
    def detect_anomalies(self, X, threshold=None, percentile=95):
        """
        Detect anomalies based on reconstruction error.
        
        Args:
            X: Input data
            threshold: Custom threshold (if None, uses percentile)
            percentile: Percentile to use as threshold (default: 95th)
        
        Returns:
            Tuple of (anomaly_labels, reconstruction_errors, threshold_used)
        """
        errors = self.calculate_reconstruction_error(X)
        
        if threshold is None:
            threshold = np.percentile(errors, percentile)
        
        anomalies = (errors > threshold).astype(int)
        
        return anomalies, errors, threshold
    
    def save_model(self, filepath):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save.")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a saved model."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


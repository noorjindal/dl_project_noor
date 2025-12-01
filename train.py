"""
Training Script for Autoencoder Anomaly Detection
Trains the autoencoder on normal credit card transactions
"""

import numpy as np
import argparse
from data_preprocessing import load_data, preprocess_data, get_normal_data
from autoencoder import AnomalyDetector
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='Train autoencoder for anomaly detection')
    parser.add_argument('--data', type=str, default=None, help='Path to CSV data file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--encoding_dim', type=int, default=14, help='Encoding dimension')
    parser.add_argument('--model_path', type=str, default='models/autoencoder_model.h5', 
                        help='Path to save the model')
    parser.add_argument('--synthetic', action='store_true', 
                        help='Use synthetic data (default: True if no data file provided)')
    
    args = parser.parse_args()
    
    # Load and preprocess data
    print("=" * 60)
    print("Loading and preprocessing data...")
    print("=" * 60)
    
    use_synthetic = args.synthetic or args.data is None
    df = load_data(args.data, use_synthetic=use_synthetic)
    
    X_train, X_test, y_test, scaler, feature_names = preprocess_data(df)
    
    # Use only normal transactions for training
    print("\n" + "=" * 60)
    print("Extracting normal transactions for training...")
    print("=" * 60)
    X_train_normal = get_normal_data(X_train)
    print(f"Normal training samples: {X_train_normal.shape[0]}")
    
    # Build and train autoencoder
    print("\n" + "=" * 60)
    print("Building autoencoder model...")
    print("=" * 60)
    
    input_dim = X_train_normal.shape[1]
    detector = AnomalyDetector(
        input_dim=input_dim,
        encoding_dim=args.encoding_dim,
        hidden_dims=[16, 14]
    )
    
    detector.compile_model(learning_rate=0.001)
    
    print("\n" + "=" * 60)
    print("Training autoencoder...")
    print("=" * 60)
    
    history = detector.train(
        X_train_normal,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=1
    )
    
    # Save model
    import os
    os.makedirs('models', exist_ok=True)
    detector.save_model(args.model_path)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate on test set
    if y_test is not None:
        print("\n" + "=" * 60)
        print("Evaluating on test set...")
        print("=" * 60)
        
        anomalies, errors, threshold = detector.detect_anomalies(X_test, percentile=95)
        
        from sklearn.metrics import classification_report, confusion_matrix
        
        print(f"\nReconstruction Error Threshold: {threshold:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, anomalies, 
                                    target_names=['Normal', 'Anomaly']))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, anomalies))
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


def plot_training_history(history):
    """Plot training and validation loss."""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("\nTraining history saved to 'training_history.png'")
    plt.close()


if __name__ == '__main__':
    main()


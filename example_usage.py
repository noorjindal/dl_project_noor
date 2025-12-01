"""
Example Usage Script
Quick demonstration of the anomaly detection system
"""

import numpy as np
from data_preprocessing import load_data, preprocess_data, get_normal_data
from autoencoder import AnomalyDetector
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


def main():
    print("=" * 70)
    print("ANOMALY DETECTION IN CREDIT CARD TRANSACTIONS")
    print("Using Autoencoder Reconstruction Error")
    print("=" * 70)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    print("-" * 70)
    df = load_data(use_synthetic=True)
    X_train, X_test, y_test, scaler, feature_names = preprocess_data(df)
    
    # Step 2: Extract normal transactions for training
    print("\n[Step 2] Extracting normal transactions for training...")
    print("-" * 70)
    X_train_normal = get_normal_data(X_train)
    print(f"Normal training samples: {X_train_normal.shape[0]}")
    
    # Step 3: Build and train autoencoder
    print("\n[Step 3] Building autoencoder model...")
    print("-" * 70)
    input_dim = X_train_normal.shape[1]
    detector = AnomalyDetector(
        input_dim=input_dim,
        encoding_dim=14,
        hidden_dims=[16, 14]
    )
    detector.compile_model(learning_rate=0.001)
    
    print("\n[Step 4] Training autoencoder (this may take a few minutes)...")
    print("-" * 70)
    history = detector.train(
        X_train_normal,
        epochs=30,  # Reduced for quick demo
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )
    
    # Step 5: Detect anomalies
    print("\n[Step 5] Detecting anomalies in test set...")
    print("-" * 70)
    anomalies, errors, threshold = detector.detect_anomalies(X_test, percentile=95)
    
    print(f"Reconstruction Error Threshold: {threshold:.4f}")
    print(f"Anomalies detected: {np.sum(anomalies)} ({100*np.sum(anomalies)/len(anomalies):.2f}%)")
    
    # Step 6: Evaluate results
    if y_test is not None:
        print("\n[Step 6] Evaluation Results:")
        print("-" * 70)
        print("\nClassification Report:")
        print(classification_report(y_test, anomalies, 
                                    target_names=['Normal', 'Anomaly']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, anomalies)
        print(cm)
        
        # Calculate key metrics
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\nKey Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Visualization
        print("\n[Step 7] Generating visualizations...")
        print("-" * 70)
        plot_results(history, errors, anomalies, y_test, threshold)
        print("Visualizations saved!")
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Run 'python train.py' for full training")
    print("2. Run 'python detect_anomalies.py' for detection on new data")
    print("3. Check the generated visualization files")


def plot_results(history, errors, anomalies, y_test, threshold):
    """Create visualization plots."""
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Training history
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)')
    ax1.set_title('Training History')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Reconstruction errors
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(errors, alpha=0.6, linewidth=0.5, label='All Samples')
    ax2.axhline(threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold')
    ax2.scatter(np.where(anomalies == 1)[0], errors[anomalies == 1], 
                color='red', s=20, alpha=0.6, label='Detected Anomalies')
    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Reconstruction Error')
    ax2.set_title('Reconstruction Errors')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution
    ax3 = plt.subplot(2, 3, 3)
    normal_errors = errors[y_test == 0]
    anomaly_errors = errors[y_test == 1]
    ax3.hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='blue', density=True)
    ax3.hist(anomaly_errors, bins=50, alpha=0.7, label='Anomaly', color='red', density=True)
    ax3.axvline(threshold, color='green', linestyle='--', linewidth=2, label='Threshold')
    ax3.set_xlabel('Reconstruction Error')
    ax3.set_ylabel('Density')
    ax3.set_title('Error Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Box plot
    ax4 = plt.subplot(2, 3, 4)
    ax4.boxplot([normal_errors, anomaly_errors], labels=['Normal', 'Anomaly'])
    ax4.set_ylabel('Reconstruction Error')
    ax4.set_title('Error Comparison')
    ax4.grid(True, alpha=0.3)
    
    # 5. Scatter plot with true labels
    ax5 = plt.subplot(2, 3, 5)
    normal_mask = y_test == 0
    anomaly_mask = y_test == 1
    ax5.scatter(np.where(normal_mask)[0], errors[normal_mask], 
                alpha=0.5, s=10, label='Normal (True)', color='blue')
    ax5.scatter(np.where(anomaly_mask)[0], errors[anomaly_mask], 
                alpha=0.5, s=10, label='Anomaly (True)', color='red')
    ax5.axhline(threshold, color='green', linestyle='--', linewidth=2, label='Threshold')
    ax5.set_xlabel('Sample Index')
    ax5.set_ylabel('Reconstruction Error')
    ax5.set_title('Errors: True Labels')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Confusion matrix
    ax6 = plt.subplot(2, 3, 6)
    cm = confusion_matrix(y_test, anomalies)
    im = ax6.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax6.figure.colorbar(im, ax=ax6)
    ax6.set(xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=['Normal', 'Anomaly'],
            yticklabels=['Normal', 'Anomaly'],
            title='Confusion Matrix',
            ylabel='True Label',
            xlabel='Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax6.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig('example_results.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()


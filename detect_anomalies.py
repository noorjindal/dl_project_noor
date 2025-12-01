"""
Anomaly Detection Script
Uses trained autoencoder to detect anomalies in new transactions
"""

import numpy as np
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from data_preprocessing import load_data, preprocess_data
from autoencoder import AnomalyDetector


def main():
    parser = argparse.ArgumentParser(description='Detect anomalies using trained autoencoder')
    parser.add_argument('--model', type=str, default='models/autoencoder_model.h5',
                        help='Path to trained model')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to CSV data file for detection')
    parser.add_argument('--threshold_percentile', type=float, default=95,
                        help='Percentile to use as threshold')
    parser.add_argument('--output', type=str, default='anomaly_results.csv',
                        help='Output file for results')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data')
    
    args = parser.parse_args()
    
    # Load model
    print("=" * 60)
    print("Loading trained model...")
    print("=" * 60)
    
    # We need to know input_dim to load model properly
    # For simplicity, we'll load data first to get dimensions
    use_synthetic = args.synthetic or args.data is None
    df = load_data(args.data, use_synthetic=use_synthetic)
    
    X_train, X_test, y_test, scaler, feature_names = preprocess_data(df)
    input_dim = X_test.shape[1]
    
    detector = AnomalyDetector(input_dim=input_dim)
    detector.load_model(args.model)
    
    # Detect anomalies
    print("\n" + "=" * 60)
    print("Detecting anomalies...")
    print("=" * 60)
    
    anomalies, errors, threshold = detector.detect_anomalies(
        X_test, 
        percentile=args.threshold_percentile
    )
    
    print(f"Threshold (percentile {args.threshold_percentile}): {threshold:.4f}")
    print(f"Anomalies detected: {np.sum(anomalies)} ({100*np.sum(anomalies)/len(anomalies):.2f}%)")
    
    # Evaluate if ground truth is available
    if y_test is not None:
        print("\n" + "=" * 60)
        print("Evaluation Results:")
        print("=" * 60)
        
        print("\nClassification Report:")
        print(classification_report(y_test, anomalies,
                                    target_names=['Normal', 'Anomaly']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, anomalies)
        print(cm)
        
        # Calculate metrics
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # ROC Curve
        plot_roc_curve(y_test, errors)
        
        # Error distribution
        plot_error_distribution(errors, y_test, threshold)
    
    # Save results
    results_df = pd.DataFrame({
        'Reconstruction_Error': errors,
        'Anomaly_Prediction': anomalies
    })
    
    if y_test is not None:
        results_df['True_Label'] = y_test
    
    results_df.to_csv(args.output, index=False)
    print(f"\nResults saved to {args.output}")
    
    # Visualization
    visualize_results(errors, anomalies, threshold, y_test)
    
    print("\n" + "=" * 60)
    print("Anomaly detection completed!")
    print("=" * 60)


def plot_roc_curve(y_true, errors):
    """Plot ROC curve."""
    # Use errors as scores (higher error = more anomalous)
    fpr, tpr, _ = roc_curve(y_true, errors)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')
    print("ROC curve saved to 'roc_curve.png'")
    plt.close()


def plot_error_distribution(errors, y_true, threshold):
    """Plot distribution of reconstruction errors."""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    normal_errors = errors[y_true == 0]
    anomaly_errors = errors[y_true == 1]
    
    plt.hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='blue', density=True)
    plt.hist(anomaly_errors, bins=50, alpha=0.7, label='Anomaly', color='red', density=True)
    plt.axvline(threshold, color='green', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Density')
    plt.title('Distribution of Reconstruction Errors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot([normal_errors, anomaly_errors], labels=['Normal', 'Anomaly'])
    plt.ylabel('Reconstruction Error')
    plt.title('Box Plot of Reconstruction Errors')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('error_distribution.png', dpi=150, bbox_inches='tight')
    print("Error distribution saved to 'error_distribution.png'")
    plt.close()


def visualize_results(errors, anomalies, threshold, y_true=None):
    """Create comprehensive visualization of results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Reconstruction errors over samples
    axes[0, 0].plot(errors, alpha=0.6, linewidth=0.5)
    axes[0, 0].axhline(threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    axes[0, 0].scatter(np.where(anomalies == 1)[0], errors[anomalies == 1], 
                       color='red', s=20, alpha=0.6, label='Detected Anomalies')
    axes[0, 0].set_xlabel('Sample Index')
    axes[0, 0].set_ylabel('Reconstruction Error')
    axes[0, 0].set_title('Reconstruction Errors for All Samples')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Error distribution histogram
    axes[0, 1].hist(errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 1].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold')
    axes[0, 1].set_xlabel('Reconstruction Error')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Reconstruction Errors')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Comparison with ground truth (if available)
    if y_true is not None:
        normal_mask = y_true == 0
        anomaly_mask = y_true == 1
        
        axes[1, 0].scatter(np.where(normal_mask)[0], errors[normal_mask], 
                          alpha=0.5, s=10, label='Normal (True)', color='blue')
        axes[1, 0].scatter(np.where(anomaly_mask)[0], errors[anomaly_mask], 
                          alpha=0.5, s=10, label='Anomaly (True)', color='red')
        axes[1, 0].axhline(threshold, color='green', linestyle='--', linewidth=2, label='Threshold')
        axes[1, 0].set_xlabel('Sample Index')
        axes[1, 0].set_ylabel('Reconstruction Error')
        axes[1, 0].set_title('Reconstruction Errors: True Labels')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Confusion matrix visualization
        cm = confusion_matrix(y_true, anomalies)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                    xticklabels=['Normal', 'Anomaly'],
                    yticklabels=['Normal', 'Anomaly'])
        axes[1, 1].set_xlabel('Predicted')
        axes[1, 1].set_ylabel('Actual')
        axes[1, 1].set_title('Confusion Matrix')
    else:
        axes[1, 0].axis('off')
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('anomaly_detection_results.png', dpi=150, bbox_inches='tight')
    print("Results visualization saved to 'anomaly_detection_results.png'")
    plt.close()


if __name__ == '__main__':
    main()


"""
Data Preprocessing Module for Credit Card Transaction Anomaly Detection
Handles loading, cleaning, and normalizing transaction data
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split


def load_data(file_path=None, use_synthetic=True):
    """
    Load credit card transaction data.
    
    Args:
        file_path: Path to CSV file with transaction data
        use_synthetic: If True, generates synthetic data for demonstration
    
    Returns:
        DataFrame with transaction features
    """
    if use_synthetic or file_path is None:
        print("Generating synthetic credit card transaction data...")
        return generate_synthetic_data()
    
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded data from {file_path}")
        return df
    except FileNotFoundError:
        print(f"File not found: {file_path}. Using synthetic data instead.")
        return generate_synthetic_data()


def generate_synthetic_data(n_samples=10000, n_features=28, anomaly_ratio=0.05):
    """
    Generate synthetic credit card transaction data.
    
    Args:
        n_samples: Number of transactions
        n_features: Number of features (excluding class)
        anomaly_ratio: Ratio of anomalous transactions
    
    Returns:
        DataFrame with synthetic transaction data
    """
    np.random.seed(42)
    
    # Generate normal transactions (majority)
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal
    
    # Normal transactions: values closer to 0 with small variance
    normal_data = np.random.normal(0, 1, size=(n_normal, n_features))
    
    # Anomalous transactions: values with larger magnitude and variance
    anomaly_data = np.random.normal(0, 5, size=(n_anomaly, n_features))
    # Add some extreme values
    anomaly_data += np.random.choice([-10, 10], size=(n_anomaly, n_features))
    
    # Combine data
    X = np.vstack([normal_data, anomaly_data])
    
    # Create labels (0 = normal, 1 = anomaly)
    y = np.hstack([np.zeros(n_normal), np.ones(n_anomaly)])
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    # Create feature names
    feature_names = [f'V{i+1}' for i in range(n_features)]
    feature_names.append('Amount')
    feature_names.append('Class')
    
    # Add Amount feature (transaction amount)
    amounts = np.random.exponential(100, size=n_samples)
    amounts[y == 1] *= 3  # Anomalies tend to have larger amounts
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=[f'V{i+1}' for i in range(n_features)])
    df['Amount'] = amounts
    df['Class'] = y.astype(int)
    
    return df


def preprocess_data(df, test_size=0.2, scaler_type='robust'):
    """
    Preprocess transaction data for autoencoder training.
    
    Args:
        df: DataFrame with transaction data
        test_size: Proportion of data for testing
        scaler_type: Type of scaler ('robust' or 'standard')
    
    Returns:
        Tuple of (X_train, X_test, y_test, scaler, feature_names)
    """
    # Separate features and labels
    if 'Class' in df.columns:
        X = df.drop('Class', axis=1).values
        y = df['Class'].values
    else:
        X = df.values
        y = None
    
    feature_names = df.drop('Class', axis=1).columns.tolist() if 'Class' in df.columns else df.columns.tolist()
    
    # Split data
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    else:
        X_train, X_test = train_test_split(
            X, test_size=test_size, random_state=42
        )
        y_test = None
    
    # Scale features (important for neural networks)
    if scaler_type == 'robust':
        scaler = RobustScaler()  # Less sensitive to outliers
    else:
        scaler = StandardScaler()
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training samples: {X_train_scaled.shape[0]}")
    print(f"Test samples: {X_test_scaled.shape[0]}")
    print(f"Features: {X_train_scaled.shape[1]}")
    
    if y_test is not None:
        print(f"Anomalies in test set: {np.sum(y_test)} ({100*np.sum(y_test)/len(y_test):.2f}%)")
    
    return X_train_scaled, X_test_scaled, y_test, scaler, feature_names


def get_normal_data(X_train, y_train=None):
    """
    Extract only normal (non-anomalous) transactions for training.
    Autoencoders should be trained only on normal data.
    
    Args:
        X_train: Training features
        y_train: Training labels (optional)
    
    Returns:
        Normal transaction data
    """
    if y_train is not None:
        normal_mask = y_train == 0
        return X_train[normal_mask]
    return X_train


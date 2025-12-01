# Anomaly Detection in Credit Card Transactions using Autoencoders

A college project demonstrating anomaly detection in credit card transactions using autoencoder reconstruction error as the anomaly signal.

## Project Overview

This project implements an autoencoder neural network to detect fraudulent or anomalous credit card transactions. The key concept is that autoencoders, when trained only on normal transactions, learn to reconstruct them with low error. Anomalous transactions, which the model hasn't seen during training, will have higher reconstruction errors, making them easy to identify.

### Key Concepts

- **Autoencoder**: A neural network that learns to compress and reconstruct input data
- **Reconstruction Error**: The difference between original input and reconstructed output (MSE)
- **Anomaly Signal**: High reconstruction error indicates potential anomaly
- **Unsupervised Learning**: Model learns patterns from normal data without explicit labels

## Project Structure

```
dl_project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── app.py                    # Streamlit web UI (NEW!)
├── data_preprocessing.py     # Data loading and preprocessing
├── autoencoder.py           # Autoencoder model implementation
├── train.py                 # Training script
├── detect_anomalies.py       # Anomaly detection script
├── example_usage.py          # Quick demo script
├── run_ui.sh                 # Script to launch web UI
└── models/                  # Saved models (created after training)
```

## Installation

1. **Clone or download this project**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 🎨 Web UI (Recommended)

The easiest way to use this project is through the interactive web interface:

```bash
# Install Streamlit if not already installed
pip3 install streamlit

# Run the web UI
streamlit run app.py
```

Or use the provided script:
```bash
./run_ui.sh
```

The web interface provides:
- 📊 **Data Overview**: Upload or generate synthetic data
- 🤖 **Train Model**: Configure and train the autoencoder with real-time progress
- 🔍 **Detect Anomalies**: Run anomaly detection with customizable thresholds
- 📈 **Results & Analysis**: Interactive visualizations and metrics

The UI will automatically open in your browser at `http://localhost:8501`

### 💻 Command Line Interface

### Step 1: Train the Autoencoder

Train the autoencoder on normal credit card transactions:

```bash
python train.py --epochs 50 --batch_size 32
```

**Options:**
- `--data PATH`: Path to your CSV data file (optional, uses synthetic data by default)
- `--epochs N`: Number of training epochs (default: 50)
- `--batch_size N`: Batch size for training (default: 32)
- `--encoding_dim N`: Dimension of encoding layer (default: 14)
- `--model_path PATH`: Where to save the model (default: models/autoencoder_model.h5)
- `--synthetic`: Use synthetic data (default if no data file provided)

**Example with custom data:**
```bash
python train.py --data creditcard.csv --epochs 100 --batch_size 64
```

### Step 2: Detect Anomalies

Use the trained model to detect anomalies in new transactions:

```bash
python detect_anomalies.py --model models/autoencoder_model.h5
```

**Options:**
- `--model PATH`: Path to trained model (default: models/autoencoder_model.h5)
- `--data PATH`: Path to data file for detection
- `--threshold_percentile N`: Percentile for threshold (default: 95)
- `--output PATH`: Output file for results (default: anomaly_results.csv)
- `--synthetic`: Use synthetic data

**Example:**
```bash
python detect_anomalies.py --model models/autoencoder_model.h5 --data test_data.csv --threshold_percentile 95
```

## Data Format

If using your own data, the CSV file should have:
- Multiple feature columns (V1, V2, V3, ..., V28, Amount, etc.)
- Optional: A 'Class' column (0 = normal, 1 = anomaly) for evaluation

**Example:**
```csv
V1,V2,V3,...,V28,Amount,Class
-1.359807,-0.072781,2.536347,...,0.133558,149.62,0
1.191857,0.266151,0.166480,...,-0.008983,2.69,0
-1.358354,-1.340163,1.773209,...,0.133558,378.66,1
```

## How It Works

### 1. Architecture

The autoencoder consists of:
- **Encoder**: Compresses input to a lower-dimensional representation
- **Bottleneck**: Encoded representation (compressed features)
- **Decoder**: Reconstructs original input from encoding

```
Input (29 features) 
  → Encoder (16 → 14 neurons)
  → Bottleneck (14 neurons)
  → Decoder (14 → 16 neurons)
  → Output (29 features)
```

### 2. Training Process

1. Load and preprocess transaction data
2. Extract only normal transactions (Class = 0)
3. Normalize features using RobustScaler
4. Train autoencoder to reconstruct normal transactions
5. Model learns patterns of normal behavior

### 3. Anomaly Detection

1. Pass new transactions through trained autoencoder
2. Calculate reconstruction error (MSE) for each transaction
3. Set threshold (e.g., 95th percentile of training errors)
4. Flag transactions with error > threshold as anomalies

### 4. Why It Works

- **Normal transactions**: Model has seen similar patterns → Low reconstruction error
- **Anomalous transactions**: Different patterns → High reconstruction error
- **Unsupervised**: No need for labeled anomaly data during training

## Results and Visualizations

The scripts generate several visualizations:

1. **training_history.png**: Training and validation loss curves
2. **roc_curve.png**: ROC curve showing detection performance
3. **error_distribution.png**: Distribution of reconstruction errors
4. **anomaly_detection_results.png**: Comprehensive results visualization

## Evaluation Metrics

The detection script provides:
- **Accuracy**: Overall correctness
- **Precision**: Of detected anomalies, how many are actually anomalies
- **Recall**: Of all true anomalies, how many were detected
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions

## Model Parameters

Default architecture:
- Input dimension: 29 (or based on your data)
- Hidden layers: [16, 14] neurons
- Encoding dimension: 14
- Activation: ReLU (hidden), Linear (output)
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam

## Customization

### Adjust Model Architecture

Edit `autoencoder.py`:
```python
detector = AnomalyDetector(
    input_dim=29,
    encoding_dim=10,  # Smaller = more compression
    hidden_dims=[32, 16, 10]  # Deeper network
)
```

### Adjust Threshold

In `detect_anomalies.py`, change the percentile:
```python
anomalies, errors, threshold = detector.detect_anomalies(
    X_test, 
    percentile=90  # Lower = more sensitive
)
```

## Limitations and Future Improvements

1. **Threshold Selection**: Current method uses percentile; could use validation set
2. **Feature Engineering**: Could add domain-specific features
3. **Ensemble Methods**: Combine multiple autoencoders
4. **Real-time Detection**: Optimize for streaming data
5. **Class Imbalance**: Handle extreme imbalance (e.g., 0.1% anomalies)

## References

- Autoencoders for Anomaly Detection: [Chandola et al., 2009]
- Credit Card Fraud Detection: Various Kaggle competitions
- Deep Learning: Goodfellow et al., "Deep Learning" (2016)

## License

This project is for educational purposes.

## Author

College Project - Anomaly Detection using Autoencoders

---

**Note**: This project uses synthetic data by default. For real-world applications, use actual credit card transaction datasets (ensure proper data privacy and security measures).


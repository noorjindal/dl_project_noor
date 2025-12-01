# Quick Start Guide

## Step 1: Install Dependencies

Open your terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

If you encounter permission issues, use:
```bash
pip install --user -r requirements.txt
```

## Step 2: Run the Example (Easiest Way)

The simplest way to see everything in action:

```bash
python3 example_usage.py
```

**Note:** On macOS/Linux, use `python3` instead of `python`

This will:
- Generate synthetic credit card transaction data
- Train an autoencoder on normal transactions
- Detect anomalies in test data
- Show evaluation metrics
- Generate visualization plots

**Expected output:** You'll see training progress, evaluation metrics, and several PNG files with visualizations.

## Step 3: Train Your Own Model

To train a model with custom settings:

```bash
python3 train.py --epochs 50 --batch_size 32
```

Options:
- `--epochs 50`: Number of training epochs (default: 50)
- `--batch_size 32`: Batch size (default: 32)
- `--encoding_dim 14`: Encoding dimension (default: 14)
- `--data your_data.csv`: Use your own CSV file
- `--model_path models/my_model.h5`: Custom save path

**Example:**
```bash
python3 train.py --epochs 100 --batch_size 64
```

## Step 4: Detect Anomalies

After training, detect anomalies:

```bash
python3 detect_anomalies.py --model models/autoencoder_model.h5
```

Options:
- `--model PATH`: Path to trained model
- `--data PATH`: Data file for detection
- `--threshold_percentile 95`: Threshold percentile (default: 95)
- `--output results.csv`: Output file name

## Using Your Own Data

If you have a CSV file with credit card transactions:

1. **Format your data:**
   - Multiple feature columns (V1, V2, V3, ..., Amount, etc.)
   - Optional: 'Class' column (0 = normal, 1 = anomaly)

2. **Train:**
   ```bash
   python3 train.py --data your_data.csv --epochs 50
   ```

3. **Detect:**
   ```bash
   python3 detect_anomalies.py --model models/autoencoder_model.h5 --data test_data.csv
   ```

## Troubleshooting

### Import Errors
If you get import errors, make sure all dependencies are installed:
```bash
pip install -r requirements.txt
```

### TensorFlow Issues
If TensorFlow installation fails, try:
```bash
pip install tensorflow --upgrade
```

### Memory Issues
If you run out of memory:
- Reduce batch size: `--batch_size 16`
- Reduce epochs: `--epochs 30`
- Use smaller encoding dimension: `--encoding_dim 7`

### File Not Found
Make sure you're running commands from the project directory:
```bash
cd /Users/noorjindal/Desktop/dl_project
```

## Expected Runtime

- **Example script**: ~2-5 minutes (30 epochs)
- **Full training**: ~5-10 minutes (50 epochs)
- **Anomaly detection**: ~10-30 seconds

## Output Files

After running, you'll find:
- `models/autoencoder_model.h5` - Trained model
- `training_history.png` - Training curves
- `roc_curve.png` - ROC curve
- `error_distribution.png` - Error distributions
- `anomaly_detection_results.png` - Comprehensive results
- `anomaly_results.csv` - Detection results

## Need Help?

Check the main `README.md` for detailed documentation and explanations.


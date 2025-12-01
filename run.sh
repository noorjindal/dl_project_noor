#!/bin/bash

# Quick run script for Anomaly Detection Project
# This script helps you get started quickly

echo "=========================================="
echo "Anomaly Detection - Quick Start"
echo "=========================================="
echo ""

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is not installed or not in PATH"
    exit 1
fi

echo "Step 1: Checking dependencies..."
if ! python3 -c "import tensorflow" 2>/dev/null; then
    echo "Installing dependencies..."
    pip3 install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "Error: Failed to install dependencies"
        exit 1
    fi
else
    echo "✓ Dependencies already installed"
fi

echo ""
echo "Step 2: Running example..."
echo "This will train a model and detect anomalies (takes ~2-5 minutes)"
echo ""

python3 example_usage.py

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Success! Check the generated files:"
    echo "  - example_results.png (visualizations)"
    echo "  - models/autoencoder_model.h5 (trained model)"
    echo "=========================================="
else
    echo ""
    echo "Error: Something went wrong. Check the error messages above."
    exit 1
fi


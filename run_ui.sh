#!/bin/bash

# Script to run the Streamlit UI

echo "=========================================="
echo "Starting Anomaly Detection Web UI"
echo "=========================================="
echo ""

# Check if Streamlit is installed
if ! python3 -c "import streamlit" 2>/dev/null; then
    echo "Installing Streamlit..."
    pip3 install streamlit
fi

echo "Launching web interface..."
echo "The app will open in your browser automatically."
echo "If it doesn't, go to: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

cd /Users/noorjindal/Desktop/dl_project
streamlit run app.py


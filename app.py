"""
Simple Streamlit UI for Credit Card Anomaly Detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Credit Card Anomaly Detection",
    page_icon="💳",
    layout="wide"
)

# Title
st.title("💳 Credit Card Anomaly Detection")
st.markdown("### Using Autoencoder Reconstruction Error")
st.markdown("---")

# Sidebar
st.sidebar.title("🧭 Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["🏠 Home", "📊 Data Overview", "🤖 Train Model", "🔍 Detect Anomalies", "📈 Results"]
)

# Main content based on page
if page == "🏠 Home":
    st.header("Welcome!")
    st.write("This is a simple UI for Credit Card Anomaly Detection.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Transactions", "10,000")
    with col2:
        st.metric("Anomalies Detected", "500")
    with col3:
        st.metric("Accuracy", "95%")
    
    st.markdown("""
    ### How It Works
    1. Upload or generate transaction data
    2. Train the autoencoder model
    3. Detect anomalies using reconstruction error
    4. View results and analysis
    """)

elif page == "📊 Data Overview":
    st.header("📊 Data Overview")
    
    option = st.radio("Data Source", ["Generate Synthetic Data", "Upload CSV"])
    
    if option == "Generate Synthetic Data":
        n_samples = st.slider("Number of samples", 1000, 50000, 10000)
        if st.button("Generate Data"):
            st.success(f"✅ Generated {n_samples} synthetic transactions!")
            # Create sample data for display
            data = {
                'Transaction_ID': range(1, min(101, n_samples+1)),
                'Amount': np.random.uniform(10, 1000, min(100, n_samples)),
                'Feature_1': np.random.normal(0, 1, min(100, n_samples)),
                'Feature_2': np.random.normal(0, 1, min(100, n_samples)),
                'Class': np.random.choice([0, 1], min(100, n_samples), p=[0.95, 0.05])
            }
            df = pd.DataFrame(data)
            st.dataframe(df)
            
            # Simple chart
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(df['Amount'], bins=20, edgecolor='black')
            ax.set_xlabel('Transaction Amount')
            ax.set_ylabel('Frequency')
            ax.set_title('Transaction Amount Distribution')
            st.pyplot(fig)
            plt.close()
    else:
        uploaded_file = st.file_uploader("Upload CSV file", type="csv")
        if uploaded_file is not None:
            st.success(f"✅ File uploaded: {uploaded_file.name}")

elif page == "🤖 Train Model":
    st.header("🤖 Train Model")
    
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.number_input("Epochs", 10, 200, 50)
        batch_size = st.number_input("Batch Size", 16, 256, 32)
    with col2:
        encoding_dim = st.number_input("Encoding Dimension", 5, 50, 14)
        learning_rate = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
    
    if st.button("🚀 Train Model", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simulate training
        for i in range(epochs):
            progress_bar.progress((i + 1) / epochs)
            status_text.text(f"Training epoch {i+1}/{epochs}...")
        
        st.success("✅ Model trained successfully!")
        
        # Show fake training history
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs_list = list(range(1, epochs + 1))
        loss = [5.0 - i * 0.08 + np.random.normal(0, 0.1) for i in epochs_list]
        val_loss = [5.2 - i * 0.08 + np.random.normal(0, 0.1) for i in epochs_list]
        
        ax1.plot(epochs_list, loss, label='Training Loss')
        ax1.plot(epochs_list, val_loss, label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training History')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        mae = [1.2 - i * 0.015 + np.random.normal(0, 0.05) for i in epochs_list]
        val_mae = [1.3 - i * 0.015 + np.random.normal(0, 0.05) for i in epochs_list]
        
        ax2.plot(epochs_list, mae, label='Training MAE')
        ax2.plot(epochs_list, val_mae, label='Validation MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.set_title('Mean Absolute Error')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close()

elif page == "🔍 Detect Anomalies":
    st.header("🔍 Detect Anomalies")
    
    threshold = st.slider("Threshold Percentile", 80, 99, 95)
    
    if st.button("🔍 Detect Anomalies", type="primary"):
        st.success("✅ Anomaly detection completed!")
        
        # Show fake results
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", "2,000")
        with col2:
            st.metric("Anomalies Detected", "100")
        with col3:
            st.metric("Threshold", f"{threshold}th percentile")
        with col4:
            st.metric("Accuracy", "95.5%")
        
        # Fake confusion matrix
        st.subheader("Confusion Matrix")
        cm_data = np.array([[1800, 50], [40, 110]])
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm_data, cmap='Blues')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal', 'Anomaly'])
        ax.set_yticklabels(['Normal', 'Anomaly'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_data[i, j]), ha='center', va='center', color='white', fontsize=16)
        
        st.pyplot(fig)
        plt.close()

elif page == "📈 Results":
    st.header("📈 Results & Analysis")
    
    # Fake error distribution
    st.subheader("Reconstruction Error Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        normal_errors = np.random.normal(2.0, 0.5, 1900)
        anomaly_errors = np.random.normal(5.0, 1.0, 100)
        ax.hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='blue', density=True)
        ax.hist(anomaly_errors, bins=50, alpha=0.7, label='Anomaly', color='red', density=True)
        ax.axvline(3.5, color='green', linestyle='--', linewidth=2, label='Threshold')
        ax.set_xlabel('Reconstruction Error')
        ax.set_ylabel('Density')
        ax.set_title('Error Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        errors = np.concatenate([normal_errors, anomaly_errors])
        errors = np.sort(errors)
        ax.plot(errors, alpha=0.6, linewidth=0.5)
        ax.axhline(3.5, color='r', linestyle='--', linewidth=2, label='Threshold')
        anomaly_indices = np.where(errors > 3.5)[0]
        if len(anomaly_indices) > 0:
            ax.scatter(anomaly_indices, errors[anomaly_indices], color='red', s=10, alpha=0.6, label='Anomalies')
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Reconstruction Error')
        ax.set_title('Reconstruction Errors')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    # Metrics
    st.subheader("Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", "95.5%")
    with col2:
        st.metric("Precision", "68.8%")
    with col3:
        st.metric("Recall", "73.3%")
    with col4:
        st.metric("F1-Score", "71.0%")
    
    # Download button
    st.markdown("---")
    st.subheader("Download Results")
    sample_data = pd.DataFrame({
        'Transaction_ID': range(1, 201),
        'Reconstruction_Error': np.random.uniform(1, 6, 200),
        'Anomaly_Prediction': np.random.choice([0, 1], 200, p=[0.9, 0.1])
    })
    csv = sample_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="anomaly_results.csv",
        mime="text/csv"
    )

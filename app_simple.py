"""
Minimal Streamlit app to test if it works
"""
import streamlit as st

st.set_page_config(page_title="Test", page_icon="💳")

st.title("💳 Credit Card Anomaly Detection")
st.write("If you see this, Streamlit is working!")

st.success("✅ The app is loading correctly!")

# Test if our modules can be imported
try:
    from data_preprocessing import generate_synthetic_data
    st.info("✅ All modules imported successfully")
except Exception as e:
    st.error(f"❌ Import error: {str(e)}")
    st.exception(e)


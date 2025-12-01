"""
Simple test app to verify Streamlit is working
"""
import streamlit as st

st.set_page_config(page_title="Test App", page_icon="🧪")

st.title("🧪 Streamlit Test App")
st.write("If you can see this, Streamlit is working!")

st.success("✅ JavaScript is enabled and working!")
st.info("Now try running the main app: streamlit run app.py")


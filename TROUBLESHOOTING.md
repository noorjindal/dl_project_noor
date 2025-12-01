# Troubleshooting Streamlit "Enable JavaScript" Error

## The Issue
If you see "You need to enable JavaScript to run this app" and the page is black, it usually means:
1. The Streamlit app isn't initializing properly
2. There's a Python error preventing the app from loading
3. JavaScript is actually disabled (less common)

## Solutions

### 1. Check Browser Console
- Press F12 or Cmd+Option+I to open Developer Tools
- Go to the "Console" tab
- Look for red error messages
- Share any errors you see

### 2. Check Terminal Output
- Look at the terminal where you ran `streamlit run app.py`
- Check for Python errors or warnings
- Share any error messages

### 3. Test with Simple App
Run this to test if Streamlit works at all:
```bash
streamlit run app_simple.py
```

### 4. Check JavaScript is Enabled
- Chrome: Settings > Privacy and security > Site Settings > JavaScript (should be "Allowed")
- Safari: Preferences > Security > Enable JavaScript (should be checked)
- Firefox: about:config > javascript.enabled (should be true)

### 5. Try Different Browser
Sometimes one browser has issues. Try:
- Chrome
- Firefox  
- Safari
- Edge

### 6. Clear Browser Cache
- Hard refresh: Cmd+Shift+R (Mac) or Ctrl+Shift+R (Windows)
- Or clear cache in browser settings

### 7. Check Port
Make sure nothing else is using port 8501 or 8502:
```bash
lsof -i :8501
lsof -i :8502
```

### 8. Reinstall Streamlit
```bash
pip3 uninstall streamlit
pip3 install streamlit
```

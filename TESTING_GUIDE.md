# Frontend Testing Guide

Complete guide for testing the Streamlit web UI.

## Quick Start

### 1. Run Automated Tests
```bash
python3 test_frontend.py
```

This will check:
- ✅ Dependencies are installed
- ✅ App structure is correct
- ✅ App can be compiled
- ✅ Streamlit server is running

### 2. Start the App
```bash
streamlit run app.py
```

### 3. Open in Browser
Navigate to: `http://localhost:8501`

---

## Manual Testing Checklist

### 🏠 Home Page Tests

- [ ] **Title Display**
  - Title "💳 Credit Card Anomaly Detection" is visible
  - Subtitle "Using Autoencoder Reconstruction Error" appears
  - No formatting issues

- [ ] **Navigation Sidebar**
  - Sidebar appears on the left
  - "🧭 Navigation" title is visible
  - All 5 page options are listed:
    - 🏠 Home
    - 📊 Data Overview
    - 🤖 Train Model
    - 🔍 Detect Anomalies
    - 📈 Results

- [ ] **Content Display**
  - Welcome message is readable
  - Three metric cards show:
    - Total Transactions: 10,000
    - Anomalies Detected: 500
    - Accuracy: 95%
  - "How It Works" section displays correctly

- [ ] **Interactivity**
  - Can click on different pages in sidebar
  - Page content updates when switching

---

### 📊 Data Overview Page Tests

- [ ] **Radio Button Selection**
  - Can select "Generate Synthetic Data"
  - Can select "Upload CSV File"
  - Selection changes correctly

- [ ] **Generate Synthetic Data**
  - [ ] Slider for "Number of samples" works (1000-50000)
  - [ ] Can adjust slider value
  - [ ] "Generate Data" button is clickable
  - [ ] Button shows loading state when clicked
  - [ ] Success message appears: "✅ Generated X samples..."
  - [ ] Data table appears below
  - [ ] Table shows transaction data
  - [ ] Chart displays (Transaction Amount Distribution)
  - [ ] Chart is readable and properly formatted

- [ ] **Upload CSV File**
  - [ ] File uploader appears
  - [ ] Can click to select file
  - [ ] Accepts CSV files
  - [ ] Shows success message on upload
  - [ ] Displays file name

---

### 🤖 Train Model Page Tests

- [ ] **Input Fields**
  - [ ] "Epochs" number input works (10-200)
  - [ ] "Batch Size" number input works (16-256)
  - [ ] "Encoding Dimension" number input works (5-50)
  - [ ] "Learning Rate" number input works (0.0001-0.01)
  - [ ] Can change all values
  - [ ] Values persist when switching pages

- [ ] **Train Button**
  - [ ] "🚀 Train Model" button is visible
  - [ ] Button is clickable
  - [ ] Shows loading state when clicked
  - [ ] Progress bar appears
  - [ ] Status text updates ("Training epoch X/Y...")
  - [ ] Progress bar fills from 0% to 100%

- [ ] **Results After Training**
  - [ ] Success message: "✅ Model trained successfully!"
  - [ ] Two charts appear:
    - Training History (Loss)
    - Mean Absolute Error
  - [ ] Charts are readable
  - [ ] Charts show data (not blank)
  - [ ] Legends are visible
  - [ ] Grid lines appear

---

### 🔍 Detect Anomalies Page Tests

- [ ] **Threshold Slider**
  - [ ] Slider is visible (80-99)
  - [ ] Can drag slider
  - [ ] Value updates as you drag
  - [ ] Default value is 95

- [ ] **Detect Button**
  - [ ] "🔍 Detect Anomalies" button is visible
  - [ ] Button is clickable
  - [ ] Shows loading state

- [ ] **Results Display**
  - [ ] Success message appears
  - [ ] Four metric cards show:
    - Total Samples: 2,000
    - Anomalies Detected: 100
    - Threshold: 95th percentile
    - Accuracy: 95.5%
  - [ ] All metrics are visible

- [ ] **Confusion Matrix**
  - [ ] Chart appears
  - [ ] Shows 2x2 grid
  - [ ] Labels are readable (Normal/Anomaly)
  - [ ] Numbers are visible in cells
  - [ ] Color scheme is clear

---

### 📈 Results Page Tests

- [ ] **Charts Display**
  - [ ] Two charts appear side by side
  - [ ] Left chart: Error Distribution
    - Shows histogram
    - Normal and Anomaly distributions visible
    - Threshold line is visible
    - Legend is readable
  - [ ] Right chart: Reconstruction Errors
    - Shows line plot
    - Anomalies highlighted in red
    - Threshold line visible
    - Legend is readable

- [ ] **Performance Metrics**
  - [ ] Four metric cards show:
    - Accuracy: 95.5%
    - Precision: 68.8%
    - Recall: 73.3%
    - F1-Score: 71.0%
  - [ ] All values are visible

- [ ] **Download Button**
  - [ ] "📥 Download Results as CSV" button is visible
  - [ ] Button is clickable
  - [ ] Clicking downloads a file
  - [ ] File name is "anomaly_results.csv"
  - [ ] File contains data (can open in Excel/editor)

---

## Cross-Page Testing

- [ ] **Navigation**
  - [ ] Can navigate to all 5 pages
  - [ ] Page content updates correctly
  - [ ] No errors when switching pages
  - [ ] Sidebar remains visible on all pages
  - [ ] Current page is highlighted in sidebar

- [ ] **State Persistence**
  - [ ] Data generated persists when switching pages
  - [ ] Model training state persists
  - [ ] Detection results persist
  - [ ] Input values persist (if applicable)

- [ ] **Error Handling**
  - [ ] No blank screens
  - [ ] No JavaScript errors in console
  - [ ] Error messages are user-friendly (if any)
  - [ ] App doesn't crash on invalid input

---

## Browser Compatibility Testing

Test in multiple browsers:

- [ ] **Chrome**
  - [ ] All features work
  - [ ] No console errors
  - [ ] Charts render correctly

- [ ] **Firefox**
  - [ ] All features work
  - [ ] No console errors
  - [ ] Charts render correctly

- [ ] **Safari**
  - [ ] All features work
  - [ ] No console errors
  - [ ] Charts render correctly

- [ ] **Edge**
  - [ ] All features work
  - [ ] No console errors
  - [ ] Charts render correctly

---

## Responsive Design Testing

- [ ] **Desktop (1920x1080)**
  - [ ] Layout looks good
  - [ ] Sidebar and content fit well
  - [ ] Charts are readable

- [ ] **Laptop (1366x768)**
  - [ ] Layout adapts
  - [ ] No horizontal scrolling
  - [ ] Charts resize appropriately

- [ ] **Tablet (768x1024)**
  - [ ] Layout works (if supported)
  - [ ] Touch interactions work

---

## Performance Testing

- [ ] **Page Load Time**
  - [ ] Home page loads quickly (< 2 seconds)
  - [ ] Navigation is instant
  - [ ] Charts render quickly

- [ ] **Data Generation**
  - [ ] Generating 10,000 samples is fast (< 5 seconds)
  - [ ] Table displays quickly
  - [ ] Chart renders promptly

- [ ] **Model Training Simulation**
  - [ ] Progress updates smoothly
  - [ ] No freezing or lag
  - [ ] Charts appear quickly after training

---

## Console Error Checking

1. Open browser Developer Tools (F12 or Cmd+Option+I)
2. Go to "Console" tab
3. Check for errors:

- [ ] **No Red Errors**
  - [ ] No JavaScript errors
  - [ ] No network errors
  - [ ] No resource loading errors

- [ ] **Warnings (if any)**
  - [ ] Note any warnings
  - [ ] Determine if they affect functionality

---

## Accessibility Testing

- [ ] **Keyboard Navigation**
  - [ ] Can navigate with Tab key
  - [ ] Can interact with buttons using Enter/Space
  - [ ] Focus indicators are visible

- [ ] **Screen Reader** (if applicable)
  - [ ] Text is readable
  - [ ] Buttons have labels
  - [ ] Charts have alt text (if possible)

---

## Edge Cases Testing

- [ ] **Empty Data**
  - [ ] What happens with 0 samples?
  - [ ] Error messages are clear

- [ ] **Large Data**
  - [ ] Can handle 50,000 samples?
  - [ ] Performance is acceptable

- [ ] **Invalid Input**
  - [ ] Negative numbers (if possible)
  - [ ] Very large numbers
  - [ ] Non-numeric input

- [ ] **File Upload**
  - [ ] Wrong file type (not CSV)
  - [ ] Corrupted CSV file
  - [ ] Empty CSV file
  - [ ] Very large CSV file

---

## Automated Testing with Selenium (Advanced)

For automated browser testing, you can use Selenium:

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# Start Streamlit in background, then:
driver = webdriver.Chrome()
driver.get("http://localhost:8501")

# Test navigation
home_link = driver.find_element(By.XPATH, "//label[text()='🏠 Home']")
home_link.click()

# Test button click
generate_btn = driver.find_element(By.XPATH, "//button[contains(text(), 'Generate Data')]")
generate_btn.click()
```

---

## Test Report Template

After testing, document:

```
Date: [Date]
Tester: [Name]
Browser: [Browser + Version]
OS: [Operating System]

Results:
- Home Page: ✅/❌
- Data Overview: ✅/❌
- Train Model: ✅/❌
- Detect Anomalies: ✅/❌
- Results: ✅/❌

Issues Found:
1. [Description]
2. [Description]

Notes:
[Any additional observations]
```

---

## Quick Test Script

Run this to quickly verify the app works:

```bash
# 1. Check dependencies
python3 test_frontend.py

# 2. Start app
streamlit run app.py

# 3. In browser, test:
# - Click through all 5 pages
# - Generate data
# - Train model
# - Detect anomalies
# - View results
# - Download CSV

# 4. Check console (F12) for errors
```

---

## Common Issues & Solutions

### Issue: Blank Screen
**Solution:** Check browser console for errors, ensure Streamlit is running

### Issue: Charts Not Displaying
**Solution:** Check matplotlib backend, ensure data is generated

### Issue: Buttons Not Working
**Solution:** Check JavaScript console, ensure Streamlit version is compatible

### Issue: Navigation Not Working
**Solution:** Clear browser cache, hard refresh (Cmd+Shift+R)

---

## Testing Best Practices

1. **Test Early and Often:** Test after each change
2. **Test on Multiple Browsers:** Don't assume one browser works for all
3. **Test with Real Data:** Use actual CSV files when possible
4. **Document Issues:** Keep track of bugs and fixes
5. **Test Edge Cases:** Don't just test the happy path
6. **Check Performance:** Ensure app is responsive
7. **User Testing:** Get feedback from actual users

---

## Next Steps

1. ✅ Run automated tests: `python3 test_frontend.py`
2. ✅ Complete manual testing checklist
3. ✅ Test on multiple browsers
4. ✅ Document any issues found
5. ✅ Fix bugs and retest
6. ✅ Get user feedback

Happy Testing! 🧪


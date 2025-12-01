"""
Automated Testing Script for Streamlit Frontend
Tests the UI components and functionality
"""

import subprocess
import time
import requests
import sys
import os

def test_streamlit_server():
    """Test if Streamlit server is running"""
    print("Testing Streamlit server...")
    try:
        response = requests.get("http://localhost:8501", timeout=5)
        if response.status_code == 200:
            print("✅ Streamlit server is running")
            return True
        else:
            print(f"❌ Server returned status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Streamlit server")
        print("   Make sure Streamlit is running: streamlit run app.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_app_imports():
    """Test if app.py can be imported without errors"""
    print("\nTesting app imports...")
    try:
        # Change to app directory
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        
        # Try to compile the app
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", "app.py"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ app.py compiles successfully")
            return True
        else:
            print(f"❌ Compilation error: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_dependencies():
    """Test if all required dependencies are installed"""
    print("\nTesting dependencies...")
    required_modules = [
        'streamlit',
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn'
    ]
    
    missing = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module} is installed")
        except ImportError:
            print(f"❌ {module} is missing")
            missing.append(module)
    
    if missing:
        print(f"\n⚠️  Missing modules: {', '.join(missing)}")
        print("   Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies are installed")
        return True

def test_app_structure():
    """Test if app.py has required components"""
    print("\nTesting app structure...")
    try:
        with open('app.py', 'r') as f:
            content = f.read()
        
        required_components = [
            'st.set_page_config',
            'st.title',
            'st.sidebar',
            'def main',
            'Home',
            'Data Overview',
            'Train Model',
            'Detect Anomalies',
            'Results'
        ]
        
        missing = []
        for component in required_components:
            if component in content:
                print(f"✅ Found: {component}")
            else:
                print(f"❌ Missing: {component}")
                missing.append(component)
        
        if missing:
            print(f"\n⚠️  Missing components: {', '.join(missing)}")
            return False
        else:
            print("\n✅ All required components are present")
            return True
    except FileNotFoundError:
        print("❌ app.py not found")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def run_manual_test_checklist():
    """Print manual testing checklist"""
    print("\n" + "="*60)
    print("MANUAL TESTING CHECKLIST")
    print("="*60)
    
    checklist = [
        ("Home Page", [
            "✓ Title is visible",
            "✓ Navigation sidebar appears on left",
            "✓ Metrics cards display correctly",
            "✓ 'How It Works' section is readable"
        ]),
        ("Data Overview Page", [
            "✓ Can switch to 'Generate Synthetic Data'",
            "✓ Slider for number of samples works",
            "✓ 'Generate Data' button works",
            "✓ Data table appears after generation",
            "✓ Chart displays correctly",
            "✓ Can switch to 'Upload CSV'",
            "✓ File uploader appears"
        ]),
        ("Train Model Page", [
            "✓ All input fields are visible",
            "✓ Can change epochs, batch size, etc.",
            "✓ 'Train Model' button works",
            "✓ Progress bar appears during training",
            "✓ Training charts display after completion",
            "✓ Success message appears"
        ]),
        ("Detect Anomalies Page", [
            "✓ Threshold slider works",
            "✓ 'Detect Anomalies' button works",
            "✓ Results metrics display",
            "✓ Confusion matrix chart appears",
            "✓ All metrics are visible"
        ]),
        ("Results Page", [
            "✓ Error distribution chart displays",
            "✓ Reconstruction errors chart displays",
            "✓ Performance metrics are shown",
            "✓ Download button works",
            "✓ CSV file downloads correctly"
        ]),
        ("General UI Tests", [
            "✓ Navigation between pages works",
            "✓ Sidebar is always visible",
            "✓ Page content updates when switching pages",
            "✓ No JavaScript errors in console (F12)",
            "✓ Responsive on different screen sizes",
            "✓ Charts render properly",
            "✓ No blank/black screens"
        ])
    ]
    
    for section, items in checklist:
        print(f"\n{section}:")
        for item in items:
            print(f"  {item}")
    
    print("\n" + "="*60)

def main():
    print("="*60)
    print("FRONTEND TESTING SUITE")
    print("="*60)
    
    results = []
    
    # Run automated tests
    results.append(("Dependencies", test_dependencies()))
    results.append(("App Structure", test_app_structure()))
    results.append(("App Imports", test_app_imports()))
    results.append(("Streamlit Server", test_streamlit_server()))
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    # Print manual checklist
    run_manual_test_checklist()
    
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("1. Start Streamlit: streamlit run app.py")
    print("2. Open browser: http://localhost:8501")
    print("3. Follow the manual testing checklist above")
    print("4. Check browser console (F12) for any errors")
    print("="*60)

if __name__ == "__main__":
    main()


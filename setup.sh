#!/bin/bash

# Leaf Disease Detection Streamlit App Setup Script

echo "🍃 Setting up Leaf Disease Detection Streamlit App..."

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3 first."
    exit 1
fi

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is not installed. Please install pip3 first."
    exit 1
fi

echo "✅ Python 3 and pip3 are installed."

# Create virtual environment (optional but recommended)
echo "📦 Creating virtual environment..."
python3 -m venv leaf_disease_env

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source leaf_disease_env/bin/activate

# Install required packages
echo "📥 Installing required packages..."
pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "🚀 To run the application:"
echo "1. Activate the virtual environment: source leaf_disease_env/bin/activate"
echo "2. Run the Streamlit app: streamlit run streamlit_app.py"
echo ""
echo "📱 The app will open in your web browser automatically!"
echo "🔗 If it doesn't open automatically, go to: http://localhost:8501"
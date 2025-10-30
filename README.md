# 🍃 Leaf Disease Detection System

A sophisticated web application for detecting and analyzing plant leaf diseases using computer vision and machine learning techniques.

## ✨ Features

- **🔍 Advanced Disease Detection**: Identifies yellow, brown, and black disease spots
- **🎯 Smart Segmentation**: Automatically segments leaf from background
- **🌱 Bud Recognition**: Excludes healthy leaf buds and new growth from disease analysis
- **📊 Detailed Analytics**: Provides precise percentage calculations and visual breakdowns
- **🖥️ User-Friendly Interface**: Beautiful, responsive web interface built with Streamlit
- **📱 Real-time Processing**: Fast analysis with instant results

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Computer Vision**: OpenCV
- **Image Processing**: NumPy, PIL
- **Visualization**: Matplotlib
- **Language**: Python 3.8+

## 🚀 Quick Start

### Method 1: Automatic Setup (Recommended)

1. **Clone or download** this project to your computer
2. **Navigate** to the project directory:
   ```bash
   cd /Users/suma/Documents/imageProject
   ```
3. **Run the setup script**:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```
4. **Start the application**:
   ```bash
   source leaf_disease_env/bin/activate
   streamlit run streamlit_app.py
   ```

### Method 2: Manual Setup

1. **Install Python 3.8+** if not already installed
2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   streamlit run streamlit_app.py
   ```

## 📱 How to Use

1. **Open** your web browser and go to `http://localhost:8501`
2. **Upload** a clear image of a leaf using the file uploader
3. **Click** the "🔬 Analyze Leaf Disease" button
4. **Review** the detailed analysis results:
   - Disease status and severity
   - Percentage breakdown of healthy vs diseased areas
   - Visual analysis with color-coded disease detection
   - Personalized recommendations

## 🔬 What We Detect

### Disease Types
- **🟡 Yellow Spots (Chlorosis)**: Early disease symptoms, nutrient deficiency
- **🟤 Brown Spots (Necrosis)**: Intermediate disease, tissue death
- **⚫ Black Spots (Severe Necrosis)**: Advanced disease, severe tissue damage

### Health Classification
- **🟢 Healthy**: Less than 1% disease coverage
- **🟡 Minimal**: 1-3% disease coverage
- **🟡 Mild**: 3-15% disease coverage
- **🟠 Moderate**: 15-35% disease coverage
- **🔴 Severe**: 35%+ disease coverage
- **🔴 Critical**: Extensive black necrosis

## 🎯 Technical Features

### Advanced Image Processing
- **Edge Detection**: Canny edge detection for precise leaf segmentation
- **Color Space Analysis**: HSV and LAB color space processing
- **Morphological Operations**: Noise reduction and feature enhancement
- **Border Exclusion**: Intelligent edge artifact removal

### Smart Recognition
- **Bud Detection**: Automatically identifies and excludes healthy leaf buds
- **New Growth Recognition**: Distinguishes between disease and natural light-colored growth
- **Background Removal**: Sophisticated contour-based background elimination

### Accurate Analysis
- **Pixel-Perfect Calculations**: Precise area measurements
- **Multi-Stage Filtering**: Multiple validation steps for accuracy
- **Disease Progression Mapping**: Tracks disease severity stages

## 📊 Output Information

The system provides:
- **Overall Health Status**: Quick assessment with color-coded status
- **Percentage Breakdown**: Exact percentages for each condition
- **Visual Overlays**: Color-coded disease detection on original image
- **Detailed Masks**: Individual analysis layers for each disease type
- **Technical Metrics**: Pixel counts and area measurements
- **Recommendations**: Personalized care suggestions

## 📋 Requirements

### System Requirements
- **Operating System**: Windows, macOS, or Linux
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 500MB free space

### Python Dependencies
- `streamlit>=1.28.0`
- `opencv-python>=4.8.0`
- `numpy>=1.24.0`
- `matplotlib>=3.7.0`
- `Pillow>=10.0.0`

## 📸 Best Practices for Images

### Image Quality
- **Resolution**: At least 800x600 pixels
- **Format**: PNG, JPG, JPEG, BMP, or TIFF
- **Lighting**: Even, natural lighting preferred
- **Background**: Plain, contrasting background

### Leaf Positioning
- **Orientation**: Leaf should be flat and clearly visible
- **Focus**: Sharp focus on the entire leaf
- **Coverage**: Leaf should fill most of the frame
- **Cleanliness**: Remove debris or water droplets if possible

## 🔧 Troubleshooting

### Common Issues

**"No leaf detected"**
- Ensure the leaf is clearly visible and well-lit
- Try adjusting the contrast or brightness
- Use a plain background

**"Analysis failed"**
- Check that the image format is supported
- Ensure the image file is not corrupted
- Try resizing the image if it's very large

**"Slow processing"**
- Large images take longer to process
- Consider resizing images to 1200x1200 pixels or smaller

### Performance Tips
- Use images between 800x600 and 1200x1200 pixels for best performance
- Ensure good lighting and contrast in your images
- Close other applications if processing is slow

## 🤝 Contributing

This project is based on advanced computer vision research and agricultural image analysis. The algorithms have been specifically tuned for plant pathology applications.

## 📄 License

This project is for educational and research purposes. Please ensure you have appropriate permissions before using for commercial applications.

## 🆘 Support

If you encounter any issues:

1. **Check the requirements**: Ensure all dependencies are installed
2. **Verify Python version**: Must be 3.8 or higher
3. **Test with sample images**: Use clear, well-lit leaf images
4. **Check console output**: Look for error messages in the terminal

## 🎉 Acknowledgments

- Built using advanced computer vision techniques
- Optimized for agricultural and botanical applications
- Designed for ease of use by researchers, farmers, and plant enthusiasts

---

**Happy leaf analysis! 🍃🔬**
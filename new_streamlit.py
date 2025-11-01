import streamlit as st
import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from PIL import Image
from skimage import exposure, color
import tensorflow as tf
from tensorflow import keras

class AdvancedDiseaseDetection:
    def __init__(self):
        self.lighting_methods = {
            'gray_world': self.gray_world_cc,
            'white_patch': self.white_patch_cc,
            'histogram_eq': self.histogram_equalization,
            'glsm': self.glsm_correction,
            'deep_learning': self.deep_learning_normalization
        }
    
    def gray_world_cc(self, image):
        """Gray World Color Constancy"""
        image_float = image.astype(np.float32)
        mean_r = np.mean(image_float[:,:,0])
        mean_g = np.mean(image_float[:,:,1])
        mean_b = np.mean(image_float[:,:,2])
        mean_gray = (mean_r + mean_g + mean_b) / 3
        
        corrected = np.zeros_like(image_float)
        corrected[:,:,0] = image_float[:,:,0] * (mean_gray / mean_r)
        corrected[:,:,1] = image_float[:,:,1] * (mean_gray / mean_g)
        corrected[:,:,2] = image_float[:,:,2] * (mean_gray / mean_b)
        
        return np.clip(corrected, 0, 255).astype(np.uint8)
    
    def white_patch_cc(self, image):
        """White Patch Retinex"""
        image_float = image.astype(np.float32)
        max_vals = np.max(image_float, axis=(0,1))
        max_vals = np.where(max_vals == 0, 1, max_vals)  # Avoid division by zero
        
        corrected = image_float / max_vals * 255
        return np.clip(corrected, 0, 255).astype(np.uint8)
    
    def histogram_equalization(self, image):
        """Adaptive Histogram Equalization in LAB space"""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:,:,0] = exposure.equalize_adapthist(lab[:,:,0]) * 255
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    
    def glsm_correction(self, image):
        """Generalized Least Squares Method for lighting correction"""
        # Assume we have some reference colors (can be calibrated)
        reference_colors = np.array([
            [240, 240, 240],  # Reference white
            [120, 120, 120],  # Reference gray
            [50, 50, 50]      # Reference black
        ], dtype=np.float32)
        
        pixels = image.reshape(-1, 3).astype(np.float32)
        
        # Simple linear correction model
        X = np.column_stack([pixels, np.ones(len(pixels))])
        Y = reference_colors.mean(axis=0)  # Target colors
        
        try:
            beta = np.linalg.lstsq(X, np.tile(Y, (len(pixels), 1)), rcond=None)[0]
            corrected = (X @ beta).reshape(image.shape)
            return np.clip(corrected, 0, 255).astype(np.uint8)
        except:
            return image
    
    def deep_learning_normalization(self, image):
        """Deep learning-based normalization (simplified)"""
        # This would typically use a pre-trained model
        # For demonstration, using histogram matching
        template = np.ones_like(image) * 128  # Neutral gray template
        matched = exposure.match_histograms(image, template, multichannel=True)
        return (matched * 255).astype(np.uint8)
    
    def invariant_color_features(self, image):
        """Extract lighting-invariant color features"""
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        
        # Normalized RGB (lighting invariant)
        rgb_sum = np.sum(image, axis=2, keepdims=True)
        rgb_sum = np.where(rgb_sum == 0, 1, rgb_sum)  # Avoid division by zero
        normalized_rgb = image / rgb_sum
        
        # Color ratios (partially lighting invariant)
        r_g_ratio = image[:,:,0] / (image[:,:,1] + 1e-6)
        g_b_ratio = image[:,:,1] / (image[:,:,2] + 1e-6)
        
        features = {
            'hsv_hue': hsv[:,:,0],
            'hsv_saturation': hsv[:,:,1],
            'lab_a': lab[:,:,1],
            'lab_b': lab[:,:,2],
            'normalized_r': normalized_rgb[:,:,0],
            'normalized_g': normalized_rgb[:,:,1],
            'r_g_ratio': r_g_ratio,
            'g_b_ratio': g_b_ratio
        }
        
        return features

def create_lighting_comparison(original, corrected_images, method_names):
    """Create comparison visualization for different lighting corrections"""
    n_methods = len(corrected_images)
    fig, axes = plt.subplots(2, (n_methods + 1) // 2, figsize=(15, 8))
    axes = axes.flatten()
    
    # Original image
    axes[0].imshow(original)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Corrected images
    for i, (corrected, method_name) in enumerate(zip(corrected_images, method_names)):
        axes[i+1].imshow(corrected)
        axes[i+1].set_title(f'{method_name}')
        axes[i+1].axis('off')
    
    # Remove empty subplots
    for i in range(n_methods + 1, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    return fig

def main():
    st.set_page_config(page_title="Advanced Leaf Disease Detection", page_icon="🍃", layout="wide")
    
    st.title("🍃 Advanced Leaf Disease Detection Under Varying Lighting")
    st.markdown("""
    This app demonstrates advanced techniques for detecting leaf diseases under different lighting conditions
    using **Color Constancy Methods (CCM)**, **Generalized Least Squares (GLSM)**, and other normalization approaches.
    """)
    
    # Initialize detector
    detector = AdvancedDiseaseDetection()
    
    # Sidebar configuration
    st.sidebar.header("Lighting Normalization Methods")
    
    selected_methods = st.sidebar.multiselect(
        "Select normalization methods:",
        list(detector.lighting_methods.keys()),
        default=['gray_world', 'white_patch'],
        format_func=lambda x: {
            'gray_world': 'Gray World CCM',
            'white_patch': 'White Patch Retinex',
            'histogram_eq': 'Histogram Equalization',
            'glsm': 'GLSM Correction',
            'deep_learning': 'Deep Learning Norm'
        }[x]
    )
    
    # Advanced options
    use_invariant_features = st.sidebar.checkbox("Use lighting-invariant features", value=True)
    num_clusters = st.sidebar.slider("Number of clusters", 3, 8, 4)
    
    # File upload
    uploaded_file = st.file_uploader("Upload leaf image under different lighting", 
                                   type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        original_image = Image.open(uploaded_file)
        original_np = np.array(original_image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(original_image, use_column_width=True)
            
            # Display image statistics
            st.write("**Image Statistics:**")
            st.write(f"Mean RGB: {np.mean(original_np, axis=(0,1)).astype(int)}")
            st.write(f"Std RGB: {np.std(original_np, axis=(0,1)).astype(int)}")
        
        with col2:
            st.subheader("Lighting Normalization Results")
            
            # Apply selected normalization methods
            corrected_images = []
            method_names = []
            
            for method in selected_methods:
                try:
                    corrected = detector.lighting_methods[method](original_np)
                    corrected_images.append(corrected)
                    method_names.append(method)
                except Exception as e:
                    st.error(f"Error in {method}: {str(e)}")
            
            # Display comparison
            if corrected_images:
                comparison_fig = create_lighting_comparison(
                    original_np, corrected_images, method_names
                )
                st.pyplot(comparison_fig)
            
            # Process with best normalization (Gray World as default)
            if corrected_images:
                best_corrected = corrected_images[0]  # Use first method
                
                # Extract invariant features if enabled
                if use_invariant_features:
                    features = detector.invariant_color_features(best_corrected)
                    
                    st.subheader("Lighting-Invariant Features")
                    feature_fig, feature_axes = plt.subplots(2, 4, figsize=(15, 8))
                    feature_axes = feature_axes.flatten()
                    
                    for i, (name, feature) in enumerate(features.items()):
                        if i < len(feature_axes):
                            im = feature_axes[i].imshow(feature, cmap='viridis')
                            feature_axes[i].set_title(name)
                            feature_axes[i].axis('off')
                            plt.colorbar(im, ax=feature_axes[i])
                    
                    # Remove empty subplots
                    for i in range(len(features), len(feature_axes)):
                        feature_fig.delaxes(feature_axes[i])
                    
                    plt.tight_layout()
                    st.pyplot(feature_fig)
                
                # Perform disease detection
                with st.spinner("Analyzing for diseases..."):
                    # Convert to BGR for OpenCV
                    image_bgr = cv2.cvtColor(best_corrected, cv2.COLOR_RGB2BGR)
                    pixels = image_bgr.reshape(-1, 3)
                    
                    # K-means clustering
                    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
                    labels = kmeans.fit_predict(pixels)
                    
                    # Analyze clusters for disease indicators
                    colors = kmeans.cluster_centers_
                    unique, counts = np.unique(labels, return_counts=True)
                    
                    # Disease probability estimation
                    disease_indicators = analyze_disease_indicators(colors, counts)
                    
                    st.subheader("Disease Analysis Results")
                    
                    for indicator, probability in disease_indicators.items():
                        st.write(f"**{indicator}**: {probability:.1f}% probability")
                        
                        # Visual indicator
                        progress_value = probability / 100
                        st.progress(progress_value)
        
        # Technical explanations
        st.subheader("Technical Approach Explanation")
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("""
            **Color Constancy Methods (CCM):**
            - **Gray World**: Assumes average scene reflectance is gray
            - **White Patch**: Assumes brightest patch is white
            - **Histogram Equalization**: Enhances contrast in perceptual spaces
            - **GLSM**: Statistical modeling of lighting effects
            """)
            
            st.markdown("""
            **Why These Methods Work:**
            - Separate illumination from reflectance
            - Normalize color distributions
            - Preserve disease-related color patterns
            - Reduce lighting-dependent variations
            """)
        
        with col4:
            st.markdown("""
            **Lighting-Invariant Features:**
            - Color ratios (R/G, G/B)
            - Normalized RGB
            - HSV Hue channel
            - LAB a*b* components
            - Texture features
            """)
            
            st.markdown("""
            **Real-World Applications:**
            - Field conditions with varying sunlight
            - Greenhouse with artificial lighting
            - Laboratory with controlled illumination
            - Mobile phone cameras with auto-white balance
            """)

def analyze_disease_indicators(colors, counts):
    """Analyze color clusters for disease indicators"""
    total_pixels = np.sum(counts)
    disease_scores = {}
    
    for color, count in zip(colors, counts):
        percentage = (count / total_pixels) * 100
        
        # Convert to HSV for better analysis
        hsv_color = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv_color
        
        # Disease indicator rules
        if 20 <= h <= 35 and s > 60:  # Yellow range
            disease_scores['Chlorosis'] = disease_scores.get('Chlorosis', 0) + percentage * 0.8
        
        elif 10 <= h <= 25 and s > 40 and v < 150:  # Brown range
            disease_scores['Necrosis'] = disease_scores.get('Necrosis', 0) + percentage * 0.9
        
        elif v < 50 and s < 30:  # Black/dark areas
            disease_scores['Fungal Infection'] = disease_scores.get('Fungal Infection', 0) + percentage * 0.7
        
        elif s < 20 and v > 200:  # Pale/bleached areas
            disease_scores['Nutrient Deficiency'] = disease_scores.get('Nutrient Deficiency', 0) + percentage * 0.6
    
    return disease_scores

if __name__ == "__main__":
    main()
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

# ---------- Page config ----------
st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- CSS ----------
st.markdown("""
<style>
    .main-header {
        font-size: 2.6rem;
        color: #2E7D32;
        text-align: center;
        margin: 1.2rem 0 0.75rem 0;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.35rem;
        color: blue;
        margin: 0.25rem 0 0.5rem 0;
    }
    .disease-card { background:#fff3e0; padding:1rem; border-radius:8px; border-left:5px solid #FF9800; }
    .healthy-card { background:#e8f5e8; padding:1rem; border-radius:8px; border-left:5px solid #4CAF50; }
    .block-container { padding-top: 0.9rem !important; }
    .info-box {
        background: #ffffff !important;
        border: 2px solid #d9d9d9 !important;
        padding: 1.5rem !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15) !important;
        color: #333333 !important;
    }
    .info-box h4 {
        color: #2E7D32 !important;
        margin-top: 0 !important;
        margin-bottom: 0.8rem !important;
        font-weight: bold !important;
        font-size: 1.1rem !important;
    }
    .info-box ol { 
        margin: 0 0 1rem 1.25rem !important; 
        color: #333333 !important;
    }
    .info-box ul { 
        margin: 0 0 1rem 1.25rem !important; 
        color: #333333 !important;
    }
    .info-box li {
        margin-bottom: 0.5rem !important;
        line-height: 1.5 !important;
        color: #333333 !important;
    }
    .info-box b {
        color: #2E7D32 !important;
        font-weight: bold !important;
    }
    .blue-text {
        color: #1976D2 !important;
        font-weight: bold !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Overlay palette & helpers ----------
LEAF_GREEN  = (139, 195, 74)
GOLD_YELLOW = (255, 215, 0)
RUST_BROWN  = (161, 98, 40)
ALERT_RED   = (200, 0, 0)
SHADOW_BLUE = (100, 100, 255)  # For visualizing shadow areas

def blend_overlay(base: np.ndarray, mask: np.ndarray, color: tuple, alpha: float) -> np.ndarray:
    if base is None or mask is None or base.ndim != 3:
        return base
    m = (mask > 0).astype(np.float32)[..., None]
    a = alpha * m
    overlay = np.empty_like(base, dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    base_f = base.astype(np.float32)
    out = base_f * (1.0 - a) + overlay * a
    return out.astype(np.uint8)

# ---------- Shadow Removal Functions ----------
def detect_shadows_gradient(img):
    """
    Detect shadow regions using gradient and illumination analysis
    Returns shadow mask and shadow-corrected image
    """
    # Convert to LAB color space - better for illumination analysis
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Calculate gradient magnitude on luminance channel
    sobel_x = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    # Normalize gradient
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Analyze illumination (L channel) for shadow detection
    l_normalized = cv2.normalize(l_channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Shadows are typically low illumination with low gradient (smooth dark areas)
    shadow_candidates = (l_normalized < 100) & (gradient_magnitude < 30)
    
    # Refine shadow mask using morphological operations
    shadow_mask = shadow_candidates.astype(np.uint8) * 255
    
    # Remove small noise
    kernel = np.ones((3, 3), np.uint8)
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
    
    # Fill small holes in shadow regions
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)
    
    # Only keep larger shadow regions
    contours, _ = cv2.findContours(shadow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shadow_mask_clean = np.zeros_like(shadow_mask)
    for contour in contours:
        if cv2.contourArea(contour) > 100:  # Minimum shadow area
            cv2.fillPoly(shadow_mask_clean, [contour], 255)
    
    return shadow_mask_clean

def remove_shadows_illumination_correction(img, shadow_mask):
    """
    Remove shadows by correcting illumination in shadow regions
    """
    if np.sum(shadow_mask) == 0:
        return img.copy()
    
    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Create shadow correction mask
    shadow_correction = np.ones_like(l_channel, dtype=np.float32)
    
    # Get non-shadow areas for reference
    non_shadow_mask = (shadow_mask == 0)
    
    if np.any(non_shadow_mask):
        # Calculate average illumination in non-shadow areas
        avg_illumination = np.mean(l_channel[non_shadow_mask])
        
        # Boost illumination in shadow areas
        shadow_areas = (shadow_mask > 0)
        shadow_correction[shadow_areas] = 1.4  # Boost factor
        
        # Apply correction smoothly
        l_corrected = np.clip(l_channel.astype(np.float32) * shadow_correction, 0, 255).astype(np.uint8)
        
        # Merge channels and convert back to RGB
        lab_corrected = cv2.merge([l_corrected, a_channel, b_channel])
        corrected_img = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2RGB)
        
        return corrected_img
    
    return img.copy()

def advanced_shadow_removal(img):
    """
    Advanced shadow removal using multi-scale gradient analysis
    """
    # Detect shadows
    shadow_mask = detect_shadows_gradient(img)
    
    # Remove shadows
    shadow_corrected = remove_shadows_illumination_correction(img, shadow_mask)
    
    return shadow_corrected, shadow_mask

# ---------- Enhanced Dynamic Detection Functions ----------
def compute_gradient_features(img):
    """Compute gradient magnitude for texture analysis"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Sobel gradients
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Gradient magnitude
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return gradient_magnitude

def refined_color_thresholding(img, leaf_mask):
    """More precise color thresholding with validation"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    # Get leaf area statistics for validation
    leaf_area = cv2.bitwise_and(hsv, hsv, mask=leaf_mask)
    h, s, v = cv2.split(leaf_area)
    
    # Remove zeros for proper statistics
    h_nonzero = h[h > 0]
    s_nonzero = s[s > 0]
    v_nonzero = v[v > 0]
    
    if len(h_nonzero) == 0:
        return (np.zeros_like(leaf_mask), np.zeros_like(leaf_mask), 
                np.zeros_like(leaf_mask), np.zeros_like(leaf_mask))
    
    # Calculate leaf color statistics
    h_mean, h_std = np.mean(h_nonzero), np.std(h_nonzero)
    s_mean, s_std = np.mean(s_nonzero), np.std(s_nonzero)
    
    # HEALTHY: More restrictive green range
    healthy_lower = np.array([35, 60, 40])  # Higher saturation threshold
    healthy_upper = np.array([85, 255, 255])
    healthy_mask = cv2.inRange(hsv, healthy_lower, healthy_upper)
    healthy_mask = cv2.bitwise_and(healthy_mask, leaf_mask)
    
    # YELLOW: Early disease - more specific range
    yellow_lower = np.array([20, 40, 100])   # Narrower hue range, moderate saturation
    yellow_upper = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    yellow_mask = cv2.bitwise_and(yellow_mask, leaf_mask)
    
    # BROWN: Mid-stage disease - specific range
    brown_lower = np.array([5, 50, 20])     # Low value (dark), moderate saturation
    brown_upper = np.array([20, 255, 120])
    brown_mask = cv2.inRange(hsv, brown_lower, brown_upper)
    brown_mask = cv2.bitwise_and(brown_mask, leaf_mask)
    
    # BLACK: Late stage disease - very specific
    black_lower = np.array([0, 0, 0])
    black_upper = np.array([180, 255, 50])   # Very low value (dark)
    black_mask = cv2.inRange(hsv, black_lower, black_upper)
    black_mask = cv2.bitwise_and(black_mask, leaf_mask)
    
    # Clean up masks with morphological operations
    kernel_small = np.ones((2,2), np.uint8)
    kernel_medium = np.ones((3,3), np.uint8)
    
    healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_OPEN, kernel_medium)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel_small)
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel_small)
    black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel_small)
    
    # Remove small noise
    yellow_mask = remove_small_areas(yellow_mask, min_size=50)
    brown_mask = remove_small_areas(brown_mask, min_size=30)
    black_mask = remove_small_areas(black_mask, min_size=20)
    
    return healthy_mask, yellow_mask, brown_mask, black_mask

def remove_small_areas(mask, min_size=100):
    """Remove small isolated areas from mask"""
    if np.sum(mask) == 0:
        return mask
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create new mask with only large enough contours
    clean_mask = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) >= min_size:
            cv2.fillPoly(clean_mask, [contour], 255)
    
    return clean_mask

def validate_disease_masks(healthy_mask, yellow_mask, brown_mask, black_mask, leaf_mask):
    """Validate and correct disease masks to ensure they don't overlap excessively with healthy areas"""
    
    total_leaf = np.sum(leaf_mask > 0)
    if total_leaf == 0:
        return yellow_mask, brown_mask, black_mask
    
    # Calculate areas
    healthy_area = np.sum(healthy_mask > 0)
    yellow_area = np.sum(yellow_mask > 0)
    brown_area = np.sum(brown_mask > 0)
    black_area = np.sum(black_mask > 0)
    
    # If disease areas are too large relative to healthy area, be more conservative
    total_disease = yellow_area + brown_area + black_area
    healthy_ratio = healthy_area / total_leaf if total_leaf > 0 else 0
    
    # If we have good healthy area but too much disease, scale back
    if healthy_ratio > 0.3 and total_disease > healthy_area * 2:
        # Reduce disease masks
        yellow_mask = cv2.erode(yellow_mask, np.ones((3,3), np.uint8), iterations=1)
        brown_mask = cv2.erode(brown_mask, np.ones((3,3), np.uint8), iterations=1)
        black_mask = cv2.erode(black_mask, np.ones((3,3), np.uint8), iterations=1)
    
    return yellow_mask, brown_mask, black_mask

def enhanced_background_removal(img):
    """Improved background removal"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Method 1: Edge-based
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3,3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=3)  # Increased iterations
    edges_dilated = cv2.morphologyEx(edges_dilated, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [largest_contour], 255)
        
        # Fill holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))
    else:
        # Fallback: use simple thresholding
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return mask

# ---------- Utilities ----------
def add_white_border(img: np.ndarray, thickness: int = 8) -> np.ndarray:
    if img is None:
        return img
    if img.ndim == 2:
        return cv2.copyMakeBorder(img, thickness, thickness, thickness, thickness,
                                  borderType=cv2.BORDER_CONSTANT, value=255)
    else:
        return cv2.copyMakeBorder(img, thickness, thickness, thickness, thickness,
                                  borderType=cv2.BORDER_CONSTANT, value=[255, 255, 255])

@st.cache_data
def load_and_resize_image(uploaded_file, max_size=800):
    image = Image.open(uploaded_file)
    if image.mode != "RGB":
        image = image.convert("RGB")
    img = np.array(image).astype(np.uint8)
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    return img

def analyze_leaf_disease_with_shadow_removal(img):
    """Enhanced analysis with shadow removal"""
    try:
        # Step 1: Remove shadows first
        shadow_corrected_img, shadow_mask = advanced_shadow_removal(img)
        
        # Step 2: Enhanced background removal on shadow-corrected image
        leaf_mask = enhanced_background_removal(shadow_corrected_img)
        
        # Step 3: Refined color thresholding on shadow-corrected image
        healthy_mask, yellow_mask, brown_mask, black_mask = refined_color_thresholding(shadow_corrected_img, leaf_mask)
        
        # Step 4: Validate disease masks
        yellow_mask, brown_mask, black_mask = validate_disease_masks(
            healthy_mask, yellow_mask, brown_mask, black_mask, leaf_mask
        )
        
        # Calculate percentages
        total_leaf = int(np.sum(leaf_mask > 0))
        if total_leaf > 0:
            healthy_pct = (np.sum(healthy_mask > 0) / total_leaf) * 100
            yellow_pct = (np.sum(yellow_mask > 0) / total_leaf) * 100
            brown_pct = (np.sum(brown_mask > 0) / total_leaf) * 100
            black_pct = (np.sum(black_mask > 0) / total_leaf) * 100
            diseased_pct = yellow_pct + brown_pct + black_pct
        else:
            healthy_pct = diseased_pct = yellow_pct = brown_pct = black_pct = 0.0
        
        # Visualization - show shadow areas and corrected image
        result_original = img.copy()
        result_corrected = shadow_corrected_img.copy()
        
        # Add shadow visualization to original
        result_original = blend_overlay(result_original, shadow_mask, SHADOW_BLUE, alpha=0.4)
        
        # Add disease visualization to corrected image
        result_corrected = blend_overlay(result_corrected, healthy_mask, LEAF_GREEN, alpha=0.45)
        result_corrected = blend_overlay(result_corrected, yellow_mask, GOLD_YELLOW, alpha=0.70)
        result_corrected = blend_overlay(result_corrected, brown_mask, RUST_BROWN, alpha=0.70)
        result_corrected = blend_overlay(result_corrected, black_mask, ALERT_RED, alpha=0.70)
        
        return {
            'healthy_percent': healthy_pct,
            'diseased_percent': diseased_pct,
            'yellow_percent': yellow_pct,
            'brown_percent': brown_pct,
            'black_percent': black_pct,
            'total_leaf_area': total_leaf,
            'original_image': img,
            'shadow_corrected_image': shadow_corrected_img,
            'result_image_original': result_original,  # Original with shadow overlay
            'result_image_corrected': result_corrected,  # Corrected with disease overlay
            'leaf_mask': leaf_mask,
            'healthy_mask': healthy_mask,
            'yellow_mask': yellow_mask,
            'brown_mask': brown_mask,
            'black_mask': black_mask,
            'shadow_mask': shadow_mask
        }
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        import traceback
        st.error(f"Detailed error: {traceback.format_exc()}")
        return None

def analyze_leaf_disease_basic(img):
    """Original basic analysis method without shadow removal"""
    try:
        # Simple background removal
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((3,3), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            leaf_mask = np.ones(gray.shape, dtype=np.uint8)*255
        else:
            largest = max(contours, key=cv2.contourArea)
            leaf_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillPoly(leaf_mask, [largest], 255)

        # Basic HSV detection
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Healthy areas
        healthy_mask = cv2.inRange(hsv, np.array([35,40,40]), np.array([85,255,255]))
        healthy_mask = cv2.bitwise_and(healthy_mask, leaf_mask)
        
        # Yellow areas
        yellow_mask = cv2.inRange(hsv, np.array([20,50,100]), np.array([35,255,255]))
        yellow_mask = cv2.bitwise_and(yellow_mask, leaf_mask)
        
        # Brown areas
        brown_mask = cv2.inRange(hsv, np.array([5,50,20]), np.array([20,255,120]))
        brown_mask = cv2.bitwise_and(brown_mask, leaf_mask)
        
        # Black areas
        black_mask = cv2.inRange(hsv, np.array([0,0,0]), np.array([180,255,50]))
        black_mask = cv2.bitwise_and(black_mask, leaf_mask)
        
        # Clean up
        kernel = np.ones((2,2), np.uint8)
        healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_OPEN, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
        
        # Calculate percentages
        total_leaf = int(np.sum(leaf_mask > 0))
        if total_leaf > 0:
            healthy_pct = (np.sum(healthy_mask > 0) / total_leaf) * 100
            yellow_pct = (np.sum(yellow_mask > 0) / total_leaf) * 100
            brown_pct = (np.sum(brown_mask > 0) / total_leaf) * 100
            black_pct = (np.sum(black_mask > 0) / total_leaf) * 100
            diseased_pct = yellow_pct + brown_pct + black_pct
        else:
            healthy_pct = diseased_pct = yellow_pct = brown_pct = black_pct = 0.0
        
        # Visualization
        result = img.copy()
        result = blend_overlay(result, healthy_mask, LEAF_GREEN, alpha=0.45)
        result = blend_overlay(result, yellow_mask, GOLD_YELLOW, alpha=0.70)
        result = blend_overlay(result, brown_mask, RUST_BROWN, alpha=0.70)
        result = blend_overlay(result, black_mask, ALERT_RED, alpha=0.70)
        
        return {
            'healthy_percent': healthy_pct,
            'diseased_percent': diseased_pct,
            'yellow_percent': yellow_pct,
            'brown_percent': brown_pct,
            'black_percent': black_pct,
            'total_leaf_area': total_leaf,
            'result_image': result,
            'leaf_mask': leaf_mask,
            'healthy_mask': healthy_mask,
            'yellow_mask': yellow_mask,
            'brown_mask': brown_mask,
            'black_mask': black_mask
        }
    except Exception as e:
        st.error(f"Error in basic analysis: {str(e)}")
        return None

def get_disease_status(diseased, yellow, brown, black):
    if diseased < 1:
        return "Healthy", "🟢", "Leaf appears healthy. Continue regular care and monitoring."
    elif black > 5:
        return "Critical", "🔴", "Severe disease detected. Immediate intervention required. Consider removing affected areas and applying appropriate treatment."
    elif brown > 10:
        return "Severe", "🟠", "Significant disease progression. Apply targeted treatment and monitor closely."
    elif brown > 3 or yellow > 15:
        return "Moderate", "🟡", "Moderate disease symptoms detected. Begin treatment and increase monitoring frequency."
    elif yellow > 3:
        return "Mild", "🟡", "Early disease symptoms detected. Begin preventive measures and monitor regularly."
    else:
        return "Minimal", "🟢", "Very minimal symptoms. Continue current care routine with regular monitoring."

# ---------- App ----------
def main():
    st.markdown('<h1 class="main-header">🍃 Advanced Leaf Disease Detection</h1>', unsafe_allow_html=True)
    st.markdown('<h3 class="sub-header">With Gradient-Based Shadow Removal</h3>', unsafe_allow_html=True)

    if 'analysis_results' not in st.session_state:
        st.session_state['analysis_results'] = None
    if 'original_image' not in st.session_state:
        st.session_state['original_image'] = None

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<h2 class="sub-header">📤 Upload Leaf Image</h2>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'],
            help="Upload a clear image of a leaf for disease analysis"
        )

        if uploaded_file is not None:
            preview = Image.open(uploaded_file)
            if preview.mode != "RGB":
                preview = preview.convert("RGB")
            preview_np = np.array(preview).astype(np.uint8)
            st.image(add_white_border(preview_np, thickness=8), caption="Uploaded Leaf", use_container_width=True)

            # Method selection
            method = st.radio(
                "Detection Method:",
                ["Advanced (Shadow Removal + Enhanced)", "Basic (Standard Analysis)"],
                help="Advanced method removes shadows first for more accurate disease detection"
            )

            if st.button("🔬 Analyze Leaf Disease", type="primary", use_container_width=True):
                with st.spinner("Analyzing leaf disease..."):
                    img = load_and_resize_image(uploaded_file)
                    
                    if method == "Advanced (Shadow Removal + Enhanced)":
                        results = analyze_leaf_disease_with_shadow_removal(img)
                    else:
                        results = analyze_leaf_disease_basic(img)
                    
                    if results:
                        st.session_state['analysis_results'] = results
                        st.session_state['original_image'] = img
                        st.success("✅ Analysis completed successfully!")
                    else:
                        st.error("❌ Analysis failed. Please try a different image.")

    with col2:
        results = st.session_state.get('analysis_results')
        original_img = st.session_state.get('original_image')

        if results is not None and original_img is not None:
            st.markdown('<h2 class="sub-header">📊 Analysis Results</h2>', unsafe_allow_html=True)

            status, color, recommendation = get_disease_status(
                results['diseased_percent'],
                results['yellow_percent'],
                results['brown_percent'],
                results['black_percent']
            )
            st.markdown(f"### {color} Disease Status: **{status}**")

            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("🌿 Healthy", f"{results['healthy_percent']:.1f}%")
            with c2: st.metric("🟡 Yellow",  f"{results['yellow_percent']:.1f}%")
            with c3: st.metric("🟤 Brown",   f"{results['brown_percent']:.1f}%")
            with c4: st.metric("⚫ Black",   f"{results['black_percent']:.1f}%")

            st.markdown("### Disease Severity")
            st.progress(min(results['diseased_percent']/100, 1.0))
            st.markdown(f"**Total Disease Coverage: {results['diseased_percent']:.1f}%**")

            if results['diseased_percent'] > 1:
                st.markdown('<div class="disease-card">', unsafe_allow_html=True)
                st.markdown(f"**💡 Recommendation:** {recommendation}")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="healthy-card">', unsafe_allow_html=True)
                st.markdown(f"**💡 Recommendation:** {recommendation}")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### 🖼️ Visual Analysis")
            
            if 'shadow_corrected_image' in results:
                # Advanced method with shadow removal
                v1, v2, v3 = st.columns(3)
                with v1:
                    st.markdown("**Original with Shadows**")
                    st.image(add_white_border(results['result_image_original'], thickness=8), 
                            use_container_width=True, caption="Blue areas = detected shadows")
                with v2:
                    st.markdown("**Shadow-Corrected**")
                    st.image(add_white_border(results['shadow_corrected_image'], thickness=8), 
                            use_container_width=True, caption="After shadow removal")
                with v3:
                    st.markdown("**Disease Analysis**")
                    st.image(add_white_border(results['result_image_corrected'], thickness=8), 
                            use_container_width=True, caption="Disease detection on corrected image")
            else:
                # Basic method
                v1, v2 = st.columns(2)
                with v1:
                    st.markdown("**Original Leaf**")
                    st.image(add_white_border(original_img, thickness=8), use_container_width=True)
                with v2:
                    st.markdown("**Disease Analysis Result**")
                    st.image(add_white_border(results['result_image'], thickness=8), use_container_width=True)

            with st.expander("🔍 Detailed Analysis Breakdown"):
                st.markdown("#### Color-based Detection")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown("**Healthy Areas**")
                    st.image(add_white_border(results['healthy_mask'], thickness=8), use_container_width=True, clamp=True)
                with col2:
                    st.markdown("**Yellow Spots**")
                    st.image(add_white_border(results['yellow_mask'], thickness=8), use_container_width=True, clamp=True)
                with col3:
                    st.markdown("**Brown Spots**")
                    st.image(add_white_border(results['brown_mask'], thickness=8), use_container_width=True, clamp=True)
                with col4:
                    st.markdown("**Black Spots**")
                    st.image(add_white_border(results['black_mask'], thickness=8), use_container_width=True, clamp=True)
                
                if 'shadow_mask' in results:
                    st.markdown("#### Shadow Analysis")
                    st.image(add_white_border(results['shadow_mask'], thickness=8), use_container_width=True, clamp=True,
                            caption="Detected shadow areas (removed before disease analysis)")

                st.markdown("### 📈 Technical Details")
                st.markdown(f"""
                - **Total Leaf Area:** {results['total_leaf_area']:,} pixels
                - **Healthy Tissue:** {results['healthy_percent']:.2f}% ({int(np.sum(results['healthy_mask']>0)):,} pixels)
                - **Yellow Spots (Chlorosis):** {results['yellow_percent']:.2f}% ({int(np.sum(results['yellow_mask']>0)):,} pixels)
                - **Brown Spots (Necrosis):** {results['brown_percent']:.2f}% ({int(np.sum(results['brown_mask']>0)):,} pixels)
                - **Black Spots (Severe):** {results['black_percent']:.2f}% ({int(np.sum(results['black_mask']>0)):,} pixels)
                """)

        else:
            st.markdown('<h2 class="sub-header">📋 Instructions</h2>', unsafe_allow_html=True)
            with st.container():
                st.markdown("""
                <div class="info-box">
                  <h4>🚀 <span class="blue-text">Advanced Shadow Removal Features</span></h4>
                  <ul>
                    <li><b>Gradient-Based Shadow Detection:</b> Uses Sobel operators to find low-illumination, low-gradient areas</li>
                    <li><b>LAB Color Space Analysis:</b> Separates illumination from color information for better shadow detection</li>
                    <li><b>Illumination Correction:</b> Boosts lighting in shadow areas while preserving color accuracy</li>
                    <li><b>Multi-Stage Processing:</b> Removes shadows first, then performs disease analysis on corrected image</li>
                  </ul>
                  
                  <h4>🎯 <span class="blue-text">When to Use Advanced Method</span></h4>
                  <ul>
                    <li>Images with strong shadows or uneven lighting</li>
                    <li>Outdoor photos with natural lighting variations</li>
                    <li>When shadow areas might be mistaken for disease</li>
                    <li>For highest accuracy in challenging lighting conditions</li>
                  </ul>
                  
                  <h4>📸 <span class="blue-text">Image Guidelines</span></h4>
                  <ul>
                    <li>Advanced method works best with slightly shadowed images</li>
                    <li>Both methods benefit from clear, focused leaf images</li>
                    <li>Plain backgrounds improve background removal accuracy</li>
                  </ul>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='text-align:center;color:#666;'>🍃 Advanced Leaf Disease Detection | Gradient-Based Shadow Removal + Color Analysis</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()

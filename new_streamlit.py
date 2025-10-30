import streamlit as st
import cv2
import numpy as np
from PIL import Image


# ---------- Page config ----------
st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="collapsed"  # hide sidebar; no instructions there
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
    .info-box { background: #ffffff !important; border: 2px solid #d9d9d9 !important; padding: 1.5rem !important; border-radius: 10px !important; box-shadow: 0 2px 8px rgba(0,0,0,0.15) !important; color: #333333 !important; }
    .info-box h4 { color: #2E7D32 !important; margin-top: 0 !important; margin-bottom: 0.8rem !important; font-weight: bold !important; font-size: 1.1rem !important; }
    .info-box ol { margin: 0 0 1rem 1.25rem !important; color: #333333 !important; }
    .info-box ul { margin: 0 0 1rem 1.25rem !important; color: #333333 !important; }
    .info-box li { margin-bottom: 0.5rem !important; line-height: 1.5 !important; color: #333333 !important; }
    .info-box b { color: #2E7D32 !important; font-weight: bold !important; }
    .blue-text { color: #1976D2 !important; font-weight: bold !important; }
</style>
""", unsafe_allow_html=True)

# ---------- Overlay palette & helpers ----------
LEAF_GREEN  = (139, 195, 74)
GOLD_YELLOW = (255, 215, 0)
RUST_BROWN  = (161, 98, 40)
ALERT_RED   = (200, 0, 0)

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

# ---------- Utilities ----------
def add_white_border(img: np.ndarray, thickness: int = 8) -> np.ndarray:
    if img is None:
        return img
    if img.ndim == 2:
        return cv2.copyMakeBorder(img, thickness, thickness, thickness, thickness, borderType=cv2.BORDER_CONSTANT, value=255)
    else:
        return cv2.copyMakeBorder(img, thickness, thickness, thickness, thickness, borderType=cv2.BORDER_CONSTANT, value=[255, 255, 255])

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

def simple_background_removal(img):
    """Enhanced background removal with better leaf detection"""
    # Convert to different color spaces for better segmentation
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)
    
    # Method 1: HSV-based green detection (broader range for diseased leaves)
    green_hsv = cv2.inRange(hsv, np.array([25, 20, 20]), np.array([90, 255, 255]))
    
    # Method 2: LAB color space (exclude very red/magenta areas)
    green_lab = cv2.inRange(a, 0, 140)
    
    # Method 3: Exclude very bright/white areas
    white_mask = cv2.inRange(img, np.array([240, 240, 240]), np.array([255, 255, 255]))
    bright_mask = cv2.inRange(v, 200, 255)
    
    # Method 4: Edge-based detection
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3,3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=2)
    
    # Combine methods
    leaf_mask = cv2.bitwise_or(green_hsv, green_lab)
    leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(white_mask))
    leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(bright_mask))
    
    # Use edges to refine boundaries
    leaf_mask = cv2.bitwise_or(leaf_mask, edges_dilated)
    
    # Clean up the mask
    kernel_clean = np.ones((5,5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel_clean)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel_clean)
    
    # Fill holes
    kernel_fill = np.ones((15, 15), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel_fill)
    
    # Find contours and get the largest one (main leaf)
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback: return a mask covering most of the image
        h, w = img.shape[:2]
        fallback_mask = np.zeros((h, w), dtype=np.uint8)
        # Create a central rectangle as fallback
        margin = min(h, w) // 10
        cv2.rectangle(fallback_mask, (margin, margin), (w-margin, h-margin), 255, -1)
        return fallback_mask
    
    # Get the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Create final mask
    final_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillPoly(final_mask, [largest_contour], 255)
    
    # Additional refinement: ensure we have a reasonable leaf shape
    # Check if the mask area is reasonable (not too small or too large)
    mask_area = np.sum(final_mask > 0)
    total_area = final_mask.shape[0] * final_mask.shape[1]
    
    if mask_area < total_area * 0.05:  # If mask is too small
        # Use a more generous approach
        h, w = img.shape[:2]
        margin = min(h, w) // 8
        final_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(final_mask, (margin, margin), (w-margin, h-margin), 255, -1)
    
    return final_mask

def detect_healthy_areas(img, leaf_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mature_green = cv2.inRange(hsv, np.array([35,40,40]), np.array([85,255,255]))
    light_green  = cv2.inRange(hsv, np.array([35,15,60]), np.array([85,80,255]))
    pale_green   = cv2.inRange(hsv, np.array([30,10,100]), np.array([90,60,255]))
    all_green = cv2.bitwise_or(cv2.bitwise_or(mature_green, light_green), pale_green)
    healthy = cv2.bitwise_and(all_green, leaf_mask)
    kernel = np.ones((3,3), np.uint8)
    healthy = cv2.morphologyEx(healthy, cv2.MORPH_OPEN, kernel)
    healthy = cv2.morphologyEx(healthy, cv2.MORPH_CLOSE, kernel)
    return healthy

def detect_diseased_areas(img, leaf_mask, healthy_mask):
    diseased = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(healthy_mask))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    light_areas  = cv2.inRange(hsv, np.array([20,0,180]), np.array([100,50,255]))
    bright_areas = cv2.inRange(v, 200, 255)
    exclude = cv2.bitwise_or(light_areas, bright_areas)
    diseased = cv2.bitwise_and(diseased, cv2.bitwise_not(exclude))
    leaf_interior = cv2.erode(leaf_mask, np.ones((8,8), np.uint8), iterations=1)
    diseased = cv2.bitwise_and(diseased, leaf_interior)
    diseased = cv2.morphologyEx(diseased, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
    return diseased

def classify_disease_severity(img, diseased_mask):
    if np.sum(diseased_mask) == 0:
        z = np.zeros_like(diseased_mask)
        return z, z, z
    
    # Convert to different color spaces for better detection
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)
    
    interior = cv2.erode(diseased_mask, np.ones((3,3), np.uint8), iterations=1)
    
    # Very restrictive yellow detection (chlorosis) - avoid sky blue
    # Yellow in HSV: hue 25-35, saturation 60+, value 100+ (very restrictive)
    yellow_hsv = cv2.inRange(hsv, np.array([25,60,100]), np.array([35,255,255]))
    # Also check LAB color space for yellow (very restrictive)
    yellow_lab = cv2.inRange(b, 160, 255)  # Very high threshold for yellow
    yellow = cv2.bitwise_or(yellow_hsv, yellow_lab)
    yellow = cv2.bitwise_and(yellow, interior)
    
    # Exclude very bright areas (sky/background) and blue-ish areas
    bright_areas = cv2.inRange(v, 180, 255)
    blue_areas = cv2.inRange(hsv, np.array([100, 30, 30]), np.array([130, 255, 255]))  # Blue hue range
    yellow = cv2.bitwise_and(yellow, cv2.bitwise_not(bright_areas))
    yellow = cv2.bitwise_and(yellow, cv2.bitwise_not(blue_areas))
    
    # More aggressive brown detection (necrosis)
    # Brown in HSV: hue 5-30, saturation 30+, value 20-200 (more inclusive)
    brown_hsv = cv2.inRange(hsv, np.array([5,30,20]), np.array([30,255,200]))
    # Also check LAB for brown (more inclusive)
    brown_lab = cv2.inRange(a, 0, 150)  # More inclusive for brown
    # Additional RGB brown detection
    brown_rgb = cv2.inRange(img, np.array([40, 20, 10]), np.array([180, 120, 100]))
    brown = cv2.bitwise_or(brown_hsv, brown_lab)
    brown = cv2.bitwise_or(brown, brown_rgb)
    brown = cv2.bitwise_and(brown, interior)
    
    # Exclude bright areas from brown detection
    brown = cv2.bitwise_and(brown, cv2.bitwise_not(bright_areas))
    
    # More aggressive black detection (severe necrosis)
    # Very dark areas in multiple color spaces
    black_v = cv2.inRange(v, 0, 80)  # More inclusive for black
    black_l = cv2.inRange(l, 0, 80)  # More inclusive for black
    # Additional dark brown detection
    black_brown = cv2.inRange(hsv, np.array([0, 40, 0]), np.array([25, 255, 80]))
    black = cv2.bitwise_or(black_v, black_l)
    black = cv2.bitwise_or(black, black_brown)
    black = cv2.bitwise_and(black, interior)
    
    # Exclude bright areas from black detection
    black = cv2.bitwise_and(black, cv2.bitwise_not(bright_areas))
    
    # Fallback detection if no brown or black detected
    if np.sum(brown) == 0 and np.sum(black) == 0:
        # Use grayscale for dark area detection
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        dark_areas = cv2.inRange(gray, 0, 120)  # Dark areas
        dark_areas = cv2.bitwise_and(dark_areas, interior)
        
        # Split into brown and black
        very_dark = cv2.inRange(gray, 0, 60)  # Very dark = black
        medium_dark = cv2.bitwise_and(dark_areas, cv2.bitwise_not(very_dark))  # Medium dark = brown
        
        black = cv2.bitwise_or(black, very_dark)
        brown = cv2.bitwise_or(brown, medium_dark)
    
    # Ensure no overlap between classifications
    yellow = cv2.bitwise_and(yellow, cv2.bitwise_not(brown))
    yellow = cv2.bitwise_and(yellow, cv2.bitwise_not(black))
    brown = cv2.bitwise_and(brown, cv2.bitwise_not(black))
    
    # Clean up with morphological operations
    kernel = np.ones((3,3), np.uint8)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel)
    brown = cv2.morphologyEx(brown, cv2.MORPH_OPEN, kernel)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, kernel)
    
    return yellow, brown, black

def analyze_leaf_disease(img):
    try:
        leaf_mask = simple_background_removal(img)
        healthy_mask = detect_healthy_areas(img, leaf_mask)
        diseased_mask = detect_diseased_areas(img, leaf_mask, healthy_mask)
        yellow_mask, brown_mask, black_mask = classify_disease_severity(img, diseased_mask)

        total_leaf = int(np.sum(leaf_mask > 0))
        healthy_area = int(np.sum(healthy_mask > 0))
        yellow_area  = int(np.sum(yellow_mask > 0))
        brown_area   = int(np.sum(brown_mask > 0))
        black_area   = int(np.sum(black_mask > 0))
        total_dis    = yellow_area + brown_area + black_area

        if total_leaf > 0:
            healthy_pct  = (healthy_area / total_leaf) * 100
            diseased_pct = (total_dis    / total_leaf) * 100
            yellow_pct   = (yellow_area  / total_leaf) * 100
            brown_pct    = (brown_area   / total_leaf) * 100
            black_pct    = (black_area   / total_leaf) * 100
        else:
            healthy_pct = diseased_pct = yellow_pct = brown_pct = black_pct = 0.0

        result = img.copy()
        result = blend_overlay(result, healthy_mask, LEAF_GREEN,  alpha=0.45)
        result = blend_overlay(result, yellow_mask, GOLD_YELLOW, alpha=0.70)
        result = blend_overlay(result, brown_mask,  RUST_BROWN,  alpha=0.70)
        result = blend_overlay(result, black_mask,  ALERT_RED,   alpha=0.70)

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
            'diseased_mask': diseased_mask,
            'yellow_mask': yellow_mask,
            'brown_mask': brown_mask,
            'black_mask': black_mask
        }
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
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

def create_segmented_image(original_img, results):
    """
    Create a segmented image with colored borders and edge detection.
    - Black spots: Red borders
    - Brown spots: Orange borders  
    - Yellow spots: Blue borders
    - Edge detection: White edges
    """
    # Start with original image
    segmented_img = original_img.astype(np.uint8).copy()
    
    # Add edge detection first
    gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    # Overlay edges in white
    segmented_img = cv2.addWeighted(segmented_img, 0.8, edges_colored, 0.2, 0)
    
    # Get masks
    black_mask = results['black_mask'].astype(np.uint8)
    brown_mask = results['brown_mask'].astype(np.uint8)
    yellow_mask = results['yellow_mask'].astype(np.uint8)
    
    # Draw colored borders for disease areas
    border_thickness = 2
    
    # Black spots - Red borders (highest priority)
    if np.sum(black_mask) > 0:
        contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 5:
                cv2.drawContours(segmented_img, [contour], -1, (0, 0, 255), border_thickness)  # Red
    
    # Brown spots - Orange borders
    if np.sum(brown_mask) > 0:
        contours, _ = cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 10:
                cv2.drawContours(segmented_img, [contour], -1, (0, 165, 255), border_thickness)  # Orange
    
    # Yellow spots - Blue borders
    if np.sum(yellow_mask) > 0:
        contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 15:
                cv2.drawContours(segmented_img, [contour], -1, (255, 0, 0), border_thickness)  # Blue
    
    return segmented_img


# ---------- App ----------
def main():
    st.markdown('<h1 class="main-header">🍃 Leaf Disease Detection System</h1>', unsafe_allow_html=True)

    # Session state
    if 'analysis_results' not in st.session_state:
        st.session_state['analysis_results'] = None
    if 'original_image' not in st.session_state:
        st.session_state['original_image'] = None

    # Two-column layout (left: upload, right: instructions or results)
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<h2 class="sub-header">📤 Upload Leaf Image</h2>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'],
            help="Upload a clear image of a leaf for disease analysis"
        )

        if uploaded_file is not None:
            # Preview
            preview = Image.open(uploaded_file)
            if preview.mode != "RGB":
                preview = preview.convert("RGB")
            preview_np = np.array(preview).astype(np.uint8)
            st.image(add_white_border(preview_np, thickness=8), caption="Uploaded Leaf", use_container_width=True)

            # Analyze button
            if st.button("🔬 Analyze Leaf Disease", type="primary", use_container_width=True):
                with st.spinner("Analyzing leaf disease..."):
                    img = load_and_resize_image(uploaded_file)
                    results = analyze_leaf_disease(img)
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
            v1, v2 = st.columns(2)
            with v1:
                st.markdown("**Original Leaf**")
                st.image(add_white_border(original_img, thickness=8), use_container_width=True)
            with v2:
                st.markdown("**Disease Analysis Result (with Overlay)**")
                st.image(add_white_border(results['result_image'], thickness=8), use_container_width=True)

            with st.expander("🔍 Detailed Analysis Breakdown"):
                # Create segmented image with colored borders
                segmented_img = create_segmented_image(original_img, results)
                
                st.markdown("**Segmented Analysis (Colored Borders on Original Image)**")
                st.image(add_white_border(segmented_img, thickness=4), use_container_width=True)
                
                # Show legend
                st.markdown("**Legend:**")
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.markdown("🔵 **Yellow Spots** - Blue borders")
                with col2:
                    st.markdown("🟠 **Brown Spots** - Orange borders")
                with col3:
                    st.markdown("🔴 **Black Spots** - Red borders")
                with col4:
                    st.markdown("⚪ **Edge Detection** - White edges")
                with col5:
                    st.markdown("🟢 **Healthy Areas** - Green overlay")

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
                  <h4>🚀 <span class="blue-text">Quick Start Guide</span></h4>
                  <ol>
                    <li><span class="blue-text">Upload</span> a clear, well-lit image of a single leaf using the panel on the left.</li>
                    <li>Click <span class="blue-text">"Analyze Leaf Disease"</span> to start the analysis.</li>
                    <li>Review the results: <i>Disease Status</i>, percentage metrics, and visual overlays.</li>
                    <li>Use the <i>Detailed Analysis Breakdown</i> (expandable) to see masks and technical stats.</li>
                  </ol>
                  
                  <h4>📸 <span class="blue-text">Image Guidelines for Best Results</span></h4>
                  <ul>
                    <li><span class="blue-text">Lighting:</span> Use natural daylight or bright, even lighting — avoid shadows and harsh flash.</li>
                    <li><span class="blue-text">Background:</span> Plain, contrasting background (white/light colored works best).</li>
                    <li><span class="blue-text">Positioning:</span> Lay the leaf flat and center it in the frame.</li>
                    <li><span class="blue-text">Focus:</span> Ensure the entire leaf is in sharp focus with clear details.</li>
                    <li><span class="blue-text">Size:</span> Leaf should fill most of the frame without being cut off.</li>
                    <li><span class="blue-text">Quality:</span> Use high resolution images (minimum 800×600 px recommended).</li>
                  </ul>
                </div>
                """, unsafe_allow_html=True)

    # Minimal footer
    st.markdown("---")
    st.markdown("<div style='text-align:center;color:#666;'>🍃 Leaf Disease Detection System | Powered by Computer Vision & OpenCV</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
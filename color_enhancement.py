import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, filters, measure, morphology

def enhance_yellow_to_dark_yellow(rgb_img):
    """
    Enhance yellow areas to make them darker yellow for better detection.
    Uses HSV color space to identify and modify yellow regions.
    """
    # Convert to HSV
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    
    # Define yellow range in HSV (yellow is around 30 degrees on hue wheel)
    # Yellow: H=15-45, S=50-255, V=50-255
    yellow_lower = np.array([15, 50, 50])
    yellow_upper = np.array([45, 255, 255])
    
    # Create mask for yellow areas
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    
    # Enhance yellow areas by:
    # 1. Reducing brightness (V channel) to make them darker
    # 2. Increasing saturation (S channel) to make them more vibrant
    v_enhanced = v.copy().astype(np.float32)
    s_enhanced = s.copy().astype(np.float32)
    
    # Apply enhancement only to yellow areas
    yellow_pixels = yellow_mask > 0
    
    # Make yellow darker by reducing V channel by 30-50%
    v_enhanced[yellow_pixels] = v_enhanced[yellow_pixels] * 0.6
    
    # Increase saturation to make yellow more vibrant
    s_enhanced[yellow_pixels] = np.minimum(s_enhanced[yellow_pixels] * 1.3, 255)
    
    # Reconstruct HSV and convert back to RGB
    hsv_enhanced = cv2.merge([h, s_enhanced.astype(np.uint8), v_enhanced.astype(np.uint8)])
    rgb_enhanced = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)
    
    return rgb_enhanced, yellow_mask

def enhance_brown_to_black(rgb_img):
    """
    Convert dark brown areas to black for better detection.
    Uses LAB color space for more accurate brown detection.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    
    # Brown areas typically have:
    # - Low to medium L (lightness)
    # - High A values (reddish)
    # - Low B values (not very yellow/blue)
    
    # Define brown range in LAB
    # Adjust these values based on your specific images
    brown_mask = (
        (L >= 20) & (L <= 80) &  # Not too dark, not too light
        (A >= 120) & (A <= 170) &  # Reddish component
        (B >= 110) & (B <= 160)   # Some yellow component but not too much
    ).astype(np.uint8)
    
    # Morphological operations to clean up the mask
    kernel = np.ones((3, 3), np.uint8)
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_CLOSE, kernel)
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel)
    
    # Convert brown areas to black
    rgb_enhanced = rgb_img.copy()
    rgb_enhanced[brown_mask > 0] = [0, 0, 0]  # Set to black
    
    return rgb_enhanced, brown_mask

def enhanced_lesion_detection(rgb_img, leaf_mask=None):
    """
    Enhanced lesion detection with improved color processing.
    """
    # Step 1: Enhance yellow areas to dark yellow
    rgb_yellow_enhanced, yellow_mask = enhance_yellow_to_dark_yellow(rgb_img)
    
    # Step 2: Convert brown areas to black
    rgb_final, brown_mask = enhance_brown_to_black(rgb_yellow_enhanced)
    
    # Step 3: Convert to LAB for lesion detection
    lab = cv2.cvtColor(rgb_final, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    
    # Apply leaf mask if provided
    if leaf_mask is not None:
        L = cv2.bitwise_and(L, L, mask=leaf_mask)
        A = cv2.bitwise_and(A, A, mask=leaf_mask)
        B = cv2.bitwise_and(B, B, mask=leaf_mask)
    
    # Enhanced lesion detection using improved thresholds
    # Detect dark yellow areas (now more prominent)
    dark_yellow_mask = (L < 100) & (B > 140) & (A > 110)
    
    # Detect black areas (converted from brown)
    black_mask = L < 30
    
    # Combine lesion masks
    lesion_mask = (dark_yellow_mask | black_mask).astype(np.uint8)
    
    # Apply leaf mask if provided
    if leaf_mask is not None:
        lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)
    
    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel)
    
    return rgb_final, lesion_mask, yellow_mask, brown_mask

def visualize_color_enhancement(original_img, enhanced_img, yellow_mask, brown_mask, lesion_mask):
    """
    Visualize the color enhancement process.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Enhanced image
    axes[0, 1].imshow(enhanced_img)
    axes[0, 1].set_title('Color Enhanced Image')
    axes[0, 1].axis('off')
    
    # Yellow mask
    axes[0, 2].imshow(yellow_mask, cmap='gray')
    axes[0, 2].set_title('Yellow Areas (Enhanced to Dark Yellow)')
    axes[0, 2].axis('off')
    
    # Brown mask
    axes[1, 0].imshow(brown_mask, cmap='gray')
    axes[1, 0].set_title('Brown Areas (Converted to Black)')
    axes[1, 0].axis('off')
    
    # Final lesion mask
    axes[1, 1].imshow(lesion_mask, cmap='gray')
    axes[1, 1].set_title('Enhanced Lesion Detection')
    axes[1, 1].axis('off')
    
    # Overlay
    overlay = original_img.copy()
    overlay[lesion_mask > 0] = [255, 0, 0]  # Red overlay for lesions
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title('Lesions Overlay on Original')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

# Example usage function
def process_leaf_image(image_path, show_results=True):
    """
    Process a leaf image with enhanced color detection.
    """
    # Load image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Apply enhanced color processing
    enhanced_img, lesion_mask, yellow_mask, brown_mask = enhanced_lesion_detection(img_rgb)
    
    if show_results:
        visualize_color_enhancement(img_rgb, enhanced_img, yellow_mask, brown_mask, lesion_mask)
    
    return {
        'original': img_rgb,
        'enhanced': enhanced_img,
        'lesion_mask': lesion_mask,
        'yellow_mask': yellow_mask,
        'brown_mask': brown_mask
    }

if __name__ == "__main__":
    # Test with one of your leaf images
    test_image = "leaf.jpeg"  # Change this to your test image
    try:
        results = process_leaf_image(test_image)
        print("Color enhancement completed successfully!")
    except Exception as e:
        print(f"Error processing image: {e}")

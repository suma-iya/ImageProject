import os
import numpy as np
import cv2
from skimage import exposure, filters, measure, morphology
from skimage.exposure import match_histograms

def enhanced_segment_lesions(rgb, leaf_mask):
    """
    Enhanced lesion segmentation with improved color processing:
    - Makes yellow areas darker yellow for better detection
    - Converts dark brown areas to black
    """
    # Step 1: Enhance yellow areas to dark yellow
    rgb_enhanced = enhance_yellow_to_dark_yellow(rgb)
    
    # Step 2: Convert brown areas to black
    rgb_final = enhance_brown_to_black(rgb_enhanced)
    
    # Step 3: Work in Lab color space for lesion detection
    lab = cv2.cvtColor(rgb_final, cv2.COLOR_RGB2LAB)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Focus only on leaf region
    Lm = cv2.bitwise_and(L, L, mask=leaf_mask)
    Am = cv2.bitwise_and(A, A, mask=leaf_mask)
    Bm = cv2.bitwise_and(B, B, mask=leaf_mask)

    # Contrast enhance L
    Lm_eq = exposure.equalize_adapthist(Lm, clip_limit=0.02)
    Lm_eq_u8 = (Lm_eq * 255).astype(np.uint8)

    # Enhanced thresholds for better detection
    # After color enhancement, we can use more specific thresholds
    
    # Detect dark yellow areas (enhanced yellow lesions)
    dark_yellow_lesions = (Lm < 100) & (Bm > 140) & (Am > 110)
    
    # Detect black areas (converted brown lesions)
    black_lesions = Lm < 30
    
    # Traditional thresholding for other lesion types
    thr_a = filters.threshold_otsu(Am[leaf_mask > 0])
    thr_b = filters.threshold_otsu(Bm[leaf_mask > 0])

    lesion_a = (Am > thr_a).astype(np.uint8)  # reddish spots
    lesion_b = (Bm < thr_b).astype(np.uint8)  # yellowish areas
    
    # Edges to catch sharp spot boundaries
    edges = cv2.Canny(Lm_eq_u8, 40, 120)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)

    # Combine all lesion types
    lesion = np.clip(
        lesion_a + lesion_b + 
        dark_yellow_lesions.astype(np.uint8) + 
        black_lesions.astype(np.uint8) + 
        (edges > 0).astype(np.uint8), 0, 1
    )
    lesion = cv2.bitwise_and(lesion, lesion, mask=leaf_mask)

    # Morphological cleanup
    lesion = morphology.remove_small_objects(lesion.astype(bool), min_size=150)
    lesion = morphology.binary_closing(lesion, morphology.disk(3))
    
    return lesion.astype(np.uint8), rgb_final

def enhance_yellow_to_dark_yellow(rgb_img):
    """
    Enhance yellow areas to make them darker yellow for better detection.
    """
    # Convert to HSV
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    
    # Define yellow range in HSV
    yellow_lower = np.array([15, 50, 50])
    yellow_upper = np.array([45, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    
    # Enhance yellow areas
    v_enhanced = v.copy().astype(np.float32)
    s_enhanced = s.copy().astype(np.float32)
    
    yellow_pixels = yellow_mask > 0
    v_enhanced[yellow_pixels] = v_enhanced[yellow_pixels] * 0.6  # Make darker
    s_enhanced[yellow_pixels] = np.minimum(s_enhanced[yellow_pixels] * 1.3, 255)  # More vibrant
    
    # Reconstruct HSV and convert back to RGB
    hsv_enhanced = cv2.merge([h, s_enhanced.astype(np.uint8), v_enhanced.astype(np.uint8)])
    rgb_enhanced = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)
    
    return rgb_enhanced

def enhance_brown_to_black(rgb_img):
    """
    Convert dark brown areas to black for better detection.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    
    # Define brown range in LAB
    brown_mask = (
        (L >= 20) & (L <= 80) &  # Not too dark, not too light
        (A >= 120) & (A <= 170) &  # Reddish component
        (B >= 110) & (B <= 160)   # Some yellow component
    ).astype(np.uint8)
    
    # Clean up the mask
    kernel = np.ones((3, 3), np.uint8)
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_CLOSE, kernel)
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel)
    
    # Convert brown areas to black
    rgb_enhanced = rgb_img.copy()
    rgb_enhanced[brown_mask > 0] = [0, 0, 0]
    
    return rgb_enhanced

def enhanced_extract_features_from_image(img_rgb, ref_histogram_image=None, fft_cutoff=25):
    """
    Enhanced feature extraction with improved color processing.
    """
    # 1) Histogram equalization (CLAHE)
    img_eq = clahe_on_v(img_rgb)

    # 2) Optional histogram matching to a reference
    img_eq = histogram_match_if_ref(img_eq, ref_histogram_image)

    # 3) Frequency-domain low-pass filtering on luminance
    gray = cv2.cvtColor(img_eq, cv2.COLOR_RGB2GRAY)
    gray_lp = fft_lowpass_gray(gray, cutoff=fft_cutoff)

    # 4) Leaf segmentation
    leaf_mask, _ = segment_leaf(img_eq)

    # 5) Enhanced lesion segmentation with color improvements
    lesion_mask, enhanced_img = enhanced_segment_lesions(img_eq, leaf_mask)

    # 6) Global leaf stats
    leaf_area = float(np.sum(leaf_mask))
    lesion_area = float(np.sum(lesion_mask))
    lesion_ratio = float(lesion_area / (leaf_area + 1e-6))

    # 7) Region descriptors & texture
    shape_feats = shape_descriptors(lesion_mask)
    hu = hu_moments(lesion_mask)

    # Texture over masked leaf grayscale
    gray_leaf = cv2.bitwise_and(gray_lp, gray_lp, mask=leaf_mask)
    tex = texture_features(gray_leaf)

    # Edge density
    edges = cv2.Canny(gray_lp, 50, 150)
    edge_density = float(np.sum(edges > 0) / (leaf_area + 1e-6))

    # Pack features
    feats = {
        "leaf_area": leaf_area,
        "lesion_area": lesion_area,
        "lesion_ratio": lesion_ratio,
        "edge_density": edge_density,
        **shape_feats,
        **hu,
        **tex,
    }

    return feats, enhanced_img, lesion_mask

# Helper functions (imported from your existing code)
def clahe_on_v(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    hsv[:, :, 2] = clahe.apply(v)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def histogram_match_if_ref(img, ref_img_path=None):
    if not ref_img_path or not os.path.exists(ref_img_path):
        return img
    ref = cv2.imread(ref_img_path)
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    ref = cv2.resize(ref, (img.shape[1], img.shape[0]))
    matched = match_histograms(img, ref, channel_axis=-1)
    return (matched*1.0).astype(np.uint8)

def fft_lowpass_gray(gray, cutoff=30):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    rows, cols = gray.shape
    crow, ccol = rows//2, cols//2
    Y, X = np.ogrid[:rows, :cols]
    dist2 = (Y - crow)**2 + (X - ccol)**2
    H = np.exp(-dist2 / (2*(cutoff**2)))
    fshift_filtered = fshift * H
    img_back = np.fft.ifft2(np.fft.ifftshift(fshift_filtered))
    img_back = np.real(img_back)
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    return img_back.astype(np.uint8)

def segment_leaf(rgb):
    g = rgb[:, :, 1].astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    a = lab[:, :, 1].astype(np.float32)

    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    thr_g = filters.threshold_otsu(g)
    mask_g = (g > thr_g).astype(np.uint8)

    edges = cv2.Canny(g, 50, 150)
    edges_dil = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    mask = np.clip(mask_g + (edges_dil > 0).astype(np.uint8), 0, 1)

    mask = morphology.remove_small_objects(mask.astype(bool), min_size=1000)
    mask = morphology.binary_closing(mask, morphology.disk(7))
    mask = morphology.binary_opening(mask, morphology.disk(3))

    lbl = measure.label(mask)
    if lbl.max() == 0:
        return (mask.astype(np.uint8), None)
    props = measure.regionprops(lbl)
    largest = max(props, key=lambda p: p.area).label
    leaf_mask = (lbl == largest).astype(np.uint8)

    leaf_mask = morphology.binary_closing(leaf_mask, morphology.disk(5)).astype(np.uint8)
    return leaf_mask, lbl

def shape_descriptors(mask):
    lbl = measure.label(mask)
    props = measure.regionprops(lbl)
    areas = [p.area for p in props] or [0]
    perims = [p.perimeter for p in props] or [0]
    ecc = [p.eccentricity for p in props] or [0]
    circ = []
    for a, p in zip(areas, perims):
        if p > 0:
            circ.append((4*np.pi*a)/(p**2))
        else:
            circ.append(0)
    
    return {
        "mean_area": float(np.mean(areas)),
        "max_area": float(np.max(areas)),
        "mean_eccentricity": float(np.mean(ecc)),
        "mean_circularity": float(np.mean(circ))
    }

def hu_moments(mask):
    moments = cv2.moments(mask.astype(np.uint8))
    hu = cv2.HuMoments(moments).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return {f"hu_{i+1}": float(v) for i, v in enumerate(hu)}

def texture_features(gray_image):
    # Simplified texture features
    contrast = np.std(gray_image)
    energy = np.mean(gray_image**2)
    homogeneity = np.mean(1 / (1 + np.abs(gray_image - np.mean(gray_image))))
    dissimilarity = np.mean(np.abs(gray_image - np.mean(gray_image)))
    return {"contrast": contrast, "dissimilarity": dissimilarity, "homogeneity": homogeneity, "energy": energy}




import cv2
import numpy as np
import matplotlib.pyplot as plt
from color_enhancement import enhance_yellow_to_dark_yellow, enhance_brown_to_black, enhanced_lesion_detection

def demo_color_enhancement(image_path):
    """
    Demonstrate the color enhancement process step by step.
    """
    if not os.path.exists(image_path):
        print(f"Image {image_path} not found.")
        return
    
    # Load image
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    print(f"Processing: {image_path}")
    print(f"Image shape: {img_rgb.shape}")
    
    # Step 1: Original image
    print("\nStep 1: Original Image")
    
    # Step 2: Enhance yellow to dark yellow
    print("Step 2: Enhancing yellow areas to dark yellow...")
    img_yellow_enhanced = enhance_yellow_to_dark_yellow(img_rgb)
    
    # Step 3: Convert brown to black
    print("Step 3: Converting brown areas to black...")
    img_final = enhance_brown_to_black(img_yellow_enhanced)
    
    # Step 4: Enhanced lesion detection
    print("Step 4: Performing enhanced lesion detection...")
    enhanced_img, lesion_mask, yellow_mask, brown_mask = enhanced_lesion_detection(img_rgb)
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Original
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('1. Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Yellow enhanced
    axes[0, 1].imshow(img_yellow_enhanced)
    axes[0, 1].set_title('2. Yellow → Dark Yellow', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Brown to black
    axes[0, 2].imshow(img_final)
    axes[0, 2].set_title('3. Brown → Black', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Yellow mask
    axes[1, 0].imshow(yellow_mask, cmap='hot')
    axes[1, 0].set_title('4. Yellow Areas Detected', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Brown mask
    axes[1, 1].imshow(brown_mask, cmap='copper')
    axes[1, 1].set_title('5. Brown Areas Detected', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    # Final lesion detection
    axes[1, 2].imshow(lesion_mask, cmap='gray')
    axes[1, 2].set_title('6. Enhanced Lesion Detection', fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle(f'Color Enhancement Process: {image_path}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Statistics
    total_pixels = lesion_mask.size
    lesion_pixels = np.sum(lesion_mask)
    yellow_pixels = np.sum(yellow_mask)
    brown_pixels = np.sum(brown_mask)
    
    print(f"\n=== RESULTS ===")
    print(f"Total pixels: {total_pixels:,}")
    print(f"Yellow areas detected: {yellow_pixels:,} ({yellow_pixels/total_pixels*100:.2f}%)")
    print(f"Brown areas detected: {brown_pixels:,} ({brown_pixels/total_pixels*100:.2f}%)")
    print(f"Final lesions detected: {lesion_pixels:,} ({lesion_pixels/total_pixels*100:.2f}%)")
    
    return {
        'original': img_rgb,
        'yellow_enhanced': img_yellow_enhanced,
        'final': img_final,
        'lesion_mask': lesion_mask,
        'yellow_mask': yellow_mask,
        'brown_mask': brown_mask
    }

if __name__ == "__main__":
    # Test on different types of leaf images
    test_images = [
        "leaf.jpeg",
        "defect_leaf.webp", 
        "Tomato_late_blight_leaf_sporulating_lesions_1_(5816170621).jpg"
    ]
    
    for img_path in test_images:
        try:
            results = demo_color_enhancement(img_path)
            input(f"\nPress Enter to continue to next image...")
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue




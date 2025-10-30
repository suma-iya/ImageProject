import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, filters, measure, morphology
from skimage.exposure import match_histograms
import os

class UnifiedLeafAnalysis:
    """
    Comprehensive leaf disease analysis with enhanced color processing.
    Combines all functionality: segmentation, color enhancement, and disease detection.
    """
    
    def __init__(self):
        self.results = {}
        
    def load_and_resize_image(self, image_path, max_size=800):
        """Load and resize image"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        h, w = img_rgb.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        
        return img_rgb

    def enhance_yellow_to_dark_yellow(self, rgb_img):
        """Enhance yellow areas to make them darker yellow for better detection"""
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
        
        return rgb_enhanced, yellow_mask

    def enhance_brown_to_black(self, rgb_img):
        """Convert dark brown areas to black for better detection"""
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
        
        return rgb_enhanced, brown_mask

    def remove_white_background(self, img, threshold=240):
        """Remove white/light gray background more effectively"""
        white_mask1 = cv2.inRange(img, np.array([threshold, threshold, threshold]), np.array([255, 255, 255]))
        
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        white_mask2 = cv2.inRange(hsv, np.array([0, 0, threshold]), np.array([179, 25, 255]))
        
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        white_mask3 = cv2.inRange(l, threshold-20, 255)
        
        white_mask = cv2.bitwise_or(white_mask1, white_mask2)
        white_mask = cv2.bitwise_or(white_mask, white_mask3)
        
        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        
        return white_mask

    def detect_shadows(self, img):
        """Detect shadow areas that should be excluded from analysis"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        h, s, v = cv2.split(hsv)
        l, a, b_lab = cv2.split(lab)
        r, g, b_rgb = cv2.split(img)
        
        # Shadow characteristics
        shadow_v = cv2.inRange(v, 0, 50)
        shadow_l = cv2.inRange(l, 0, 60)
        shadow_s = cv2.inRange(s, 0, 40)
        shadow_gray = cv2.inRange(gray, 0, 70)
        
        shadow_rgb = np.zeros(img.shape[:2], dtype=np.uint8)
        shadow_rgb_condition = (r < 80) & (g < 80) & (b_rgb < 80) & ((r + g + b_rgb) < 200)
        shadow_rgb[shadow_rgb_condition] = 255
        
        shadow_mask = cv2.bitwise_and(shadow_v, shadow_l)
        shadow_mask = cv2.bitwise_and(shadow_mask, shadow_s)
        shadow_mask = cv2.bitwise_and(shadow_mask, shadow_gray)
        shadow_mask = cv2.bitwise_and(shadow_mask, shadow_rgb)
        
        kernel = np.ones((5, 5), np.uint8)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)
        
        return shadow_mask

    def segment_leaf_area(self, img):
        """Segment leaf area including diseased parts, excluding shadows"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        h, s, v = cv2.split(hsv)
        l, a, b_lab = cv2.split(lab)
        
        # Remove white background first
        white_mask = self.remove_white_background(img)
        non_white = cv2.bitwise_not(white_mask)
        
        # Detect shadows to exclude them
        shadow_mask = self.detect_shadows(img)
        
        # Method 1: HSV green range (broader to include diseased areas)
        leaf_mask1 = cv2.inRange(hsv, np.array([25, 20, 20]), np.array([90, 255, 255]))
        
        # Method 2: LAB color space (areas that are not strongly red/magenta)
        leaf_mask2 = cv2.inRange(a, 0, 135)
        
        # Method 3: Exclude very bright saturated colors that aren't leaf-like
        exclude_mask = cv2.inRange(hsv, np.array([91, 200, 200]), np.array([179, 255, 255]))
        
        # Combine methods
        leaf_mask = cv2.bitwise_or(leaf_mask1, leaf_mask2)
        leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(exclude_mask))
        leaf_mask = cv2.bitwise_and(leaf_mask, non_white)
        
        # Remove shadows from leaf mask
        leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(shadow_mask))
        
        # Clean up the mask
        kernel = np.ones((7, 7), np.uint8)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        kernel_fill = np.ones((15, 15), np.uint8)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel_fill)
        
        # Find the largest connected component (main leaf)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(leaf_mask, connectivity=8)
        
        if num_labels > 1:
            largest_component = 1
            largest_area = stats[1, cv2.CC_STAT_AREA]
            
            for i in range(2, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > largest_area:
                    largest_area = stats[i, cv2.CC_STAT_AREA]
                    largest_component = i
            
            leaf_mask = np.zeros_like(leaf_mask)
            leaf_mask[labels == largest_component] = 255
        
        return leaf_mask

    def detect_healthy_green(self, img, leaf_mask):
        """Detect healthy green areas within the leaf"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        h, s, v = cv2.split(hsv)
        l, a, b_lab = cv2.split(lab)
        r, g, b_rgb = cv2.split(img)
        
        # Healthy green conditions (more restrictive)
        healthy_hsv = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
        
        # RGB condition: green channel should dominate
        green_condition = (g > r) & (g > b_rgb) & (s > 30) & (v > 30) & (v < 220)
        green_mask_rgb = np.zeros(img.shape[:2], dtype=np.uint8)
        green_mask_rgb[green_condition] = 255
        
        # LAB condition: healthy green has negative 'a' values
        green_lab = cv2.inRange(a, 0, 120)
        
        # Combine conditions
        healthy_mask = cv2.bitwise_and(healthy_hsv, green_mask_rgb)
        healthy_mask = cv2.bitwise_and(healthy_mask, green_lab)
        healthy_mask = cv2.bitwise_and(healthy_mask, leaf_mask)
        
        # Clean the mask
        kernel = np.ones((3, 3), np.uint8)
        healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_OPEN, kernel)
        healthy_mask = cv2.morphologyEx(healthy_mask, cv2.MORPH_CLOSE, kernel)
        
        return healthy_mask

    def detect_disease_types_enhanced(self, img, leaf_mask, healthy_mask):
        """Enhanced disease detection with color improvements"""
        # First, apply color enhancements
        img_yellow_enhanced, yellow_enhancement_mask = self.enhance_yellow_to_dark_yellow(img)
        img_final, brown_to_black_mask = self.enhance_brown_to_black(img_yellow_enhanced)
        
        # Diseased area = leaf area - healthy area
        diseased_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(healthy_mask))
        
        if np.sum(diseased_mask) == 0:
            return np.zeros_like(diseased_mask), np.zeros_like(diseased_mask), np.zeros_like(diseased_mask), img_final, yellow_enhancement_mask, brown_to_black_mask
        
        hsv = cv2.cvtColor(img_final, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img_final, cv2.COLOR_RGB2LAB)
        h, s, v = cv2.split(hsv)
        l, a, b_lab = cv2.split(lab)
        r, g, b_rgb = cv2.split(img_final)
        
        # Get shadow mask to exclude from disease detection
        shadow_mask = self.detect_shadows(img)
        
        # YELLOW spots (chlorosis, early disease) - ENHANCED DETECTION
        # After yellow enhancement, yellow areas should be more prominent
        yellow_hsv = cv2.inRange(hsv, np.array([20, 50, 80]), np.array([35, 255, 255]))
        yellow_lab = cv2.inRange(b_lab, 140, 255)
        
        # Enhanced RGB condition for yellow after color enhancement
        yellow_rgb = np.zeros(img_final.shape[:2], dtype=np.uint8)
        yellow_condition = ((r > 100) & (g > 100) & (b_rgb < r*0.8) & (b_rgb < g*0.8) & 
                           (r > b_rgb + 20) & (g > b_rgb + 20) & (s > 40))
        yellow_rgb[yellow_condition] = 255
        
        # Combine yellow detection methods
        yellow_mask_temp = cv2.bitwise_and(yellow_hsv, yellow_lab)
        yellow_mask_temp = cv2.bitwise_and(yellow_mask_temp, yellow_rgb)
        
        # Only detect yellow within diseased areas AND not in shadows
        yellow_mask = cv2.bitwise_and(yellow_mask_temp, diseased_mask)
        yellow_mask = cv2.bitwise_and(yellow_mask, cv2.bitwise_not(shadow_mask))
        
        # BROWN spots (necrosis, intermediate disease) - ENHANCED DETECTION
        # After brown-to-black conversion, we should detect the remaining brown areas
        brown_hsv = cv2.inRange(hsv, np.array([8, 60, 50]), np.array([20, 255, 160]))
        
        brown_rgb = np.zeros(img_final.shape[:2], dtype=np.uint8)
        brown_condition = ((r > g + 15) & (g >= b_rgb + 5) & (r > 80) & (r < 180) & 
                          (s > 40) & (v > 50) & (v < 180))
        brown_rgb[brown_condition] = 255
        
        brown_mask_temp = cv2.bitwise_and(brown_hsv, brown_rgb)
        brown_mask = cv2.bitwise_and(brown_mask_temp, diseased_mask)
        brown_mask = cv2.bitwise_and(brown_mask, cv2.bitwise_not(shadow_mask))
        
        # BLACK spots (severe necrosis) - ENHANCED DETECTION
        # Now includes areas converted from brown to black
        black_v_strict = cv2.inRange(v, 0, 40)
        black_l_strict = cv2.inRange(l, 0, 50)
        
        gray = cv2.cvtColor(img_final, cv2.COLOR_RGB2GRAY)
        black_gray_strict = cv2.inRange(gray, 0, 55)
        
        black_rgb = np.zeros(img_final.shape[:2], dtype=np.uint8)
        black_rgb_condition = (r < 70) & (g < 70) & (b_rgb < 70) & ((r + g + b_rgb) < 150)
        black_rgb[black_rgb_condition] = 255
        
        # Combine black detection methods
        black_mask_temp = cv2.bitwise_and(black_v_strict, black_l_strict)
        black_mask_temp = cv2.bitwise_and(black_mask_temp, black_gray_strict)
        black_mask_temp = cv2.bitwise_and(black_mask_temp, black_rgb)
        
        # Include areas that were converted from brown to black
        black_mask_temp = cv2.bitwise_or(black_mask_temp, brown_to_black_mask)
        
        # Only allow black detection within diseased areas AND not in shadows
        black_mask_temp = cv2.bitwise_and(black_mask_temp, diseased_mask)
        black_mask_temp = cv2.bitwise_and(black_mask_temp, cv2.bitwise_not(shadow_mask))
        
        # Filter by size to remove large shadow areas
        total_leaf_pixels = np.sum(leaf_mask > 0)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(black_mask_temp, connectivity=8)
        
        filtered_black = np.zeros_like(black_mask_temp)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            max_black_area = total_leaf_pixels * 0.03
            if 15 < area < max_black_area:
                filtered_black[labels == i] = 255
        
        # Keep black spots in inner leaf area
        kernel_inner = np.ones((15, 15), np.uint8)
        inner_leaf_mask = cv2.erode(leaf_mask, kernel_inner, iterations=1)
        black_mask = cv2.bitwise_and(filtered_black, inner_leaf_mask)
        
        # Clean masks
        kernel = np.ones((3, 3), np.uint8)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
        
        # Remove overlaps (prioritize severe symptoms)
        yellow_final = cv2.bitwise_and(yellow_mask, cv2.bitwise_not(brown_mask))
        yellow_final = cv2.bitwise_and(yellow_final, cv2.bitwise_not(black_mask))
        brown_final = cv2.bitwise_and(brown_mask, cv2.bitwise_not(black_mask))
        
        return yellow_final, brown_final, black_mask, img_final, yellow_enhancement_mask, brown_to_black_mask

    def analyze_leaf_disease_complete(self, image_path):
        """Complete disease analysis with enhanced color processing"""
        try:
            print(f"Loading image: {image_path}")
            img = self.load_and_resize_image(image_path)
            
            print("Segmenting leaf area...")
            leaf_mask = self.segment_leaf_area(img)
            
            print("Detecting healthy areas...")
            healthy_mask = self.detect_healthy_green(img, leaf_mask)
            
            print("Applying color enhancements...")
            print("  - Enhancing yellow areas to dark yellow...")
            print("  - Converting brown areas to black...")
            
            print("Enhanced disease detection...")
            yellow_mask, brown_mask, black_mask, enhanced_img, yellow_enhance_mask, brown_to_black_mask = self.detect_disease_types_enhanced(img, leaf_mask, healthy_mask)
            
            # Calculate areas and percentages
            total_leaf_area = np.sum(leaf_mask > 0)
            healthy_area = np.sum(healthy_mask > 0)
            yellow_area = np.sum(yellow_mask > 0)
            brown_area = np.sum(brown_mask > 0)
            black_area = np.sum(black_mask > 0)
            total_diseased = yellow_area + brown_area + black_area
            
            if total_leaf_area > 0:
                healthy_percent = (healthy_area / total_leaf_area) * 100
                diseased_percent = (total_diseased / total_leaf_area) * 100
                yellow_percent = (yellow_area / total_leaf_area) * 100
                brown_percent = (brown_area / total_leaf_area) * 100
                black_percent = (black_area / total_leaf_area) * 100
            else:
                healthy_percent = diseased_percent = yellow_percent = brown_percent = black_percent = 0
            
            # Store results
            self.results = {
                'image_path': image_path,
                'original_image': img,
                'enhanced_image': enhanced_img,
                'leaf_mask': leaf_mask,
                'healthy_mask': healthy_mask,
                'yellow_mask': yellow_mask,
                'brown_mask': brown_mask,
                'black_mask': black_mask,
                'yellow_enhance_mask': yellow_enhance_mask,
                'brown_to_black_mask': brown_to_black_mask,
                'shadow_mask': self.detect_shadows(img),
                'healthy_percent': healthy_percent,
                'diseased_percent': diseased_percent,
                'yellow_percent': yellow_percent,
                'brown_percent': brown_percent,
                'black_percent': black_percent,
                'total_leaf_area': total_leaf_area,
                'healthy_area': healthy_area,
                'yellow_area': yellow_area,
                'brown_area': brown_area,
                'black_area': black_area,
                'total_diseased': total_diseased
            }
            
            # Display results
            print("\n" + "="*60)
            print("UNIFIED LEAF DISEASE ANALYSIS RESULTS")
            print("="*60)
            print(f"Total leaf area: {total_leaf_area} pixels")
            print(f"Healthy tissue: {healthy_percent:.2f}% ({healthy_area} pixels)")
            print(f"Total diseased: {diseased_percent:.2f}% ({total_diseased} pixels)")
            print(f"  - Yellow spots: {yellow_percent:.2f}% ({yellow_area} pixels)")
            print(f"  - Brown spots: {brown_percent:.2f}% ({brown_area} pixels)")
            print(f"  - Black spots: {black_percent:.2f}% ({black_area} pixels)")
            print("="*60)
            print("Color Enhancement Applied:")
            print(f"  - Yellow areas enhanced: {np.sum(yellow_enhance_mask)} pixels")
            print(f"  - Brown areas converted to black: {np.sum(brown_to_black_mask)} pixels")
            print("="*60)
            
            return self.results
            
        except Exception as e:
            print(f"Error processing image: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def visualize_complete_analysis(self):
        """Create comprehensive visualization of the complete analysis"""
        if not self.results:
            print("No results to visualize. Run analyze_leaf_disease_complete() first.")
            return
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        
        # Row 1: Original processing
        axes[0, 0].imshow(self.results['original_image'])
        axes[0, 0].set_title('1. Original Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(self.results['shadow_mask'], cmap='Reds')
        axes[0, 1].set_title('2. Detected Shadows', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(self.results['leaf_mask'], cmap='Greens')
        axes[0, 2].set_title('3. Leaf Area (No Shadows)', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        diseased_mask = cv2.bitwise_and(self.results['leaf_mask'], cv2.bitwise_not(self.results['healthy_mask']))
        axes[0, 3].imshow(diseased_mask, cmap='Reds')
        axes[0, 3].set_title(f'4. Diseased Areas ({self.results["diseased_percent"]:.1f}%)', fontsize=12, fontweight='bold')
        axes[0, 3].axis('off')
        
        # Row 2: Color enhancements
        axes[1, 0].imshow(self.results['enhanced_image'])
        axes[1, 0].set_title('5. Color Enhanced Image', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(self.results['yellow_enhance_mask'], cmap='hot')
        axes[1, 1].set_title('6. Yellow Areas Enhanced', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(self.results['brown_to_black_mask'], cmap='copper')
        axes[1, 2].set_title('7. Brown Areas → Black', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
        
        axes[1, 3].imshow(self.results['healthy_mask'], cmap='Greens')
        axes[1, 3].set_title(f'8. Healthy Areas ({self.results["healthy_percent"]:.1f}%)', fontsize=12, fontweight='bold')
        axes[1, 3].axis('off')
        
        # Row 3: Disease detection results
        axes[2, 0].imshow(self.results['yellow_mask'], cmap='YlOrBr')
        axes[2, 0].set_title(f'9. Yellow Spots ({self.results["yellow_percent"]:.1f}%)', fontsize=12, fontweight='bold')
        axes[2, 0].axis('off')
        
        axes[2, 1].imshow(self.results['brown_mask'], cmap='copper')
        axes[2, 1].set_title(f'10. Brown Spots ({self.results["brown_percent"]:.1f}%)', fontsize=12, fontweight='bold')
        axes[2, 1].axis('off')
        
        axes[2, 2].imshow(self.results['black_mask'], cmap='gray')
        axes[2, 2].set_title(f'11. Black Spots ({self.results["black_percent"]:.1f}%)', fontsize=12, fontweight='bold')
        axes[2, 2].axis('off')
        
        # Final overlay
        overlay = self.results['original_image'].copy()
        overlay[self.results['yellow_mask'] > 0] = [255, 255, 0]   # Yellow
        overlay[self.results['brown_mask'] > 0] = [139, 69, 19]    # Brown
        overlay[self.results['black_mask'] > 0] = [255, 0, 0]      # Red for visibility
        axes[2, 3].imshow(overlay)
        axes[2, 3].set_title('12. Final Disease Overlay', fontsize=12, fontweight='bold')
        axes[2, 3].axis('off')
        
        plt.suptitle(f'Unified Leaf Disease Analysis: {os.path.basename(self.results["image_path"])}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # Additional comparison visualization
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original
        axes[0].imshow(self.results['original_image'])
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Enhanced
        axes[1].imshow(self.results['enhanced_image'])
        axes[1].set_title('Color Enhanced Image\n(Yellow→Dark Yellow, Brown→Black)', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Complete analysis
        combined = self.results['original_image'].copy()
        combined[self.results['healthy_mask'] > 0] = [0, 255, 0]      # Green for healthy
        combined[self.results['yellow_mask'] > 0] = [255, 255, 0]     # Yellow
        combined[self.results['brown_mask'] > 0] = [139, 69, 19]      # Brown
        combined[self.results['black_mask'] > 0] = [255, 0, 0]        # Red
        axes[2].imshow(combined)
        axes[2].set_title('Complete Analysis\n(Healthy, Yellow, Brown, Black)', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()

    def save_results(self, output_path="leaf_analysis_results.txt"):
        """Save analysis results to a text file"""
        if not self.results:
            print("No results to save. Run analyze_leaf_disease_complete() first.")
            return
        
        with open(output_path, 'w') as f:
            f.write("UNIFIED LEAF DISEASE ANALYSIS RESULTS\n")
            f.write("="*60 + "\n")
            f.write(f"Image: {self.results['image_path']}\n")
            f.write(f"Total leaf area: {self.results['total_leaf_area']} pixels\n")
            f.write(f"Healthy tissue: {self.results['healthy_percent']:.2f}% ({self.results['healthy_area']} pixels)\n")
            f.write(f"Total diseased: {self.results['diseased_percent']:.2f}% ({self.results['total_diseased']} pixels)\n")
            f.write(f"  - Yellow spots: {self.results['yellow_percent']:.2f}% ({self.results['yellow_area']} pixels)\n")
            f.write(f"  - Brown spots: {self.results['brown_percent']:.2f}% ({self.results['brown_area']} pixels)\n")
            f.write(f"  - Black spots: {self.results['black_percent']:.2f}% ({self.results['black_area']} pixels)\n")
            f.write("="*60 + "\n")
            f.write("Color Enhancement Applied:\n")
            f.write(f"  - Yellow areas enhanced: {np.sum(self.results['yellow_enhance_mask'])} pixels\n")
            f.write(f"  - Brown areas converted to black: {np.sum(self.results['brown_to_black_mask'])} pixels\n")
            f.write("="*60 + "\n")
        
        print(f"Results saved to {output_path}")

# Example usage and testing function
def test_unified_analysis(image_path):
    """Test the unified analysis on a single image"""
    analyzer = UnifiedLeafAnalysis()
    results = analyzer.analyze_leaf_disease_complete(image_path)
    
    if results:
        analyzer.visualize_complete_analysis()
        analyzer.save_results()
        return results
    else:
        print("Analysis failed.")
        return None

def batch_analysis(image_paths):
    """Run unified analysis on multiple images"""
    all_results = []
    
    for i, image_path in enumerate(image_paths):
        print(f"\n{'='*80}")
        print(f"Processing image {i+1}/{len(image_paths)}: {image_path}")
        print('='*80)
        
        analyzer = UnifiedLeafAnalysis()
        results = analyzer.analyze_leaf_disease_complete(image_path)
        
        if results:
            analyzer.visualize_complete_analysis()
            analyzer.save_results(f"analysis_results_{i+1}.txt")
            all_results.append(results)
        else:
            print(f"Failed to process {image_path}")
    
    return all_results

if __name__ == "__main__":
    # Test on available images
    test_images = [
        "leaf.jpeg",
        "choto.jpeg", 
        "defect_leaf.webp",
        "normal_leaf.jpg",
        "Tomato_late_blight_leaf_sporulating_lesions_1_(5816170621).jpg"
    ]
    
    available_images = [img for img in test_images if os.path.exists(img)]
    
    if available_images:
        print(f"Found {len(available_images)} images for testing.")
        # Test on first image
        test_unified_analysis(available_images[0])
    else:
        print("No test images found. Please ensure you have leaf images in the current directory.")

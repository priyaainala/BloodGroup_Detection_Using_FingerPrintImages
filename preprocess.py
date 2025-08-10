import cv2
import numpy as np

def gabor_filter(image):
    """Applies Gabor filter to enhance fingerprint ridge patterns."""
    g_kernel = cv2.getGaborKernel((21, 21), 5.0, np.pi / 4, 10.0, 0.5, 0, ktype=cv2.CV_32F)
    return cv2.filter2D(image, -1, g_kernel)  # Preserve input depth

def preprocess_image(image, target_size=(224, 224)):
    # Ensure image is uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
    
    # Convert to grayscale if not already
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Apply bilateral filter for denoising while preserving edges
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Apply Gabor filter to enhance fingerprint ridges
    gabor_enhanced = gabor_filter(denoised)

    # Apply Sobel edge detection
    sobel_x = cv2.Sobel(gabor_enhanced, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gabor_enhanced, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)

    # Normalize edge-detected image
    sobel_combined = cv2.normalize(sobel_combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Adaptive thresholding for better ridge separation
    binary = cv2.adaptiveThreshold(sobel_combined, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Morphological operations to refine ridges
    kernel = np.ones((3, 3), np.uint8)
    morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Resize to target size
    resized = cv2.resize(morphed, target_size)

    # Convert back to 3 channels (RGB)
    rgb_image = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

    # Normalize pixel values to [0,1]
    processed_img = rgb_image.astype('float32') / 255.0
    
    return processed_img
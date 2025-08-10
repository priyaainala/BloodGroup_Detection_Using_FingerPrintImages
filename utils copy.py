import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.preprocessing.image import img_to_array
from src.preprocess import preprocess_image

def preprocess_for_prediction(image, target_size=(256, 256)):
    """
    Enhanced preprocessing for prediction with improved visualization capabilities.
    
    Parameters:
        image (numpy.ndarray): Input image in BGR format.
        target_size (tuple): Desired output size.
        
    Returns:
        processed_img (numpy.ndarray): Preprocessed image ready for model prediction (batch dimension added).
    """
    # Convert from BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Save original image for debugging/comparison
    debug_dir = os.path.join(os.path.dirname(__file__), '..', 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    
    # Process the image
    processed_img = preprocess_image(image_rgb, target_size)
    
    # Optional: Save processing steps for debugging
    if os.environ.get('DEBUG_PREPROCESS', '0') == '1':
        # Save original and processed images
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title('Original Image')
        plt.imshow(image_rgb)
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title('Processed Image')
        plt.imshow(processed_img)
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(debug_dir, 'preprocessing_comparison.png'))
        plt.close()
    
    # Expand dimensions for batch size of 1
    processed_img = np.expand_dims(processed_img, axis=0)
    return processed_img

def visualize_prediction(image, prediction, class_labels, confidence=None):
    """
    Visualize the prediction result alongside the original image.
    
    Parameters:
        image (numpy.ndarray): Original image.
        prediction (str): Predicted blood group.
        class_labels (list): List of class labels.
        confidence (float, optional): Prediction confidence.
        
    Returns:
        fig (matplotlib.figure.Figure): Figure with the visualization.
    """
    # Convert from BGR to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        if image[0, 0, 0] > image[0, 0, 2]:  # Simple BGR check
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)
    ax.axis('off')
    
    title = f"Predicted Blood Group: {prediction}"
    if confidence is not None:
        title += f" (Confidence: {confidence:.2f}%)"
    
    ax.set_title(title, fontsize=14)
    return fig

def get_prediction_with_confidence(model, processed_img, class_labels):
    """
    Get prediction with confidence score.
    
    Parameters:
        model: Trained model.
        processed_img: Preprocessed image.
        class_labels: List of class labels.
        
    Returns:
        predicted_class (str): Predicted class label.
        confidence (float): Confidence percentage.
        all_probs (dict): Dictionary of all class probabilities.
    """
    # Get prediction probabilities
    preds = model.predict(processed_img)
    pred_class_idx = np.argmax(preds, axis=1)[0]
    confidence = preds[0][pred_class_idx] * 100
    
    # Get all probabilities as a dictionary
    all_probs = {class_labels[i]: float(preds[0][i] * 100) for i in range(len(class_labels))}
    
    return class_labels[pred_class_idx], confidence, all_probs
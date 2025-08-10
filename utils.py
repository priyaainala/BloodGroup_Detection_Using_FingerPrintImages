import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from src.preprocess import preprocess_image

def preprocess_for_prediction(image, target_size=(256, 256)):
    """
    Preprocesses an image for model prediction, aligned with training pipeline.
    
    Parameters:
        image (numpy.ndarray): Input image (BGR or RGB, uint8).
        target_size (tuple): Desired output size (default matches EfficientNetB0).
        
    Returns:
        processed_img (numpy.ndarray): Preprocessed image with batch dimension (1, H, W, 3).
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid image input. Expected a non-empty NumPy array.")

    # Ensure 3 channels and convert BGR to RGB if needed (OpenCV default)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Image must have 3 channels (RGB or BGR).")
    if image[0, 0, 0] > image[0, 0, 2]:  # Heuristic BGR check
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image

    # Preprocess using the training pipeline
    processed_img = preprocess_image(image_rgb, target_size)

    # Debugging visualization (optional)
    debug_dir = os.path.join(os.path.dirname(__file__), '..', 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    if os.environ.get('DEBUG_PREPROCESS', '0') == '1':
        debug_path = os.path.join(debug_dir, 'preprocessing_comparison.png')
        visualize_preprocessing_steps(image_rgb, processed_img, debug_path)

    # Add batch dimension
    return np.expand_dims(processed_img, axis=0)

def visualize_preprocessing_steps(original, processed, save_path):
    """Saves a comparison of original and processed images."""
    # Denormalize processed image for visualization (undo ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    display_img = (processed * std + mean).clip(0, 1)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(original)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title('Processed Image')
    plt.imshow(display_img)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def visualize_prediction(image, prediction, class_labels, confidence=None):
    """
    Visualizes the prediction alongside the original image.
    
    Parameters:
        image (numpy.ndarray): Original image (BGR or RGB).
        prediction (str): Predicted blood group.
        class_labels (list): List of class labels.
        confidence (float, optional): Confidence score (0-100).
        
    Returns:
        fig (matplotlib.figure.Figure): Visualization figure.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid image input. Expected a non-empty NumPy array.")

    # Convert BGR to RGB if needed
    if image.ndim == 3 and image.shape[-1] == 3 and image[0, 0, 0] > image[0, 0, 2]:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = image.copy()  # Avoid modifying the original image

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)
    ax.axis('off')

    title = f"Predicted: {prediction}"
    if confidence is not None:
        title += f" (Confidence: {confidence:.2f}%)"

    ax.set_title(title, fontsize=14, fontweight='bold')
    return fig

def get_prediction_with_confidence(model, processed_img, class_labels):
    """
    Gets the model prediction with confidence score.
    
    Parameters:
        model: Trained model (softmax output).
        processed_img: Preprocessed image (batch of 1).
        class_labels: List of class labels.
        
    Returns:
        predicted_class (str): Predicted class label.
        confidence (float): Confidence percentage (0-100).
        all_probs (dict): Dictionary of all class probabilities.
    """
    if not isinstance(processed_img, np.ndarray) or processed_img.shape[0] != 1:
        raise ValueError("Processed image must be a NumPy array with batch size 1.")

    # Get model predictions (softmax output)
    preds = model.predict(processed_img, verbose=0)[0]  # Shape: (num_classes,)

    # Find highest confidence class
    pred_class_idx = np.argmax(preds)
    confidence = preds[pred_class_idx] * 100

    # All class probabilities
    all_probs = {class_labels[i]: float(preds[i] * 100) for i in range(len(class_labels))}

    return class_labels[pred_class_idx], confidence, all_probs

# Test the functions with the trained model
if __name__ == "__main__":
    # Load the trained model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'efficientnet_b0_model_final.h5')
    try:
        model = tf.keras.models.load_model(model_path, custom_objects={'f1_score': f1_score})
        print(f"Loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {str(e)}. Please train the model first with train.py.")
        exit(1)

    # Load a test image (replace with your actual path)
    test_image_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'large_balanced_augmented', 'A+', 'sample_image.jpg')
    try:
        test_img = cv2.imread(test_image_path)
        if test_img is None:
            raise ValueError(f"Failed to load image from {test_image_path}")
    except Exception as e:
        print(f"Error loading test image: {str(e)}. Please provide a valid image path.")
        exit(1)

    # Define class labels
    class_labels = ['A-', 'A+', 'AB-', 'AB+', 'B-', 'B+', 'O-', 'O+']

    # Preprocess and predict
    processed = preprocess_for_prediction(test_img)
    print(f"Processed shape: {processed.shape}")
    
    pred, conf, probs = get_prediction_with_confidence(model, processed, class_labels)
    print(f"Prediction: {pred}, Confidence: {conf:.2f}%, Probs: {probs}")

    # Visualize
    fig = visualize_prediction(test_img, pred, class_labels, conf)
    fig.savefig(os.path.join(os.path.dirname(__file__), '..', 'debug', 'prediction_test.png'))
    print("Prediction visualization saved to debug/prediction_test.png")
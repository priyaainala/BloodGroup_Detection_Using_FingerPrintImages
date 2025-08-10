import sys
import os
# Add parent directory to sys.path to allow imports from src folder
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file
import cv2
import numpy as np
import tensorflow as tf
import matplotlib
# Set non-interactive backend to avoid Tkinter issues
matplotlib.use('Agg')  # This must be before importing pyplot
import matplotlib.pyplot as plt
import io
import base64
from src.utils import preprocess_for_prediction, visualize_prediction, get_prediction_with_confidence

# Initialize the Flask app
app = Flask(__name__)

# Updated model path: point to the models folder in the parent directory
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'efficientnet_model_final.h5')

# Load model with error handling
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
    # model = tf.keras.models.load_model(MODEL_PATH)
    print(model.input_shape)  # Should output something like (None, 256, 256, 3)
except Exception as e:
    print(f"Error loading model: {str(e)}")
    print(f"Trying to load backup model...")

    # Try to find any model in the models directory
    models_dir = os.path.dirname(MODEL_PATH)
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
    
    if model_files:
        backup_model = os.path.join(models_dir, model_files[0])
        print(f"Loading backup model: {backup_model}")
        model = tf.keras.models.load_model(backup_model)
    else:
        print("No backup model found. Application will fail on prediction.")
        model = None 

# Define the blood group labels (ensure these match the order in your training data)
BLOOD_GROUP_LABELS = ['A-', 'A+', 'AB-', 'AB+', 'B-', 'B+', 'O-', 'O+']

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_data = None
    blood_type_info = None
    
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="No file selected. Please upload an image.")
        
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="No file selected. Please upload an image.")

        try:
            # Read the image into memory
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if image is None:
                return render_template("index.html", error="Unable to process the uploaded image. Please try another image.")
            
            # Save original image for display
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Preprocess the image for prediction
            processed_img = preprocess_for_prediction(image)
            
            # Predict using the trained model
            if model is not None:
                prediction, confidence, all_probs = get_prediction_with_confidence(model, processed_img, BLOOD_GROUP_LABELS)
                
                # Create visualization with proper cleanup
                plt.figure()  # Create a new figure explicitly
                fig = visualize_prediction(image_rgb, prediction, BLOOD_GROUP_LABELS, confidence)
                
                # Convert plot to base64 string for embedding in HTML
                buf = io.BytesIO()
                fig.savefig(buf, format='png')
                buf.seek(0)
                image_data = base64.b64encode(buf.read()).decode('utf-8')
                plt.close(fig)  # Explicitly close the figure
                plt.close('all')  # Close all figures to ensure complete cleanup
                
                # Blood type information
                blood_type_info = get_blood_type_info(prediction)
            else:
                return render_template("index.html", error="Model not loaded. Please check server logs.")
                
        except Exception as e:
            # Close any open figures in case of exception
            plt.close('all')
            return render_template("index.html", error=f"Error processing image: {str(e)}")
    
    return render_template("index.html", 
                           prediction=prediction, 
                           confidence=confidence,
                           image_data=image_data,
                           blood_type_info=blood_type_info)

def get_blood_type_info(blood_type):
    """Return information about the blood type for educational purposes."""
    info = {
        'A+': {
            'can_donate_to': ['A+', 'AB+'],
            'can_receive_from': ['A+', 'A-', 'O+', 'O-'],
            'population': 'About 34% of the population',
            'description': 'Has only A antigens on red cells and B antibodies in the plasma'
        },
        'A-': {
            'can_donate_to': ['A+', 'A-', 'AB+', 'AB-'],
            'can_receive_from': ['A-', 'O-'],
            'population': 'About 6% of the population',
            'description': 'Has only A antigens on red cells and B antibodies in the plasma, but no Rh factor'
        },
        'B+': {
            'can_donate_to': ['B+', 'AB+'],
            'can_receive_from': ['B+', 'B-', 'O+', 'O-'],
            'population': 'About 10% of the population',
            'description': 'Has only B antigens on red cells and A antibodies in the plasma'
        },
        'B-': {
            'can_donate_to': ['B+', 'B-', 'AB+', 'AB-'],
            'can_receive_from': ['B-', 'O-'],
            'population': 'About 2% of the population',
            'description': 'Has only B antigens on red cells and A antibodies in the plasma, but no Rh factor'
        },
        'AB+': {
            'can_donate_to': ['AB+'],
            'can_receive_from': ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-'],
            'population': 'About 3.5% of the population',
            'description': 'Has both A and B antigens on red cells but no antibodies in the plasma'
        },
        'AB-': {
            'can_donate_to': ['AB+', 'AB-'],
            'can_receive_from': ['A-', 'B-', 'AB-', 'O-'],
            'population': 'About 0.5% of the population',
            'description': 'Has both A and B antigens on red cells but no antibodies in the plasma and no Rh factor'
        },
        'O+': {
            'can_donate_to': ['A+', 'B+', 'AB+', 'O+'],
            'can_receive_from': ['O+', 'O-'],
            'population': 'About 38% of the population',
            'description': 'Has no A or B antigens on red cells but both A and B antibodies in the plasma'
        },
        'O-': {
            'can_donate_to': ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-'],
            'can_receive_from': ['O-'],
            'population': 'About 6% of the population',
            'description': 'Has no A or B antigens on red cells and no Rh factor, but both A and B antibodies in the plasma'
        }
    }
    return info.get(blood_type, {})

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for predictions."""
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    
    try:
        # Read and process the image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        processed_img = preprocess_for_prediction(image)
        
        # Make prediction
        prediction, confidence, all_probs = get_prediction_with_confidence(model, processed_img, BLOOD_GROUP_LABELS)
        
        # Return results
        return jsonify({
            "prediction": prediction,
            "confidence": float(confidence),
            "all_probabilities": all_probs,
            "blood_type_info": get_blood_type_info(prediction)
        })
    
    except Exception as e:
        # Close any open figures in case of exception
        plt.close('all')
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
# app.py
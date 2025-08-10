import sys
import os
# Add parent directory to sys.path so that imports from the src package work correctly
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt  # Ensure matplotlib is installed: pip install matplotlib
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
from sklearn.utils.class_weight import compute_class_weight
from src.model import build_model
from src.preprocess import preprocess_image

# Set paths
DATA_DIR = os.path.join('data', 'raw')
MODEL_SAVE_PATH = os.path.join('models', 'efficientnet_model.h5')
LOGS_DIR = os.path.join('logs')

# Hyperparameters
IMG_HEIGHT, IMG_WIDTH = 224, 224  # Increased resolution for better detail capture
BATCH_SIZE = 16  # Reduced batch size for more gradient updates
EPOCHS = 50  # Extended training time
NUM_CLASSES = 8  # Blood group classes
FINE_TUNE = True  # Enable fine-tuning

def custom_preprocessing_function(image):
    """Custom preprocessing function for ImageDataGenerator."""
    return preprocess_image(image, target_size=(IMG_WIDTH, IMG_HEIGHT))

def get_class_weights(generator):
    """Calculate class weights to handle class imbalance."""
    classes = []
    for i in range(len(generator)):
        batch = generator[i]
        for label in np.argmax(batch[1], axis=1):
            classes.append(label)
    
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(classes),
        y=classes
    )
    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    return class_weight_dict

def main():
    # Create directories if they don't exist
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    # More aggressive data augmentation
    datagen = ImageDataGenerator(
        preprocessing_function=custom_preprocessing_function,
        validation_split=0.2,
        horizontal_flip=True,
        vertical_flip=False,  # Fingerprints usually have specific orientation
        rotation_range=15,    # Increased rotation range
        zoom_range=0.15,      # Increased zoom variation
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.05,     # Add shear transformation
        brightness_range=[0.8, 1.2]  # Add brightness variation
    )
    
    train_generator = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb',
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    validation_generator = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb',
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    # Print the class indices and distribution to understand dataset balance
    print("Class indices:", train_generator.class_indices)
    print("Training samples:", train_generator.samples)
    print("Validation samples:", validation_generator.samples)
    
    # Calculate class weights to handle imbalanced classes
    class_weights = get_class_weights(train_generator)
    print("Class weights:", class_weights)
    
    # Build the model
    model = build_model(num_classes=NUM_CLASSES, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), fine_tune=FINE_TUNE)
    model.summary()
    
    # TensorBoard callback for better monitoring
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=LOGS_DIR,
        histogram_freq=1,
        write_graph=True,
        write_images=True,
        update_freq='epoch'
    )
    
    # Enhanced callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy', 
            patience=10,  # Increased patience
            restore_best_weights=True, 
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy', 
            factor=0.2,  # More aggressive LR reduction
            patience=5, 
            min_lr=1e-7, 
            verbose=1
        ),
        ModelCheckpoint(
            filepath=MODEL_SAVE_PATH.replace('.h5', '_{epoch:02d}_{val_accuracy:.4f}.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
            mode='max'
        ),
        tensorboard_callback
    ]
    
    # Train the model with class weights (Removed workers and use_multiprocessing parameters)
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        class_weight=class_weights
    )
    
    # Plot and save training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(LOGS_DIR, 'training_history.png'))
    
    # Evaluate the model on the validation set
    print("\nEvaluating model on validation data...")
    val_results = model.evaluate(validation_generator, verbose=1)
    print(f"Validation Loss: {val_results[0]:.4f}")
    print(f"Validation Accuracy: {val_results[1] * 100:.2f}%")
    if len(val_results) > 2:
        print(f"Validation Precision: {val_results[2]:.4f}")
        print(f"Validation Recall: {val_results[3]:.4f}")
    
    # Save the final model
    final_model_path = MODEL_SAVE_PATH.replace('.h5', '_final.h5')
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

if __name__ == "__main__":
    main()

import tensorflow as tf
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

def build_model(num_classes, input_shape=(224, 224, 3), fine_tune=True):
    """
    Builds a CNN model using EfficientNetB3 as a base for improved accuracy.
    
    Parameters:
        num_classes (int): Number of classes.
        input_shape (tuple): Shape of the input images.
        fine_tune (bool): If True, unfreeze the last few layers of the base model for fine-tuning.
        
    Returns:
        model (tf.keras.Model): The compiled model.
    """
    inputs = Input(shape=input_shape)
    
    # Upgrade to EfficientNetB3 for better feature extraction
    base_model = tf.keras.applications.EfficientNetB3(
        include_top=False, weights='imagenet', input_tensor=inputs
    )
    
    # Fine-tuning strategy
    if fine_tune:
        base_model.trainable = True
        # Freeze earlier layers, unfreeze more layers for better feature adaptation
        for layer in base_model.layers[:-50]:  # Unfreeze more layers (50 instead of 20)
            layer.trainable = False
    else:
        base_model.trainable = False
    
    # Enhanced classification head with more regularization
    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)
    x = Dropout(0.6)(x)  # Increased dropout for stronger regularization
    x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    # Use a lower learning rate for fine-tuning
    if fine_tune:
        optimizer = tf.keras.optimizers.Adam(learning_rate=5e-5)  # Lower learning rate
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model
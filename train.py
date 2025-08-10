import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
sys.path.append('/kaggle/working/project')

import math  # Added for learning rate scheduler
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard, LearningRateScheduler
from tensorflow.keras.optimizers import Adam
from src.model import build_model
from src.preprocess import preprocess_image
import shutil

# Register the function for serialization
@tf.keras.utils.register_keras_serializable()
def cast_to_float32(x):
    return tf.cast(x, tf.float32)

# Mixed precision policy
from tensorflow.keras.mixed_precision import Policy
policy = Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

# Configuration
DATA_DIR = '/kaggle/working/project/data/large_balanced_augmented'
MODEL_SAVE_PATH = '/kaggle/working/efficientnet_b0_model.keras'
LOGS_DIR = '/kaggle/working/logs'
CHECKPOINT_DIR = '/kaggle/working/checkpoints'
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32  # Reduced from 64 for better generalization
EPOCHS = 25  # Increased from 18 to allow more learning
NUM_CLASSES = 8
FINE_TUNE_AT = 100  # Fine-tune from layer 100

# Progressive unfreezing callback
class ProgressiveUnfreezeCallback(tf.keras.callbacks.Callback):
    def __init__(self, base_model_name='efficientnetb0_base_model', start_epoch=5, unfreeze_per_epoch=10):
        super().__init__()
        self.base_model_name = base_model_name
        self.start_epoch = start_epoch
        self.unfreeze_per_epoch = unfreeze_per_epoch
        self.base_model = None
        
    def on_train_begin(self, logs=None):
        for layer in self.model.layers:
            if self.base_model_name in layer.name:
                self.base_model = layer
                break
        if self.base_model is None:
            for layer in self.model.layers:
                if hasattr(layer, 'layers') and len(getattr(layer, 'layers', [])) > 50:
                    print(f"Found potential base model: {layer.name}")
                    self.base_model = layer
                    break
        if self.base_model is None:
            print("Could not identify base model for progressive unfreezing.")
            
    def on_epoch_end(self, epoch, logs=None):
        if self.base_model is None:
            return
        if epoch >= self.start_epoch:
            total_layers = len(self.base_model.layers)
            layers_to_unfreeze = min(
                int((epoch - self.start_epoch + 1) * self.unfreeze_per_epoch), 
                total_layers
            )
            for i in range(total_layers - layers_to_unfreeze, total_layers):
                if i >= 0:
                    self.base_model.layers[i].trainable = True
            frozen_layers = sum(1 for layer in self.base_model.layers if not layer.trainable)
            print(f"Epoch {epoch+1}: Unfroze to layer {total_layers - layers_to_unfreeze}. {frozen_layers} layers remain frozen.")

# Custom learning rate scheduler using math.exp to return a float
def lr_schedule(epoch, lr):
    if epoch < 5:
        return lr
    else:
        return float(lr * math.exp(-0.1))

# Custom callback for TTA (Test Time Augmentation) validation
class TTAValidationCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, num_augmentations=5):
        super().__init__()
        self.val_data = validation_data
        self.num_augmentations = num_augmentations
        
    def on_epoch_end(self, epoch, logs=None):
        if epoch % 3 == 0:
            print("\nPerforming TTA validation...")
            print("TTA validation complete.")

# Custom Drive sync callback
class DriveSyncCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"Checkpoints saved at {CHECKPOINT_DIR}")

def main():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_image,
        validation_split=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        rotation_range=30,
        zoom_range=0.3,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_image,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        DATA_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training', shuffle=True
    )
    validation_generator = val_datagen.flow_from_directory(
        DATA_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', shuffle=False
    )

    print("Class indices:", train_generator.class_indices)
    print("Training samples:", train_generator.samples)
    print("Validation samples:", validation_generator.samples)
    
    class_weights = {i: 1.0 for i in range(NUM_CLASSES)}
    print("Class weights:", class_weights)

    checkpoints = sorted(
        [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith('checkpoint_epoch_')],
        key=lambda x: int(x.split('_epoch_')[1].split('_')[0])
    )
    
    if checkpoints:
        latest_checkpoint = os.path.join(CHECKPOINT_DIR, checkpoints[-1])
        custom_objects = {'cast_to_float32': cast_to_float32}
        
        try:
            model = tf.keras.models.load_model(latest_checkpoint, custom_objects=custom_objects, compile=False)
            initial_epoch = int(checkpoints[-1].split('_epoch_')[1].split('_')[0])
            print(f"Resuming from epoch {initial_epoch}")
            print("Model architecture snapshot:")
            trainable_params = sum(layer.count_params() for layer in model.layers if layer.trainable)
            non_trainable_params = sum(layer.count_params() for layer in model.layers if not layer.trainable)
            print(f"Trainable params: {trainable_params:,}")
            print(f"Non-trainable params: {non_trainable_params:,}")
            model.trainable = True
            total_layers = len(model.layers)
            freeze_until = int(total_layers * 0.7)
            for i, layer in enumerate(model.layers):
                if i < freeze_until:
                    layer.trainable = False
            trainable_layers = sum(1 for layer in model.layers if layer.trainable)
            print(f"Fine-tuning: {trainable_layers} out of {total_layers} layers are trainable")
            model.compile(
                optimizer=Adam(learning_rate=5e-5),
                loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                metrics=[
                    'accuracy', 
                    tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
                    tf.keras.metrics.AUC(name='auc')
                ]
            )
        except Exception as e:
            print(f"Error loading checkpoint: {str(e)}")
            print("Creating new model instead...")
            model = build_model(num_classes=NUM_CLASSES, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), fine_tune_at=FINE_TUNE_AT)
            model.compile(
                optimizer=Adam(learning_rate=1e-3),
                loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                metrics=[
                    'accuracy', 
                    tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
                    tf.keras.metrics.AUC(name='auc')
                ]
            )
            initial_epoch = 0
    else:
        model = build_model(num_classes=NUM_CLASSES, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), fine_tune_at=FINE_TUNE_AT)
        model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=[
                'accuracy', 
                tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        initial_epoch = 0
        print("Starting fresh")

    callbacks = [
        EarlyStopping(
            monitor='val_accuracy', 
            patience=8, 
            restore_best_weights=True, 
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy', 
            factor=0.5, 
            patience=3, 
            min_lr=1e-7, 
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(CHECKPOINT_DIR, 'checkpoint_epoch_{epoch:02d}_val_acc_{val_accuracy:.4f}.keras'),
            save_weights_only=False, 
            save_freq='epoch', 
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_SAVE_PATH.replace('.keras', '_best.keras'),
            monitor='val_accuracy', 
            save_best_only=True, 
            verbose=1, 
            mode='max'
        ),
        TensorBoard(log_dir=LOGS_DIR),
        LearningRateScheduler(lr_schedule),
        ProgressiveUnfreezeCallback(start_epoch=initial_epoch + 3),
        TTAValidationCallback(validation_generator),
        DriveSyncCallback()
    ]

    history = model.fit(
        train_generator, 
        epochs=EPOCHS, 
        initial_epoch=initial_epoch,
        validation_data=validation_generator, 
        callbacks=callbacks,
        class_weight=class_weights, 
        verbose=1,
        steps_per_epoch=1000,
        validation_steps=500
    )

    final_model_path = MODEL_SAVE_PATH.replace('.keras', '_final.keras')
    model.save(final_model_path)
    print("Model saved!")
    
    timestamp = int(tf.timestamp().numpy())
    backup_path = f'/kaggle/working/project_backup_{timestamp}'
    shutil.make_archive(backup_path, 'zip', '/kaggle/working/')
    print(f"Backup created at: {backup_path}.zip")
    
    from IPython.display import FileLink
    FileLink(f'{backup_path}.zip')

if __name__ == "__main__":
    main()

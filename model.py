import tensorflow as tf
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout, BatchNormalization, Lambda
from tensorflow.keras.layers import Conv2D, multiply, Reshape, SpatialDropout2D, Activation
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

# Register cast_to_float32
@tf.keras.utils.register_keras_serializable()
def cast_to_float32(x):
    return tf.cast(x, tf.float32)

def squeeze_excite_block(input_tensor, ratio=16):
    filters = input_tensor.shape[-1]
    se_shape = (1, 1, filters)
    se = GlobalAveragePooling2D()(input_tensor)
    se = Reshape(se_shape)(se)
    se = Dense(filters // ratio, activation='swish', kernel_initializer='he_normal', use_bias=False)(se)
    se = Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    return multiply([input_tensor, se])

def spatial_attention(input_tensor):
    kernel_size = 7
    avg_pool = tf.reduce_mean(input_tensor, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(input_tensor, axis=-1, keepdims=True)
    concat = tf.concat([avg_pool, max_pool], axis=-1)
    concat = Conv2D(1, kernel_size, padding='same', activation='sigmoid',
                    kernel_initializer='he_normal', use_bias=False)(concat)
    return multiply([input_tensor, concat])

def build_model(num_classes=8, input_shape=(224, 224, 3), fine_tune_at=100):
    inputs = Input(shape=input_shape, name='input_layer')

    base_model = tf.keras.applications.EfficientNetB2(
        include_top=False,
        weights='imagenet',
        input_tensor=inputs,
        name='efficientnetb2_base_model'
    )

    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    trainable_layers = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Fine-tuning from layer {fine_tune_at} ({trainable_layers} out of {len(base_model.layers)} layers trainable)")

    x = base_model.output
    x = squeeze_excite_block(x)
    x = spatial_attention(x)
    x = GlobalAveragePooling2D(name='global_avg_pooling')(x)

    x = BatchNormalization(name='bn_1', momentum=0.9)(x)
    x = SpatialDropout2D(0.3, name='spatial_dropout_1')(Reshape((1, 1, x.shape[-1]))(x))
    x = Reshape((x.shape[-1],))(x)

    x = Dense(512, kernel_regularizer=l2(0.001), name='dense_1')(x)
    x = BatchNormalization(name='bn_2', momentum=0.9)(x)
    x = Activation('swish', name='activation_1')(x)
    x = Dropout(0.3, name='dropout_1')(x)

    x = Dense(256, kernel_regularizer=l2(0.0005), name='dense_2')(x)
    x = BatchNormalization(name='bn_3', momentum=0.9)(x)
    x = Activation('swish', name='activation_2')(x)
    x = Dropout(0.2, name='dropout_2')(x)

    x = Dense(num_classes, activation=None, name='logits')(x)
    x = BatchNormalization(name='bn_4', momentum=0.9)(x)
    x = Activation('softmax', name='predictions')(x)

    outputs = Lambda(cast_to_float32, name='output_cast')(x)

    model = Model(inputs=inputs, outputs=outputs, name='EfficientNetB2_Enhanced_Classifier')

    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(p) for p in model.trainable_weights)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    return model

def tta_predict(model, image, n_augmentations=10):
    augmentations = [
        lambda x: x,
        lambda x: tf.image.flip_left_right(x),
        lambda x: tf.image.flip_up_down(x),
        lambda x: tf.image.rot90(x, k=1),
        lambda x: tf.image.rot90(x, k=2),
        lambda x: tf.image.rot90(x, k=3),
        lambda x: tf.image.random_brightness(x, 0.2),
        lambda x: tf.image.random_contrast(x, 0.8, 1.2),
        lambda x: tf.image.random_saturation(x, 0.8, 1.2),
        lambda x: tf.image.random_hue(x, 0.1),
    ]
    predictions = []
    for i in range(min(n_augmentations, len(augmentations))):
        aug_img = augmentations[i](image)
        pred = model.predict(tf.expand_dims(aug_img, axis=0))
        predictions.append(pred)
    return tf.reduce_mean(predictions, axis=0)

if __name__ == "__main__":
    model = build_model(num_classes=8, input_shape=(224, 224, 3), fine_tune_at=100)
    model.summary()

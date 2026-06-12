import tensorflow as tf

def build_cnn_gru_model(sequence_length=30, num_features=99, num_classes=4,
                        gru_units=128, dropout_rate=0.3):
    inputs = tf.keras.layers.Input(shape=(sequence_length, num_features))

    x = tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.GRU(units=gru_units, return_sequences=False)(x)

    x = tf.keras.layers.Dropout(rate=dropout_rate)(x)
    x = tf.keras.layers.Dense(units=64, activation='relu')(x)
    outputs = tf.keras.layers.Dense(units=num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model
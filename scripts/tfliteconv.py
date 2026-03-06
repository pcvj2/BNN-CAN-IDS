import tensorflow as tf
from larq.layers import QuantConv2D  # Import the custom layer

# Load the TensorFlow model (replace with your model's path)
model = tf.keras.models.load_model('model.h5',
    custom_objects={'QuantConv2D': QuantConv2D}  # Register the custom layer
)

# Convert to TFLite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

print("TFLite model has been successfully saved as 'model.tflite'.")

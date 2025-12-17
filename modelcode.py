import numpy as np
from keras.models import model_from_json, Model
import joblib
from keras.preprocessing import image
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf

# File paths
efficientnet_model_json_path = 'efficientnet_model.json'
efficientnet_weights_path = 'efficientnet_model.weights.h5'
googlenet_model_json_path = 'googlenet_model.json'
googlenet_weights_path = 'googlenet_model.weights.h5'
meta_learner_path = 'meta_learner.pkl'

# Load EfficientNet model
with open(efficientnet_model_json_path, 'r') as json_file:
    efficientnet_model = model_from_json(json_file.read())
efficientnet_model.load_weights(efficientnet_weights_path)

# Load GoogLeNet model
with open(googlenet_model_json_path, 'r') as json_file:
    googlenet_model = model_from_json(json_file.read())
googlenet_model.load_weights(googlenet_weights_path)

# Load meta-learner
meta_learner = joblib.load(meta_learner_path)

# Preprocessing function for images
def preprocess_image(img_path, target_size):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    return img_array

# Grad-CAM function
def grad_cam(model, img_array, last_conv_layer_name, pred_index=None):
    """
    Generates a Grad-CAM heatmap for the given model and image.
    
    Args:
        model: The deep learning model.
        img_array: Preprocessed image array.
        last_conv_layer_name: Name of the last convolutional layer in the model.
        pred_index: Index of the predicted class. If None, the top predicted class is used.
        
    Returns:
        heatmap: Grad-CAM heatmap as a 2D numpy array.
    """
    # Get the last convolutional layer
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Get the gradient of the predicted class with respect to the output feature map
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Compute gradients
    grads = tape.gradient(class_channel, conv_outputs)

    # Compute guided gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply the gradients by the feature map
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Normalize the heatmap
    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    return heatmap

# Function to overlay the heatmap on the original image
def overlay_heatmap(heatmap, img_path, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlays the Grad-CAM heatmap on the original image.
    
    Args:
        heatmap: Grad-CAM heatmap.
        img_path: Path to the original image.
        alpha: Opacity of the heatmap overlay.
        colormap: OpenCV colormap to use for heatmap visualization.
        
    Returns:
        superimposed_img: Image with heatmap overlay.
    """
    img = cv2.imread(img_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    superimposed_img = cv2.addWeighted(heatmap, alpha, img, 1 - alpha, 0)
    return superimposed_img

# Input: image path and HbA1c level
img_path = r"T:\Deep learning\sample.jpeg"  # Replace with your image path
hba1c_level = 9.5  # Example HbA1c level

# Preprocess the input image
input_image = preprocess_image(img_path, target_size=(300, 300))

# Get predictions from EfficientNet and GoogLeNet
efficientnet_prediction = efficientnet_model.predict(input_image)
googlenet_prediction = googlenet_model.predict(input_image)

# Combine predictions and HbA1c level
combined_features = np.concatenate([
    efficientnet_prediction.flatten(),
    googlenet_prediction.flatten(),
    [hba1c_level]
])

# Reshape for the meta-learner
combined_features = combined_features.reshape(1, -1)

# Make final prediction using meta-learner
final_prediction = meta_learner.predict(combined_features)
final_prediction_proba = meta_learner.predict_proba(combined_features)

# Display the results
print(f"Final Prediction: {final_prediction[0]}")
print(f"Prediction Probabilities: {final_prediction_proba}")

# Generate Grad-CAM heatmap for EfficientNet
efficientnet_heatmap = grad_cam(efficientnet_model, input_image, last_conv_layer_name="top_conv")
efficientnet_overlay = overlay_heatmap(efficientnet_heatmap, img_path)

# Generate Grad-CAM heatmap for GoogLeNet
googlenet_heatmap = grad_cam(googlenet_model, input_image, last_conv_layer_name="conv2d_92")
googlenet_overlay = overlay_heatmap(googlenet_heatmap, img_path)

# Plot the heatmaps
plt.figure(figsize=(12, 6))

# EfficientNet Grad-CAM
plt.subplot(1, 2, 1)
plt.title("EfficientNet Grad-CAM")
plt.imshow(cv2.cvtColor(efficientnet_overlay, cv2.COLOR_BGR2RGB))
plt.axis('off')

# GoogLeNet Grad-CAM
plt.subplot(1, 2, 2)
plt.title("GoogLeNet Grad-CAM")
plt.imshow(cv2.cvtColor(googlenet_overlay, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.tight_layout()
plt.show()
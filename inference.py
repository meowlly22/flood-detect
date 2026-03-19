import argparse
import os
import cv2
import numpy as np
import tensorflow as tf

def predict_on_image(model_path, image_path):
    print(f"Loading model from {model_path}...")
    if not os.path.exists(model_path):
        print(f"Error: Model path '{model_path}' does not exist.")
        return

    model = tf.keras.models.load_model(model_path)
    
    print(f"Loading image from {image_path}...")
    if not os.path.exists(image_path):
        print(f"Error: Image path '{image_path}' does not exist.")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image at {image_path}. Check if it's a valid image file supported by OpenCV.")
        return
    
    # Needs to match the model input shape (1, 512, 512, 3)
    if image.shape != (512, 512, 3):
        print(f"Warning: Image shape is {image.shape}, expected (512, 512, 3). Resizing...")
        image = cv2.resize(image, (512, 512))

    # Add batch dimension and convert to float32
    input_tensor = np.expand_dims(image, axis=0).astype('float32')
    
    print("Running inference...")
    # Output is a softmax over 2 classes
    predictions = model.predict(input_tensor)
    
    no_flood_prob = predictions[0][0]
    flood_prob = predictions[0][1]
    
    print("\n--- Results ---")
    print(f"No Flood Probability: {no_flood_prob:.4f}")
    print(f"Flood Probability:    {flood_prob:.4f}")
    
    if flood_prob > 0.5:
        print("Prediction: FLOOD DETECTED")
    else:
        print("Prediction: NO FLOOD")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Infer flood detection from an input image")
    parser.add_argument("--model", type=str, default="my_model", help="Path to the trained SavedModel directory")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image (e.g., stacked .tif)")
    
    args = parser.parse_args()
    
    # Adjust paths if run from a different directory
    model_path = args.model
    if not os.path.exists(model_path) and os.path.exists(os.path.join(os.path.dirname(__file__), args.model)):
        model_path = os.path.join(os.path.dirname(__file__), args.model)
        
    image_path = args.image
    
    predict_on_image(model_path, image_path)

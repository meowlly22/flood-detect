import os
import json
import rasterio
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

import tensorflow as tf
import keras
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from keras.optimizers import Adam

def load_data():
    data = [] 
    images = []
    labels = []
    
    rootdir = 'SEN12FLOOD'
    s2list_path = os.path.join(rootdir, 'S2list.json')
    
    if not os.path.exists(s2list_path):
        print("S2list.json not found")
        return np.array([]), np.array([])
        
    s2list = json.load(open(s2list_path, 'r'))
    processed_count = 0
    
    for folder_id, scenes in s2list.items():
        if folder_id == 'count': continue
        if not isinstance(scenes, dict): continue
        
        for scene_id, scene_info in scenes.items():
            if not isinstance(scene_info, dict): continue
            prefix = scene_info.get('filename')
            if not prefix: continue
            
            folder_path = os.path.join(rootdir, folder_id)
            stack_path = os.path.join(folder_path, f"{prefix}_stack.tif")
            
            if not os.path.exists(stack_path):
                continue
                
            try:
                # Open the img
                image = cv2.imread(stack_path)
                if image is None: continue
                
                label_bool = scene_info.get("FLOODING", False)
                label = 1 if label_bool else 0
                
                # Append the image and its corresponding label to the output
                images.append(image)
                labels.append(label)
                processed_count += 1
            except Exception as e:
                print(f"Error loading {stack_path}: {e}")
                pass
        
    print(f"Total number of samples loaded = {processed_count}")
        
    images = np.array(images, dtype='float32')
    labels = np.array(labels, dtype='int32')
    
    return images, labels

def plot_accuracy_loss(history):
    """
        Plot the accuracy and the loss during the training of the nn.
    """
    fig = plt.figure(figsize=(10,5))

    # Plot accuracy
    plt.subplot(221)
    # TF 2 expects 'accuracy' instead of 'acc'
    acc_key = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
    
    plt.plot(history.history.get(acc_key, []),'bo--', label = "acc")
    plt.plot(history.history.get(val_acc_key, []), 'ro--', label = "val_acc")
    plt.title("train_acc vs val_acc")
    plt.ylabel("accuracy")
    plt.xlabel("epochs")
    plt.legend()

    # Plot loss function
    plt.subplot(222)
    plt.plot(history.history.get('loss', []),'bo--', label = "loss")
    plt.plot(history.history.get('val_loss', []), 'ro--', label = "val_loss")
    plt.title("train_loss vs val_loss")
    plt.ylabel("loss")
    plt.xlabel("epochs")

    plt.legend()
    plt.show()

if __name__ == '__main__':
    print("Loading data...")
    images, labels = load_data()
    
    if len(images) > 0:
        (unique, counts) = np.unique(labels, return_counts=True)
        counts_dict = dict(zip(unique, counts))
        print(f"The number of images containing flooded areas is {counts_dict.get(1, 0)}")
        print(f"While the number of images clean from floods is {counts_dict.get(0, 0)}")

        # Split into training and testing
        train_images, test_images, train_labels, test_labels = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels)

        print(f"Training samples: {len(train_images)}")
        print(f"Testing samples: {len(test_images)}")

        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(512, 512, 3)), 
            tf.keras.layers.MaxPooling2D(2,2),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2,2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(2, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        print("Training model...")
        history = model.fit(train_images, train_labels, batch_size=28, epochs=5, validation_split=0.2)
        
        model.save("my_model")
        
        plot_accuracy_loss(history)
        
        print("Evaluating on test data...")
        test_loss, test_acc = model.evaluate(test_images, test_labels)
        print(f"Test Accuracy: {test_acc}")
    else:
        print("No data found to train.")

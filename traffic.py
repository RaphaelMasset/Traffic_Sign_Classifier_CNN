import cv2
import numpy as np
import os
import sys
import tensorflow as tf

from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image arrays and labels for all image files
    images, labels = load_data(sys.argv[1])

    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    model.evaluate(x_test,  y_test, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")




def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    Assume `data_dir` has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """
    images = []#store numpy array
    labels = []#store integer category number
    #os.listdir(data_dir): list all category as string
   
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".ppm"):
                file_path = os.path.join(root, file)
                image = cv2.imread(file_path)
                images.append(cv2.resize(image, (30, 30)))
                labels.append(int(os.path.basename(root)))
                #count += 1
                #if count > 100:  # LIMIT TO 100 IMAGES FOR TEST
                #    break
    return images, labels


def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.
    """
      
    #params nb is (filter_height × filter_width × input_channels) + 1 bias
    #layer need 1D tensor ; flatten reshapes the 3D into 1D vector
    #3D tensor e.g. Height×Width×Channels 15×15×32 -> 7200 

    #sequential for stacking layers in order
    model = tf.keras.models.Sequential([
        tf.keras.Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        #add a convolutional layer, 
        # 32 filters is good starting point and maybe increease in the future of feature detector, 
        # more increase overfitting risk and capacity of detecting details like edges and textures, it also lenghten training duration  
        # (3,3) filter kernel size, bigger filters see larger areas at once but require more parameters
        tf.keras.layers.SeparableConv2D(64, (4, 4)),  
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
    
        #reduce image are by two
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        tf.keras.layers.Flatten(),
        #relu turns negative values into 0, 128 neurons connected to all inputs
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax")
    ])
    
    #adam is defaultly good
    #loos funtion mesure model prediciton match
    #metrics for what to monitor
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model





if __name__ == "__main__":
    main()

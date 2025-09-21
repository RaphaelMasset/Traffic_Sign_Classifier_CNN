# README.md

# Traffic Sign Recognition with Convolutional Neural Networks

A Python project using a Convolutional Neural Network (CNN) to classify traffic sign images from the German Traffic Sign dataset.

## Overview

Loads traffic sign images from a directory structured by category.

Preprocesses images to a uniform size (30×30 pixels).

Splits data into training and testing sets.

Implements a CNN with convolutional, pooling, batch normalization, dropout, and dense layers.

Trains the model using categorical cross-entropy loss and Adam optimizer.

Optionally saves the trained model to an .h5 file.

## Usage

### Windows

```cmd
python traffic.py data_directory [model.h5]
```

### macOS / Linux

```bash
python3 traffic.py data_directory [model.h5]
```

data_directory: Path to the root directory containing subdirectories 0 to 42 for each traffic sign category.

[model.h5] (optional): File path to save the trained model.

## Example Session

```bash
$ python3 traffic.py gtsrb_dataset traffic_model.h5
Found 39209 images belonging to 43 categories.
Training CNN...
Epoch 1/10
...
Epoch 10/10
Model saved to traffic_model.h5.
```

## Data Format

The dataset directory should contain one folder per category, numbered 0 to 42.

Each category folder should contain .ppm image files.

Example structure:

```
data_directory/
├── 0/
│ ├── img1.ppm
│ ├── img2.ppm
│ └── ...
├── 1/
│ ├── img1.ppm
│ └── ...
...
├── 42/
│ └── ...
```

## Architecture and Model Evolution

Progression of CNN models with improvements and experimental notes:

Model 1: Initial Conv2D (32 filters, 3×3), input shape warning resolved. Accuracy 88.01%, Loss 0.6611.

Model 2: Sequential API, Conv2D 32 filters. Accuracy 93.25%, Loss 0.4247.

Model 2.5: Added Conv2D 64 filters + MaxPooling. Accuracy 96.46%, Loss 0.2221.

Model 3: Added Dropout(0.1). Accuracy 96.11%, Loss 0.2385. Minor effect.

Model 4: Increased Dropout to 0.15. Accuracy 96.10%, Loss 0.1826. Slight improvement.

Model 5: Replaced first Conv2D with SeparableConv2D (32 filters). Accuracy 96.90%, Loss 0.1337. Reduced overfitting.

Model 6: Added BatchNormalization. Accuracy 97.86%, Loss 0.0819. Significant improvement.

Model 7: Increased filters to 128 in SeparableConv2D. Accuracy 97.45%, Loss 0.1099. Slight drop.

Model 8: Both Conv layers at 64 filters. Accuracy 97.89%, Loss 0.0886. Comparable to Model 6.

Model 9 (final): First layer kernel size 4×4 in SeparableConv2D. Accuracy 98.51%, Loss 0.0728. Faster and more efficient.

### Notes

SeparableConv2D reduced parameters and training time compared to standard Conv2D.

BatchNormalization stabilized training and improved accuracy.

Dropout tuned to 0.15 for a balance of regularization and model capacity.

Final architecture achieves high accuracy (~98.5%) with minimal loss.
# Data Normalization Techniques for Improved Image Recognition

Project: CIFAR-10 CNN comparison of Min-Max vs Z-score normalization and modern optimization techniques.

## Project overview

This repository contains a single ipynb that builds, trains and evaluates two convolutional neural networks on the CIFAR-10 dataset:

- `model_baseline`: A simple CNN trained on Min-Max scaled data (pixels in [0,1]).
- `model_normalized` (optimized): Same task but with Z-score normalization (per-channel mean/std from train set), BatchNormalization, Dropout, He initialization, and the Adam optimizer. Training uses EarlyStopping and ReduceLROnPlateau callbacks.

The goal is to demonstrate the effect of preprocessing (Min-Max vs Z-score) and modern training techniques on test accuracy.

## Files in this workspace

- `Machine_Learning_Project.ipynb` - Main Colab Notebook containing all code: data loading, preprocessing methods, model definitions, training, evaluation, and visualizations.
- `Project_Report(Praveen & Amar).pdf` - Project report describing methodology, experiments, and results (attached PDF).

## Dependencies

This project was developed with Python and TensorFlow. Install the minimal required packages with pip:

```powershell
pip install --upgrade pip
pip install tensorflow numpy matplotlib
```

Recommended (optional) extras for a nicer dev environment:

```powershell
pip install jupyterlab notebook ipykernel
```

If you have a GPU and want to use it, install the appropriate TensorFlow (GPU) build and drivers following TensorFlow's official docs.

## Quick start — Run the notebook

1. Open the notebook in JupyterLab, VS Code, or Google Colab:

	 - Open `Machine_Learning_Project.ipynb` in VS Code's notebook UI.

2. Run the cells sequentially. The CIFAR-10 dataset will be downloaded automatically the first time the loading cell runs.

## Training instructions

- The notebook contains two training sections: one for the baseline model (Min-Max scaling) and one for the optimized model (Z-score + BatchNorm + Dropout + Adam).
- Execute the cell that creates and compiles `model_baseline` and then the `model_baseline.fit(...)` cell to train the baseline.
- Execute the cells that compute train-set mean/std (used for Z-score) and create `model_normalized`, then run the `model_normalized.fit(...)` cell. The training uses EarlyStopping and ReduceLROnPlateau so it will stop automatically when validation loss stops improving.

Training tips:
- Use GPU (if available) to speed up training. Ensure TensorFlow detects the GPU by running `tf.config.list_physical_devices('GPU')` in a cell.
- If training takes too long, reduce `epochs` or train on a subset of the training data for quick experiments.

## Save and load the optimized model (recommended)

After training the optimized model, save the model and the normalization statistics so you can perform inference later with the same preprocessing:

Example notebook cell (add at end of notebook):

```python
# Save model
# Data Normalization Techniques for Improved Image Recognition

Short and professional README tailored for GitHub.

## Overview

This repository compares two CNN workflows on CIFAR-10 to demonstrate the impact of data normalization and modern training practices:

- Baseline: Min-Max scaling (pixels in [0,1]).
- Optimized: Z-score normalization (train-set mean/std), BatchNorm, Dropout, He initialization and Adam optimizer.

The experiments, results and visualizations are implemented in Jupyter notebooks included below.

## Repository contents

- `Machine_Learning_Project.ipynb` — experiment notebook: data loading, model definitions, training, evaluation and plots.
- `Model_Testing.ipynb` — inference & testing utilities (Colab-friendly): model loading, mean/std handling, test visualization and user-image upload inference.
- `Project_Report(Praveen & Amar).pdf` — project report and analysis.
- `requirements.txt` — pinned Python package versions for reproducible environments.

## Requirements

Recommended environment (Python 3.8+). Install pinned dependencies:

```powershell
pip install -r requirements.txt
```

If you prefer manual install: TensorFlow 2.x, NumPy, Matplotlib and Pillow are required; Jupyter is optional.

## Quick start

1. Open `MLCS_Project (2).ipynb` in JupyterLab, VS Code, or Google Colab.
2. Run cells to train the baseline and optimized models. CIFAR-10 is downloaded automatically by Keras.
3. (Optional) Save the optimized model and preprocessing stats (mean/std) after training — example snippet below.
4. Use `Model_Testing.ipynb` to load the saved model and run inference on test or user-uploaded images.

## Save / Export (recommended)

At the end of training, save the optimized model and the exact preprocessing statistics used during training:

```python
# Save model and preprocessing stats
model_optimized.save('my_optimized_cifar10_model.keras')  # or use '.h5'
import numpy as np
np.save('train_mean.npy', mean)
np.save('train_std.npy', std)
```

Keeping `mean` and `std` ensures inference uses identical normalization.

## Inference (example)

Load the model and preprocessing stats, then prepare and predict on a 32x32 RGB image:

```python
from tensorflow import keras
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model and stats
model = keras.models.load_model('my_optimized_cifar10_model.keras')
mean = np.load('train_mean.npy')
std = np.load('train_std.npy')

# Prepare image
img = image.load_img('example.png', target_size=(32,32))
arr = image.img_to_array(img).astype('float32')
arr = np.expand_dims(arr, axis=0)
arr = (arr - mean) / (std + 1e-7)

# Predict
pred = model.predict(arr)
label = int(pred.argmax())
```

## Model testing notes

- `Model_Testing.ipynb` includes robust helpers (`prepare_image`, `predict_image`) that:
  - Resize, cast and batch images, apply train-set Z-score normalization, and call `model.predict` with error handling.
- In Colab the notebook mounts Google Drive by default; change the `model_load_path` if your model location differs.
- If load errors occur (custom layers / version mismatch), recreate the `model_optimized` architecture and load weights instead.

## Troubleshooting

- Input shape errors: ensure inputs to `model.predict` are NumPy arrays of shape `(1, 32, 32, 3)` and dtype `float32`.
- Model load errors: confirm TensorFlow versions used for training and inference match; use weights loading if necessary.

## License & authors

See `Project_Report(Praveen & Amar).pdf` for authorship information. Add license information as needed before publishing.


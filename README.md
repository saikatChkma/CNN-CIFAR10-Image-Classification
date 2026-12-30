# CIFAR-10 Image Classification using CNN

A Convolutional Neural Network (CNN) built with **PyTorch** to classify images from the CIFAR-10 dataset into 10 different categories.

## Project Overview

This project demonstrates an end-to-end image classification workflow:

1. Download and load the CIFAR-10 dataset.
2. Preprocess and normalize images using `torchvision.transforms`.
3. Create training and testing DataLoaders.
4. Build a CNN using convolutional, ReLU, max-pooling, and fully connected layers.
5. Train the model using Cross-Entropy Loss and the Adam optimizer.
6. Track training and validation loss.
7. Save and reload the model with the best validation loss.
8. Evaluate classification accuracy.

## Dataset: CIFAR-10

CIFAR-10 contains **60,000 color images** of size **32 × 32 pixels** across 10 classes.

- Training set: 50,000 images
- Test set: 10,000 images
- Number of classes: 10
- Image channels: 3 (RGB)

The 10 classes are:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

### How is the dataset downloaded?

The dataset is downloaded automatically by `torchvision.datasets.CIFAR10` when the notebook cell below is executed:

```python
from torchvision.datasets import CIFAR10

trainset = CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

testset = CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
```

Explanation of the parameters:

| Parameter | Meaning |
|---|---|
| `root="./data"` | The dataset will be stored in a folder named `data` in the current working directory (normally the project folder when the notebook is run from there). |
| `train=True` | Loads the 50,000-image training split. |
| `train=False` | Loads the 10,000-image test split. |
| `download=True` | Downloads CIFAR-10 automatically if it is not already present in the specified location. If it is already downloaded, it reuses the local files. |
| `transform=transform` | Applies the image preprocessing transformations whenever an image is loaded. |

**Where will the data folder be created?**

If the notebook is run from the project root, the folder structure will look similar to this after the first run:

```text
CNN-CIFAR10-Image-Classification/
│
├── data/
│   └── cifar-10-batches-py/
│       ├── batches.meta
│       ├── data_batch_1
│       ├── data_batch_2
│       ├── data_batch_3
│       ├── data_batch_4
│       ├── data_batch_5
│       └── test_batch
│
├── CNN_For_CIFAR10.ipynb
├── best_model.pt
└── README.md
```

The exact internal files are managed by torchvision. You do not need to download the dataset manually or upload the `data/` folder to GitHub. It is better to exclude this downloaded dataset folder from the repository because it is large and can be recreated by running the notebook with `download=True`.

> **Important:** `./data` is a relative path. It is created relative to the notebook's current working directory, which may differ depending on how Jupyter is launched.

## Image Preprocessing

The project uses:

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])
```

- `ToTensor()` converts a PIL image or NumPy image into a PyTorch tensor and scales pixel values from `[0, 255]` to `[0, 1]`.
- `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` normalizes the three RGB channels using mean `0.5` and standard deviation `0.5`. This maps values approximately from `[0, 1]` to `[-1, 1]`.

## DataLoader

The notebook uses a batch size of 64:

```python
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64)
```

The training data is shuffled at each epoch. The test data is not shuffled.

## CNN Architecture

The model contains three convolutional blocks followed by fully connected layers.

| Layer | Configuration |
|---|---|
| Input | 3 × 32 × 32 RGB image |
| Conv2D + ReLU | 3 input channels → 32 output channels |
| MaxPool2D | 2 × 2 |
| Conv2D + ReLU | 32 → 64 channels |
| MaxPool2D | 2 × 2 |
| Conv2D + ReLU | 64 → 128 channels |
| MaxPool2D | 2 × 2 |
| Flatten | 128 × 4 × 4 = 2048 features |
| Fully connected + ReLU | 2048 → 256 |
| Output layer | 256 → 10 classes |

## Model Training

- Loss function: `nn.CrossEntropyLoss()`
- Optimizer: `optim.Adam(model.parameters())`
- Epochs: `10`
- Batch size: `64`
- Best model selection: lowest validation loss

The model weights are saved in `best_model.pt` whenever the validation loss improves:

```python
torch.save(model.state_dict(), "best_model.pt")
```

The saved weights are loaded with:

```python
model.load_state_dict(torch.load("best_model.pt"))
```

## Results

The recorded training run produced the following results:

- Epochs: 10
- Best validation loss: approximately **0.7578** (Epoch 5)
- Test accuracy reported by the notebook: **75.33%**

### Training and Validation Loss

The notebook plots training loss and validation loss across the 10 epochs. Training loss decreases throughout training, while validation loss reaches its lowest recorded value at Epoch 5 and then increases. This may indicate overfitting in later epochs.

**Evaluation note:** In this notebook, `testset` / `testloader` is used both for validation during training and for the final accuracy calculation. Therefore, the reported 75.33% is the notebook's test-set accuracy, but it is not an untouched, independent final test estimate. For a stricter evaluation, split the original training data into training and validation sets, and reserve the official test set for one final evaluation.

## Requirements

Install the required libraries:

```bash
pip install torch torchvision matplotlib pandas jupyter
```

## How to Run

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Install the required libraries.
4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `CNN_For_CIFAR10.ipynb`.
6. Run the notebook cells in order.

The CIFAR-10 dataset will be downloaded automatically into the `data/` folder on the first run. The notebook will train the CNN and save `best_model.pt` in the current working directory.

## Technologies Used

- Python
- PyTorch
- Torchvision
- CNN (Convolutional Neural Network)
- Matplotlib
- Pandas
- Jupyter Notebook

## Repository Structure

```text
CNN-CIFAR10-Image-Classification/
│
├── CNN_For_CIFAR10.ipynb   # Complete implementation and experiments
├── best_model.pt           # Saved model weights
├── README.md               # Project documentation
└── data/                   # Downloaded automatically; not required in GitHub
```

## Future Improvements

- Use a separate validation split and keep the official test set untouched until final evaluation.
- Add data augmentation.
- Train for more epochs with learning-rate scheduling.
- Add a confusion matrix and per-class precision/recall.
- Experiment with deeper CNN architectures.

## Author

**Saikat Chakma**

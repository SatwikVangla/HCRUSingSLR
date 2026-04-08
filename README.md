# Handwritten Character Recognition Using Simple ML Models

This repository contains a set of Jupyter notebooks exploring handwritten character recognition on the EMNIST letters dataset using baseline machine learning approaches such as linear regression, logistic regression, and k-nearest neighbors.

## Project Scope

The notebooks focus on:

- loading and preprocessing EMNIST letter images
- flattening grayscale character images into feature vectors
- training simple classifiers without deep learning
- comparing model behavior under image noise
- plotting accuracy trends across noise levels

## Notebooks

- `HandWrittenCharacterLinearRegression.ipynb`: linear regression experiments for handwritten character recognition on EMNIST letters
- `HandwrittenUsingLogistic.ipynb`: logistic regression experiments with clean data and Gaussian noise
- `LogisticRegression.ipynb`: logistic regression practice and handwritten character recognition with additional noise experiments
- `LogRegRevisited.ipynb`: extended logistic regression comparison across speckle, Gaussian, salt-and-pepper, and Poisson noise
- `KNN.ipynb`: k-nearest neighbors baseline on clean and noisy EMNIST letter images
- `PLOTS.ipynb`: visualization notebook for plotting model accuracy versus noise level
- `LinearRegression.ipynb`: simple linear regression practice notebook
- `MultiDimLInReg.ipynb`: multidimensional linear regression practice notebook

## Dataset

The project includes a local `character_dataset/` directory containing EMNIST-related files. The notebooks also load EMNIST through `tensorflow_datasets`, especially the `emnist/letters` split.

Because the dataset directory is large and reproducible, it is excluded from git tracking by default.

## Dependencies

The notebooks use Python libraries such as:

- `tensorflow_datasets`
- `numpy`
- `matplotlib`
- `Pillow`
- `scikit-image`

Install them in your environment before running the notebooks.

## Running The Notebooks

1. Create and activate a Python environment.
2. Install the required packages.
3. Launch Jupyter Notebook or JupyterLab in this directory.
4. Open the notebook you want to run.

## Notes

- These notebooks are exploratory and may duplicate some preprocessing or evaluation logic across files.
- Several experiments study robustness under synthetic image noise rather than optimizing for production-grade accuracy.

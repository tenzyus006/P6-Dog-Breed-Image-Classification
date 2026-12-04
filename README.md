# P6 – Dog Breed Image Classification Using Deep Learning

## Project Overview

This project focuses on classifying dog images into three breeds using Deep Learning and Convolutional Neural Networks (CNNs).

The objective is to compare different image classification approaches, from a custom CNN to Transfer Learning models, and identify the best-performing model for the classification task.

## Dataset

The project uses a subset of the Stanford Dogs dataset containing three dog breeds:

- Irish Terrier
- Tibetan Terrier
- Boxer

## Project Workflow

### 1. Data Analysis and Preprocessing
- Exploratory Data Analysis (EDA)
- Image inspection and class distribution
- Image preprocessing and augmentation

### 2. Custom CNN
- Design and training of a Convolutional Neural Network
- Model evaluation and performance analysis

### 3. Transfer Learning
Comparison of pre-trained architectures:
- VGG16
- ResNet50
- EfficientNetB0

Models are evaluated to compare their classification performance.

### 4. Streamlit Application

A Streamlit application demonstrates dog breed classification from uploaded images using the ResNet50 model.

Features:
- Upload an image (JPG, JPEG or PNG)
- Predict the dog breed
- Display prediction confidence
- Show class probabilities

## Repository Structure

- `1_analyse_pretraitements_092025.ipynb` – Data analysis and preprocessing
- `2_custom_CNN_092025.ipynb` – Custom CNN implementation
- `3_transfer_learning_092025.ipynb` – Transfer Learning experiments
- `4_streamlit_092025.py` – Streamlit application
- `5_presentation_25112025.pptx` – Project presentation

## Technologies

Python | TensorFlow | Keras | CNN | Transfer Learning | ResNet50 | VGG16 | EfficientNet | Streamlit | Pandas | NumPy | Matplotlib | Seaborn

## Author

Machine Learning Engineering – Deep Learning Project

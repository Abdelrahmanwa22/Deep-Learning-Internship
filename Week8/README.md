# Computer Vision & Natural Language Processing Final Project

A two-part deep learning project covering **image classification and
semantic segmentation** in Computer Vision, and **sentiment
classification** in Natural Language Processing (NLP).

The project compares traditional machine-learning baselines, models
trained from scratch, transfer learning, transformer-based models, and
parameter-efficient fine-tuning with LoRA.

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Part A --- Computer Vision](#part-a--computer-vision)
    -   [Datasets and Tasks](#datasets-and-tasks)
    -   [Image Classification](#image-classification)
    -   [Semantic Segmentation](#semantic-segmentation)
-   [Part B --- Natural Language
    Processing](#part-b--natural-language-processing)
    -   [Dataset and Preprocessing](#dataset-and-preprocessing)
    -   [Models](#models)
    -   [NLP Results](#nlp-results)
-   [Technologies](#technologies)
-   [Repository Structure](#repository-structure)
-   [Setup and Usage](#setup-and-usage)
-   [Notes](#notes)

------------------------------------------------------------------------

## Project Overview

This project investigates two practical AI problems:

  -----------------------------------------------------------------------
  Part                    Problem                 Objective
  ----------------------- ----------------------- -----------------------
  Computer Vision         Pet-breed image         Predict the breed of a
                          classification          pet from an image

  Computer Vision         Pet image segmentation  Separate the pet
                                                  foreground from the
                                                  background

  NLP                     Sentiment analysis      Classify a movie review
                                                  as positive or negative
  -----------------------------------------------------------------------

The main goals are to build complete training and evaluation pipelines,
compare different modelling approaches, and understand the trade-offs
between performance, model size, training time, and computational cost.

------------------------------------------------------------------------

# Part A --- Computer Vision

## Datasets and Tasks

The Computer Vision work uses the **Oxford-IIIT Pet Dataset**, which
contains images of cats and dogs with breed labels and segmentation
annotations.

### 1. Pet-breed classification

A 10-class subset was selected:

-   Abyssinian
-   American Bulldog
-   American Pit Bull Terrier
-   Basset Hound
-   Beagle
-   Bengal
-   Birman
-   Boxer
-   British Shorthair
-   Chihuahua

The classification subset contains approximately 100 training examples
per selected breed, with a held-out test set of 997 images. Images were
resized to **128 × 128** for the from-scratch CNN experiments. ResNet-18
used its ImageNet-compatible input preprocessing.

### 2. Pet segmentation

The segmentation task uses the dataset's trimap annotations to train a
U-Net model to distinguish pet pixels from background pixels. The masks
were converted into binary foreground/background targets.

The segmentation split used:

-   Training: 2,944 images
-   Validation: 736 images
-   Test: 3,669 images

## Image Classification

Three CNN approaches were evaluated.

  ------------------------------------------------------------------------
  Model                 Approach                             Test Accuracy
  --------------------- --------------------- ----------------------------
  CNN0                  CNN trained from                            24.57%
                        scratch               

  CNN1                  CNN trained from                            33.80%
                        scratch with          
                        augmentation and      
                        batch normalization   

  ResNet-18 (improved)  ImageNet-pretrained                     **89.87%**
                        transfer learning,    
                        fine-tuned with AdamW 
                        and a learning-rate   
                        scheduler             
  ------------------------------------------------------------------------

### Model details

**CNN0 --- Baseline CNN**

-   Three convolutional blocks with 32, 64, and 128 channels.
-   Fully connected classifier with 256 hidden units.
-   Trained from scratch using Adam and cross-entropy loss.
-   Total parameters: 8,484,682.

**CNN1 --- Improved CNN**

-   Uses data augmentation and batch normalization.
-   Trained with AdamW.
-   Early stopping was used to limit unnecessary training.
-   Total parameters: 8,485,130.

**ResNet-18 --- Transfer learning**

-   Starts from ImageNet-pretrained ResNet-18 weights.
-   Fine-tuned for the selected 10 pet breeds.
-   The improved experiment used AdamW, weight decay, and
    `ReduceLROnPlateau`.
-   Improved test accuracy: **89.87% (896 / 997)**.
-   Total parameters: 11,181,642.

The results show the benefit of transfer learning on a relatively small
image-classification dataset.

## Semantic Segmentation

A U-Net architecture was trained for binary pet segmentation.

  Metric               Test Result
  ------------------ -------------
  Pixel accuracy            0.9245
  Pet IoU                   0.8363
  Mean IoU                  0.8567
  Dice coefficient          0.9108

**Training configuration**

-   Architecture: U-Net
-   Loss: `BCEWithLogitsLoss`
-   Optimizer: Adam
-   Learning rate: 0.001
-   Total parameters: 1,928,417

The evaluation includes pixel accuracy, Intersection over Union (IoU),
and Dice score. IoU and Dice are especially useful for evaluating the
quality of the predicted pet regions rather than relying only on
pixel-level accuracy.

------------------------------------------------------------------------

# Part B --- Natural Language Processing

## Dataset and Preprocessing

The NLP task uses the **Rotten Tomatoes movie-review dataset** for
binary sentiment classification.

-   Positive reviews: positive sentiment label.
-   Negative reviews: negative sentiment label.
-   The data was split into training, validation, and test sets using
    stratification.
-   Final split sizes: 8,529 training, 1,066 validation, and 1,067 test
    examples.
-   The labels are balanced between the two sentiment classes.

Preprocessing and input preparation depended on the model:

-   TF-IDF vectorization for the Logistic Regression baseline.
-   Tokenization and padded sequences for the LSTM.
-   Tokenization for the custom Transformer.
-   DistilBERT tokenization for full fine-tuning, frozen-backbone
    training, and LoRA.

The LSTM experiments used a maximum sequence length of 48 tokens.

## Models

The project compares five main modelling approaches, including multiple
DistilBERT fine-tuning strategies.

1.  **TF-IDF + Logistic Regression** --- A classical machine-learning
    baseline using text vectorization and a linear classifier.
2.  **LSTM** --- A recurrent neural network for sequence-based sentiment
    classification.
3.  **Custom Transformer** --- A Transformer model trained for the
    sentiment task.
4.  **DistilBERT --- Full fine-tuning** --- Fine-tunes the pretrained
    language model and classification head.
5.  **DistilBERT --- Frozen backbone** --- Keeps the pretrained backbone
    frozen and trains the classification layers.
6.  **DistilBERT --- LoRA** --- Uses Low-Rank Adaptation to update a
    small set of trainable parameters while keeping the pretrained model
    largely frozen.

### LoRA

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning
technique. Instead of updating all pretrained model weights, it
introduces small trainable low-rank matrices into selected layers.

In this project, LoRA was applied to the DistilBERT query and value
projection layers (`q_lin` and `v_lin`), together with the
classification head.

-   LoRA rank: 8
-   LoRA alpha: 16
-   Trainable parameters: 739,586
-   Total parameters: 67,694,596
-   Trainable percentage: approximately 1.09%

This experiment demonstrates how a model can approach full fine-tuning
performance while training only a small fraction of its parameters.

## NLP Results

The following table reports the final comparison values from the
experiments.

  -------------------------------------------------------------------------
  Model          Test Accuracy  Test F1-score  Training Time     Parameters
                                                         (s) 
  ------------- -------------- -------------- -------------- --------------
  TF-IDF +              0.7807         0.7841           0.04         23,962
  Logistic                                                   
  Regression                                                 

  LSTM                  0.7123         0.7101          10.50      1,802,882

  Custom                0.7160            ---          15.37      1,408,130
  Transformer                                                

  DistilBERT        **0.8529**         0.8468         633.90     66,955,010
  --- Full                                                   
  fine-tuning                                                

  DistilBERT            0.7976         0.7915         123.20     66,955,010
  --- Frozen                                                 
  backbone                                                   

  DistilBERT            0.8510     **0.8470**       4,109.00     67,694,596
  --- LoRA                                                   
  -------------------------------------------------------------------------

**Note:** The LoRA run's reported training time is the measured
experiment time and is hardware- and configuration-dependent. The custom
Transformer F1-score is left blank rather than inferred.

### Key observations

-   TF-IDF + Logistic Regression provides a fast and useful baseline.
-   The LSTM and custom Transformer experiments provide neural
    sequence-model comparisons.
-   DistilBERT full fine-tuning achieves the highest reported accuracy.
-   LoRA achieves a very similar accuracy and the highest reported
    F1-score, while updating approximately 1.09% of its parameters.
-   Freezing the DistilBERT backbone reduces training time compared with
    full fine-tuning, but also reduces predictive performance in this
    experiment.

------------------------------------------------------------------------

## Technologies

### Programming and development

-   Python
-   Jupyter Notebook
-   Visual Studio Code

### Computer Vision and Deep Learning

-   PyTorch
-   Torchvision
-   CNN
-   ResNet-18
-   U-Net
-   Image augmentation
-   Transfer learning
-   Image classification
-   Semantic segmentation

### NLP and Transformers

-   Scikit-learn
-   Hugging Face Transformers
-   Hugging Face Datasets
-   Tokenizers
-   LSTM
-   Transformer
-   DistilBERT
-   PEFT
-   LoRA
-   TF-IDF

### Evaluation

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Intersection over Union (IoU)
-   Dice coefficient
-   Training time
-   Parameter count

------------------------------------------------------------------------

## Repository Structure

The following is a suggested structure. Adjust the names to match the
files in your repository.

``` text
final-project/
│
├── computer-vision/
│   ├── classification/
│   │   ├── cnn0.ipynb
│   │   ├── cnn1.ipynb
│   │   └── resnet18.ipynb
│   │
│   └── segmentation/
│       └── unet.ipynb
│
├── nlp/
│   ├── tfidf_logistic_regression.ipynb
│   ├── lstm.ipynb
│   ├── custom_transformer.ipynb
│   └── distilbert_finetuning.ipynb
│
├── figures/
│   ├── computer-vision/
│   └── nlp/
│
├── README.md
└── requirements.txt
```

------------------------------------------------------------------------

## Setup and Usage

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment

``` bash
python -m venv .venv
```

Windows:

``` bash
.venv\Scripts\activate
```

macOS / Linux:

``` bash
source .venv/bin/activate
```

### 3. Install dependencies

If a `requirements.txt` file is included:

``` bash
pip install -r requirements.txt
```

Otherwise, install the main packages used by the notebooks:

``` bash
pip install torch torchvision scikit-learn pandas numpy matplotlib seaborn
pip install transformers datasets tokenizers peft accelerate
jupyter
```

Install a PyTorch build appropriate for your hardware by following the
official PyTorch installation instructions.

### 4. Run the notebooks

Start Jupyter:

``` bash
jupyter notebook
```

Open the relevant notebook and run its cells in order. Dataset download,
preprocessing, training, and evaluation steps are documented in the
notebooks.

------------------------------------------------------------------------

## Notes

-   Dataset files and trained model checkpoints may not be included in
    the repository because of their size or dataset distribution terms.
-   Follow the dataset providers' terms when downloading and using the
    Oxford-IIIT Pet and Rotten Tomatoes datasets.
-   Reported results correspond to the experiments described in this
    README. Results may vary if random seeds, hardware, library
    versions, or training configurations change.
-   Replace the suggested repository structure with the actual folder
    and notebook names before publishing.
-   Add your repository URL, author details, and any required dataset
    references before making the project public.

------------------------------------------------------------------------

## Project Summary

This final project brings together practical Computer Vision and NLP
workflows, from data preparation and baseline modelling to deep
learning, transfer learning, transformer fine-tuning, and quantitative
evaluation.

It demonstrates the strengths and trade-offs of different AI approaches
across image classification, image segmentation, and sentiment analysis.

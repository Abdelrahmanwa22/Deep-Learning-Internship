# Deep Learning Internship — Computer Vision & Natural Language Processing

A collection of practical assignments, experiments, and projects completed throughout my **Deep Learning Internship in Computer Vision and Natural Language Processing**.

The internship focused on developing practical skills in Deep Learning, Computer Vision, and NLP, progressing from fundamental neural network concepts to advanced architectures, transfer learning, and parameter-efficient fine-tuning.

Throughout the internship, I gained hands-on experience with the complete machine learning workflow: data exploration, preprocessing, model development, training, evaluation, debugging, performance comparison, and technical presentation.

---

## Table of Contents

- [Internship Overview](#internship-overview)
- [Computer Vision](#1-computer-vision)
- [Natural Language Processing](#2-natural-language-processing)
- [Datasets](#3-datasets)
- [Technologies and Tools](#4-technologies-and-tools)
- [Skills Acquired](#5-skills-acquired-throughout-the-internship)
- [Final Project](#6-final-internship-project)
- [Key Learnings](#7-key-learnings)

---

## Internship Overview

The internship covered two major areas of Artificial Intelligence:

| Area | Main Topics |
|---|---|
| Computer Vision | CNNs, Image Classification, Object Detection, Transfer Learning, Semantic Segmentation |
| Natural Language Processing | Text Processing, TF-IDF, LSTM, Attention, Transformers, DistilBERT, LoRA |

The objective was to understand how deep learning models work, implement them using Python and PyTorch, and evaluate their performance through practical experiments.

---

# 1. Computer Vision

## 1.1 Convolutional Neural Networks (CNNs)

Learned the fundamentals of CNN architectures and their application to image classification.

**Skills acquired:**
- Understanding image tensors, channels, dimensions, and batches.
- Convolution operations, filters, kernels, strides, and padding.
- Activation functions and pooling layers.
- Building CNN architectures from scratch.
- Fully connected layers and classification heads.
- Forward propagation and backpropagation.
- Loss functions and optimization algorithms.
- Training and validation loops using PyTorch.
- Monitoring training and validation loss.
- Understanding overfitting and underfitting.

**Practical work:**
- Implemented CNN architectures from scratch.
- Trained image-classification models.
- Evaluated models using accuracy and classification metrics.

## 1.2 Data Augmentation

Learned how to improve model generalization through image transformations.

**Skills acquired:**
- Image resizing and normalization.
- Random transformations and augmentation.
- Understanding the impact of augmentation on model performance.
- Batch normalization.
- Comparing baseline models with improved architectures.

## 1.3 Transfer Learning — ResNet-18

Worked with pretrained convolutional neural networks and transfer learning.

**Skills acquired:**
- Loading pretrained ImageNet models.
- Understanding pretrained weights.
- Replacing classification layers.
- Fine-tuning pretrained architectures.
- Using AdamW optimization and weight decay.
- Learning-rate scheduling.
- Comparing transfer learning with training from scratch.

**Practical work:**
Implemented ResNet-18 for a 10-class pet-breed classification task using the Oxford-IIIT Pet dataset.

Improved experiment results:

| Metric | Result |
|---|---:|
| Test Accuracy | 89.87% |
| Correct Predictions | 896 / 997 |
| Total Parameters | 11,181,642 |

## 1.4 Object Detection — YOLOv8

Gained practical experience with object detection using YOLOv8n.

**Skills acquired:**
- Understanding object detection versus image classification.
- Working with object-detection datasets and annotations.
- Detecting objects and predicting bounding boxes.
- Understanding confidence scores.
- Evaluating object detection using Precision, Recall, and mAP.

Recorded experiment results:

| Metric | Result |
|---|---:|
| Precision | 0.8579 |
| Recall | 0.7918 |
| mAP@50 | 0.8470 |

## 1.5 Semantic Segmentation — U-Net

Implemented a U-Net architecture for pixel-level image segmentation.

**Skills acquired:**
- Understanding semantic segmentation.
- Working with segmentation masks and trimap annotations.
- Preparing image-mask datasets.
- Encoder-decoder architectures.
- Skip connections.
- Binary segmentation and prediction masks.
- BCEWithLogitsLoss.
- Pixel-level evaluation.
- Intersection over Union (IoU).
- Dice coefficient.
- Visualizing original images, ground-truth masks, and predicted masks.

**Practical work:**

Implemented U-Net using the Oxford-IIIT Pet dataset.

Final test results:

| Metric | Result |
|---|---:|
| Pixel Accuracy | 0.9245 |
| Pet IoU | 0.8363 |
| Mean IoU | 0.8567 |
| Dice Coefficient | 0.9108 |

---

# 2. Natural Language Processing

## 2.1 Text Preprocessing and TF-IDF

Started NLP with text preprocessing and traditional machine-learning techniques.

**Skills acquired:**
- Understanding text-classification problems.
- Exploring and analyzing text datasets.
- Text cleaning and preprocessing.
- Tokenization.
- Vocabulary representation.
- TF-IDF vectorization.
- Feature extraction.
- Logistic Regression.
- Scikit-learn classification pipelines.
- Evaluating classification performance.

**Practical work:**

Implemented a TF-IDF + Logistic Regression sentiment classifier using the Rotten Tomatoes movie-review dataset.

## 2.2 Recurrent Neural Networks — LSTM

Learned how neural networks process sequential text data.

**Skills acquired:**
- Understanding sequential data.
- Recurrent Neural Networks (RNNs).
- LSTM architecture and memory cells.
- LSTM gates.
- Vocabulary creation.
- Token-to-index conversion.
- Padding and truncation.
- Sequence embeddings.
- Training neural text classifiers.
- Comparing recurrent models with classical machine-learning approaches.

**Practical work:**

Built an LSTM sentiment-classification model for positive and negative movie reviews.

## 2.3 Attention Mechanisms and Transformers

Explored modern attention-based architectures.

**Skills acquired:**
- Understanding attention mechanisms.
- Query, Key, and Value representations.
- Scaled dot-product attention.
- Self-attention.
- Multi-head attention.
- Positional encoding.
- Transformer encoder architecture.
- Attention masks.
- Building custom Transformer models.
- Training and evaluating Transformer-based classifiers.

**Practical work:**

Implemented a custom Transformer architecture for sentiment classification.

## 2.4 Hugging Face and DistilBERT

Worked with pretrained language models using the Hugging Face ecosystem.

**Skills acquired:**
- Hugging Face Transformers.
- Hugging Face Datasets.
- Pretrained tokenizers.
- Subword tokenization.
- Input IDs and attention masks.
- Padding and truncation.
- Maximum sequence length.
- Loading pretrained DistilBERT.
- Sequence classification.
- Fine-tuning pretrained language models.

**Practical work:**

Applied DistilBERT to Rotten Tomatoes sentiment classification.

## 2.5 Fine-Tuning and Parameter-Efficient Fine-Tuning (PEFT)

Compared different approaches to adapting pretrained language models.

**Techniques explored:**

1. Full Fine-Tuning
2. Frozen Backbone
3. LoRA (Low-Rank Adaptation)

**Skills acquired:**
- Understanding pretrained model parameters.
- Freezing model layers.
- Training selected classification layers.
- Understanding trainable versus total parameters.
- Parameter-efficient fine-tuning.
- LoRA rank and alpha configuration.
- Applying adapters to transformer projection layers.
- Comparing training time and model performance.

**LoRA configuration:**
- Rank: 8
- Alpha: 16
- Target modules: `q_lin` and `v_lin`
- Trainable parameters: 739,586
- Trainable percentage: approximately 1.09%

This provided practical experience in adapting large pretrained models while updating only a small portion of their parameters.

---

# 3. Datasets

| Dataset | Field | Application |
|---|---|---|
| Oxford-IIIT Pet | Computer Vision | Image Classification and Segmentation |
| COCO | Computer Vision | Object Detection / Dataset Practice |
| Object Detection Dataset | Computer Vision | YOLOv8 Object Detection |
| Rotten Tomatoes | NLP | Sentiment Classification |

### Oxford-IIIT Pet Dataset

Worked with cat and dog images, breed labels, and segmentation annotations.

### Rotten Tomatoes Dataset

Worked with movie reviews and binary sentiment labels:

- Positive
- Negative

Used the dataset across traditional machine learning, LSTM, custom Transformer, and DistilBERT experiments.

---

# 4. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Development | Visual Studio Code, Jupyter Notebook |
| Deep Learning | PyTorch, Torchvision |
| Machine Learning | Scikit-learn |
| Computer Vision | CNN, ResNet-18, U-Net, YOLOv8 |
| NLP | TF-IDF, LSTM, Transformers |
| Pretrained Models | Hugging Face, DistilBERT |
| Fine-Tuning | PEFT, LoRA |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Accuracy, Precision, Recall, F1-score, mAP, IoU, Dice |
| Hardware Acceleration | CUDA, GPU Computing |

---

# 5. Skills Acquired Throughout the Internship

## Technical Skills

- Python Programming.
- Deep Learning Fundamentals.
- PyTorch Model Development.
- CNN Architecture Design.
- Image Preprocessing and Augmentation.
- Transfer Learning.
- Object Detection.
- Semantic Segmentation.
- Text Preprocessing.
- TF-IDF Feature Extraction.
- Recurrent Neural Networks.
- LSTM.
- Attention Mechanisms.
- Transformer Architecture.
- Pretrained Language Models.
- DistilBERT.
- Full Fine-Tuning.
- Parameter-Efficient Fine-Tuning.
- LoRA.

## Model Development and Experimentation

- Dataset exploration and analysis.
- Data preparation and splitting.
- Training and validation pipelines.
- Loss functions and optimization.
- Hyperparameter configuration.
- Learning-rate scheduling.
- Model evaluation.
- Performance comparison.
- Error analysis.
- Model visualization.
- Parameter counting.
- Training-time analysis.

## Engineering and Problem-Solving Skills

- Debugging Python and PyTorch code.
- Debugging tensor dimensions and shape mismatches.
- GPU and CUDA environment management.
- Working with computational constraints.
- Organizing Jupyter notebooks.
- Experiment documentation.
- Preparing technical presentations.
- Interpreting experimental results.

---

# 6. Final Internship Project

The final project combined the knowledge and practical skills developed throughout the internship.

### Computer Vision

- CNN image classification from scratch.
- Data augmentation and batch normalization.
- ResNet-18 transfer learning.
- U-Net semantic segmentation.
- Classification and segmentation evaluation.

### Natural Language Processing

- TF-IDF + Logistic Regression.
- LSTM sentiment classification.
- Custom Transformer.
- DistilBERT full fine-tuning.
- DistilBERT frozen-backbone training.
- DistilBERT LoRA fine-tuning.

### Project Deliverables

- Jupyter notebooks.
- Model implementations.
- Training and evaluation results.
- Performance comparison tables.
- Prediction visualizations.
- Segmentation visualizations.
- Misclassification analysis.
- Final technical presentation.

---

# 7. Key Learnings

Throughout the internship, I developed a better understanding of how to approach real-world AI problems.

Some of the most important lessons were:

- Data preparation and dataset quality have a major impact on model performance.
- Baseline models are essential for meaningful comparisons.
- Transfer learning can significantly improve results when training data is limited.
- Different tasks require different evaluation metrics.
- Model complexity, training time, and computational resources must be considered.
- Fine-tuning strategies provide different trade-offs between performance and efficiency.
- Error analysis is important for understanding model weaknesses.
- Visualizations and technical documentation are essential for communicating results.

---

## Conclusion

This internship strengthened my practical knowledge of **Deep Learning, Computer Vision, and Natural Language Processing**.

I progressed from fundamental CNNs and recurrent neural networks to modern architectures such as ResNet, U-Net, YOLO, Transformers, and DistilBERT.

Most importantly, I gained hands-on experience with the complete AI development workflow, including data preparation, model implementation, training, debugging, evaluation, optimization, experimentation, and technical communication.

**The internship provided a strong practical foundation for developing and researching AI, Machine Learning, Computer Vision, and NLP solutions.**

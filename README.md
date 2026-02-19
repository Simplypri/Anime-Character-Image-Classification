Anime Character Image Classification


This repository contains code and documentation for a series of anime character image classification tasks using PyTorch and ResNet-18 with transfer learning. The project demonstrates multi-class image classification, fine-grained character distinction, and unknown input detection.


This project implements an end-to-end image classification pipeline for anime character images. The pipeline includes data preprocessing, model training with transfer learning, and inference. Three subtasks were explored:

Subtask 1: Multi-class classification of 12 visually distinct anime characters.

Subtask 2: Classification of visually similar characters, handling subtle differences.

Subtask 3: Classification with unknown input detection, outputting -1 for unrecognized images.

The solution leverages ResNet-18 pretrained on ImageNet, PyTorch DataLoader for efficient batching, and data augmentation to improve generalization.

Dataset

Images of anime characters stored in a directory.

Corresponding CSV files containing ground truth labels:

ground_truth_subtask1_train_clean.csv (12 classes)

ground_truth_subtask2_train.csv (4 classes)

Subtask 3 dataset containing known and unknown character images.

Each CSV file contains the image filename and an integer class label.

Data Preprocessing

Resizing: All images resized to 224×224 pixels.

Normalization: Standard ImageNet mean and standard deviation:

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

Data Augmentation:

Random horizontal flips

Random rotations (±10 degrees for subtasks 2 and 3)

Color jitter adjustments (brightness, contrast, saturation for subtasks 2 and 3)

Model Architecture

Base Model: ResNet-18 pretrained on ImageNet.

Modification: Final fully connected layer replaced to match the number of classes:

model.fc = nn.Linear(model.fc.in_features, num_classes)

Optimizer: Adam with learning rate 1e-4.

Loss Function: CrossEntropyLoss for multi-class classification.

Training Procedures

Batch Size: 32

Epochs: 10

Device: GPU if available

Metrics: Training loss and accuracy monitored per epoch

For each subtask, the network performs forward propagation, computes loss, backpropagates gradients, and updates parameters iteratively.

Inference

Input images are preprocessed using the same transformations applied during training (excluding random augmentations).

Forward pass in evaluation mode provides predicted class labels.

Subtask 3: A confidence threshold of 0.6 is used to detect unknown inputs, outputting -1 if the highest predicted probability is below the threshold.

Subtasks
Subtask 1: Multi-class Classification

Objective: Classify 12 distinct anime characters.

Outcome: Effective classification using transfer learning with data augmentation.

Subtask 2: Visually Similar Characters

Objective: Classify 4 characters with subtle visual differences.

Outcome: Achieved 99.88% accuracy by 10th epoch using data augmentation and pretrained features.

Subtask 3: Known vs Unknown Character Detection

Objective: Classify known characters and reject unknown images.

Outcome: Achieved 100% training accuracy with reliable detection of unknown inputs using a confidence threshold.

Results

Subtask 1: High classification accuracy for 12 distinct characters.

Subtask 2: Rapid convergence and high accuracy (>99%) on visually similar characters.

Subtask 3: Strong performance with unknown input detection, ensuring robust predictions.
# ResNet18-Based Incremental Learning for Neurological Image Classification

## 1. Project Overview

This project implements a ResNet18-based incremental learning framework for classifying eight neurological and brain-related image categories.

The framework uses sequential task learning, experience replay, knowledge distillation, feature distillation, and prototype-based regularization to support learning across multiple classes while attempting to mitigate catastrophic forgetting.

The implementation is developed using PyTorch and Torchvision.

## 2. Classification Categories

The framework classifies medical images into eight categories:

| Class Index | Class Name |
|---|---|
| 0 | MS |
| 1 | Normal |
| 2 | AD_VeryMildDemented |
| 3 | AD_MildDemented |
| 4 | AD_ModerateDemented |
| 5 | BT_glioma |
| 6 | BT_meningioma |
| 7 | BT_pituitary |

## 3. Incremental Learning Configuration

The dataset is organized into three sequential learning tasks.

**Task 0: Initial learning**
- MS
- Normal

**Task 1: Incremental learning**
- AD_VeryMildDemented
- AD_MildDemented
- AD_ModerateDemented

**Task 2: Incremental learning**
- BT_glioma
- BT_meningioma
- BT_pituitary

The model learns these tasks sequentially, using previously stored samples and teacher-generated knowledge to support retention of previously learned classes.

## 4. Model Architecture

The framework employs an ImageNet-pretrained ResNet18 backbone for feature extraction.

The original ResNet18 fully connected layer is replaced with an identity layer, and a new fully connected classification head is introduced with eight output neurons.

The classifier has a fixed output dimension of eight throughout all incremental learning stages.

There is no dynamic classifier expansion in the current implementation.

## 5. Teacher–Student Framework

The teacher–student framework operates through sequential model copying.

- The student model is trained on the current incremental task.
- After task completion, a deep copy of the trained student model is created.
- This copied model serves as the teacher during the subsequent incremental task.
- The teacher model is maintained in evaluation mode.
- Teacher parameters are not updated during student training.

The teacher provides previous-class prediction distributions and feature representations to support knowledge preservation.

The teacher is therefore a task-specific snapshot of the previously trained student rather than a separately pretrained network.

## 6. Loss Functions

The framework combines four loss components.

### 6.1 Focal Loss

Focal Loss is used for the classification objective, with a focusing parameter of 2.0.

Batch-derived class weights are used to address class-frequency differences.

### 6.2 Knowledge Distillation Loss

Knowledge distillation uses temperature-scaled softmax distributions from the teacher and student models.

The temperature is set to 2.0.

The KL-divergence loss is calculated over previously learned classes for replay samples.

### 6.3 Feature Distillation Loss

Feature distillation uses cosine similarity between L2-normalized teacher and student feature representations.

### 6.4 Prototype-based Loss

Class prototypes are calculated using the mean of normalized feature vectors from stored replay samples.

The prototype loss encourages consistency between replay-sample features and their corresponding class prototypes.

### 6.5 Combined Objective

The implemented training objective is:

L_total = L_focal + 0.5 L_KD + 0.25 L_FD + 0.1 L_proto

## 7. Experience Replay

A replay buffer stores up to 20 training samples per class.

During incremental training, stored samples from previously learned classes are combined with current-task training samples.

The replay buffer is updated after completion of each task.

The current implementation retains the first 20 encountered samples for each class rather than using a random or optimization-based exemplar-selection strategy.

## 8. Data Preprocessing

All images are converted to RGB and resized to 224 × 224 pixels.

Training preprocessing:
- Resize to 224 × 224.
- Random horizontal flipping.
- Conversion to tensors.
- ImageNet normalization.

Testing preprocessing:
- Resize to 224 × 224.
- Conversion to tensors.
- ImageNet normalization.

## 9. Training Configuration

| Parameter | Value |
|---|---|
| Backbone | ResNet18 |
| Initial weights | ImageNet pretrained |
| Classification outputs | 8 |
| Incremental tasks | 3 |
| Epochs per task | 10 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Focal loss gamma | 2.0 |
| Distillation temperature | 2.0 |
| Replay capacity | 20 samples per class |
| KD coefficient | 0.5 |
| FD coefficient | 0.25 |
| Prototype coefficient | 0.1 |

The computation device is automatically selected based on CUDA availability.

## 10. Evaluation and Visualization

The implementation generates:

- Classification accuracy.
- Confusion matrices.
- Multiclass ROC curves.
- Area Under the Curve (AUC).
- Classification reports.
- t-SNE feature visualizations.
- Grad-CAM activation maps.
- Continual learning accuracy matrices.
- Backward Transfer (BWT).
- Forgetting rate.

Testing is performed after each incremental task using the designated test dataset.

## 11. Software Requirements

The implementation uses:

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Seaborn
- Pillow
- Scikit-learn

Exact package versions should be recorded from the original computational environment.

## 12. Dataset Structure

The expected directory structure is:

    Neurological Dataset/
        train/
            MS/
            Normal/
            AD_VeryMildDemented/
            AD_MildDemented/
            AD_ModerateDemented/
            BT_glioma/
            BT_meningioma/
            BT_pituitary/
        test/
            MS/
            Normal/
            AD_VeryMildDemented/
            AD_MildDemented/
            AD_ModerateDemented/
            BT_glioma/
            BT_meningioma/
            BT_pituitary/

Supported image formats: JPG, JPEG, and PNG.

Dataset provenance, sample counts, and access permissions should be documented separately.

## 13. Reproducibility

The implementation saves training and evaluation visualizations, including loss curves, confusion matrices, ROC curves, classification reports, t-SNE plots, Grad-CAM images, and forgetting curves.

The current implementation does not define a global random seed for all training operations.

For reproducibility, the computational environment, software versions, hardware specifications, random seeds, and dataset partition details should be documented.

## 14. Code and Data Availability

The source code and trained models are maintained privately by the research team and are not publicly available.

The implementation is not distributed through a public source-code repository. Methodological and technical details are provided in the manuscript and supplementary documentation to support transparency and independent assessment.

Dataset access is subject to the original data sources' terms and applicable institutional restrictions.

## 15. Intended Use and Limitations

This implementation is intended for research into incremental learning and neurological image classification. The framework has been evaluated using the designated internal test dataset. Its performance should not be interpreted as evidence of established clinical diagnostic utility or readiness for clinical deployment. Independent external testing and prospective clinical evaluation are necessary to assess generalizability and clinical applicability.

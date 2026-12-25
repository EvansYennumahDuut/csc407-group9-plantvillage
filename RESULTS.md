# Group 9: results

Run on Kaggle with an NVIDIA T4 GPU on 25 December 2026. Each model was trained once, with random seed 42.

**Data:** 54,305 PlantVillage images in 38 classes, showing 20,015 different leaves. All photos of a leaf are in the same part, so no model is tested on a leaf it was trained on.

| Part | Images |
|---|---|
| Training | 38,141 |
| Validation | 8,153 |
| Test | 8,011 |

## Test scores

| Model | Accuracy | Macro-F1 | Precision | Recall | Wrong of 8,011 | Size (MB) | Time per image (ms) |
|---|---|---|---|---|---|---|---|
| Custom CNN | 0.9503 | 0.9177 | 0.9499 | 0.9062 | 398 | 9.6 | 3.5 |
| MobileNetV3 | 0.9959 | 0.9948 | 0.9954 | 0.9943 | 33 | 17.2 | 6.5 |
| ResNet50 | 0.9938 | 0.9916 | 0.9933 | 0.9901 | 50 | 94.7 | 6.2 |

MobileNetV3 scored highest, but it is only 17 images ahead of ResNet50 in a single run. That gap is too small to call one more accurate. MobileNetV3 is about five times smaller.

## Epochs

| Model | Epochs run | Best epoch (kept) | Best validation macro-F1 | Training time (min) |
|---|---|---|---|---|
| Custom CNN | 10 | 9 | 0.9245 | 21.0 |
| MobileNetV3 | 10 | 9 | 0.9950 | 16.2 |
| ResNet50 | 10 | 8 | 0.9930 | 26.3 |

## ROC-AUC for each model and data set

| Model | Data set | Macro AUC | Lowest class AUC |
|---|---|---|---|
| Custom CNN | training | 0.9997 | 0.9981 |
| Custom CNN | validation | 0.9994 | 0.9959 |
| Custom CNN | test | 0.9995 | 0.9963 |
| MobileNetV3 | training | > 0.9999 | > 0.9999 |
| MobileNetV3 | validation | > 0.9999 | 0.9994 |
| MobileNetV3 | test | > 0.9999 | 0.9995 |
| ResNet50 | training | > 0.9999 | > 0.9999 |
| ResNet50 | validation | 0.9999 | 0.9972 |
| ResNet50 | test | 0.9998 | 0.9931 |

Each chart shows one model on one data set.

### Custom CNN

| Training | Validation | Test |
|---|---|---|
| ![Custom CNN ROC curve, training set](results/custom_cnn_roc_train.png) | ![Custom CNN ROC curve, validation set](results/custom_cnn_roc_val.png) | ![Custom CNN ROC curve, test set](results/custom_cnn_roc_test.png) |

### MobileNetV3

| Training | Validation | Test |
|---|---|---|
| ![MobileNetV3 ROC curve, training set](results/mobilenetv3_roc_train.png) | ![MobileNetV3 ROC curve, validation set](results/mobilenetv3_roc_val.png) | ![MobileNetV3 ROC curve, test set](results/mobilenetv3_roc_test.png) |

### ResNet50

| Training | Validation | Test |
|---|---|---|
| ![ResNet50 ROC curve, training set](results/resnet50_roc_train.png) | ![ResNet50 ROC curve, validation set](results/resnet50_roc_val.png) | ![ResNet50 ROC curve, test set](results/resnet50_roc_test.png) |

## Training curves and confusion matrices

![Custom CNN training curves](results/custom_cnn_training_curves.png)

![MobileNetV3 training curves](results/mobilenetv3_training_curves.png)

![ResNet50 training curves](results/resnet50_training_curves.png)

Confusion matrices: [Custom CNN](results/custom_cnn_confusion_matrix.png), [MobileNetV3](results/mobilenetv3_confusion_matrix.png), [ResNet50](results/resnet50_confusion_matrix.png).

## Crop health report (MobileNetV3 on the test images)

| Crop | Leaves | Diseased (%) | Most common disease |
|---|---|---|---|
| Orange | 780 | 100.0 | Haunglongbing (Citrus greening) |
| Squash | 276 | 100.0 | Powdery mildew |
| Potato | 327 | 92.0 | Early blight |
| Tomato | 2741 | 91.2 | Tomato Yellow Leaf Curl Virus |
| Grape | 601 | 88.5 | Esca (Black Measles) |
| Peach | 398 | 87.2 | Bacterial spot |
| Strawberry | 234 | 72.6 | Leaf scorch |
| Corn (maize) | 576 | 70.5 | Common rust |
| Cherry (including sour) | 254 | 62.6 | Powdery mildew |
| Apple | 473 | 52.6 | Black rot |
| Pepper bell | 356 | 43.5 | Bacterial spot |
| Blueberry | 213 | 0.0 | - |
| Raspberry | 40 | 0.0 | - |
| Soybean | 742 | 0.0 | - |

These percentages show which images PlantVillage contains, not disease on real farms.

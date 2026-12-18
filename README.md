# Histopathologic Analysis with ResNet Models

```bash
pip install -r requirements.txt
bash reproduce.sh
```
## Problem Statement
Artificial intelligence has been identified as a potential tool in analyzing medical imaging data in fields such as radiology and pathology specifically for diagnosis. Many studies such as Fell et al. have shown that AI models can be highly effective at identifying malignancies in histology slides. I would like to learn more about how AI can be used for this purpose and the ways that a pathologist may utilize AI including where it is most likely to make mistakes. In order to investigate this, I wanted to use AI to optimize a ResNet model, an established CNN, for the purpose of identifying metastatic tissue in histopathology slides and assess its effectives. 

## Dataset

## Algorithms

## Results and Visuals

![Accuracy, negative log likelihood, and area under the curve (AUC) during optimization of ResNet-18, ResNet-34, and ResNet-50 models with stochastic gradient descent (SGD).](results/sgd_validation_over_training.png)
![Confusion matrices for ResNet-18, ResNet-34, and ResNet-50 models optimized by SGD](results/confusion_test_sgd.png)
![Accuracy, negative log likelihood, and AUC during optimization of ResNet-34 with Adam compared to that with SGD.](results/resnet34_sgd_vs_adam_over_training.png)
![Confusion matrix for ResNet-34 optimize with Adam compared to when optimized with SGD.](results/confusion_val_resnet34_sgd_vs_adam.png)
![Class activation maps for eight example images from Adam optimized models. Similar looking images are grouped into sets of four with classifications of true positive, false positive, true negative, and false negative.](results/cam_grid_groups.png)
![Shapley maps of the eight images from the CAM images for comparison.](results/shapley_grid_groups.png)

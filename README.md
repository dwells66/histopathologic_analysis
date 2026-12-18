# Histopathologic Analysis with ResNet Models

```bash
pip install -r requirements.txt
bash reproduce.sh
```
## Problem Statement: Utilizing AI to Assess a Standard CNN Model in Identifying Metastatic Tissue
Artificial intelligence has been identified as a potential tool in analyzing medical imaging data in fields such as radiology and pathology specifically for diagnosis. Many studies such as Fell et al. have shown that AI models can be highly effective at identifying malignancies in histology slides. I would like to learn more about how AI can be used for this purpose and the ways that a pathologist may utilize AI including where it is most likely to make mistakes. In order to investigate this, I wanted to use AI to optimize a ResNet model, an established CNN, for the purpose of identifying metastatic tissue in histopathology slides and assess its effectives. 

## Dataset: PatchCamelyeon (PCam)
During this project I used the PatchCamelyeon dataset which consists of 327,690 images (96x96 px) of digitized histopathologic scans of stained sentinel lymph node tissue sections. Each image has a binary label which indicates the presence or absence of a least one pixel of metastatic tissue in the center region of the image (32x32 px). Each observation in this dataset represents one digitized view of a histopathology slide showing lymph node tissue. Training , validation, and testing sets all have 50% positive for metastatic tissue. [PCam Dataset](https://github.com/basveeling/pcam)

## Algorithms: Choosing a baseline, optimization with Adam
To choose a baseline I used pretrained models ResNet-18, ResNet-34, and ResNet-50 from torchvision (PyTorch). These models were chosen as they are established standard CNNs which avoid issues from vanishing or exploding gradients and are commonly used for image analysis. I optimized these using stochastic gradient descent (SGD) with the training and validation sets from PCam. The strongest baseline was chosen with the best combination of validation accuracy, negative log likelihood, and area under the curve (AUC). Different components of the model training were kept constant between each model in order to make sure the comparison was fair. This included the input, learning rate, starting weights, and more. This baseline was then optimized with Adam and compared to the optimization with SGD. Confusion matrices were used to assess all the models tested as a summary. Class activation mapping (CAM) and Shapley value analysis was used to assess the activity of the Adam optimized model as well as which regions of the image most heavily contributed towards its classification. 

## Results and Visuals

![Accuracy, negative log likelihood, and area under the curve (AUC) during optimization of ResNet-18, ResNet-34, and ResNet-50 models with stochastic gradient descent (SGD).](results/sgd_validation_over_training.png)
![Confusion matrices for ResNet-18, ResNet-34, and ResNet-50 models optimized by SGD](results/confusion_test_sgd.png)
![Accuracy, negative log likelihood, and AUC during optimization of ResNet-34 with Adam compared to that with SGD.](results/resnet34_sgd_vs_adam_over_training.png)
![Confusion matrix for ResNet-34 optimize with Adam compared to when optimized with SGD.](results/confusion_val_resnet34_sgd_vs_adam.png)
![Class activation maps for eight example images from Adam optimized models. Similar looking images are grouped into sets of four with classifications of true positive, false positive, true negative, and false negative.](results/cam_grid_groups.png)
![Shapley maps of the eight images from the CAM images for comparison.](results/shapley_grid_groups.png)

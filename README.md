# Histopathologic Analysis with ResNet Models

Command to reproduce analysis

[data/README.md](data/README.md) contains information about how to obtain the data

```bash
pip install -r requirements.txt
bash reproduce.sh
```
## Problem Statement: Utilizing AI to Assess a Standard CNN Model in Identifying Metastatic Tissue
Artificial intelligence has been identified as a potential tool in analyzing medical imaging data in fields such as radiology and pathology specifically for diagnosis. Many studies such as Fell et al. have shown that AI models can be highly effective at identifying malignancies in histology slides. I would like to learn more about how AI can be used for this purpose and the ways that a pathologist may utilize AI including where it is most likely to make mistakes. In order to investigate this, I wanted to use AI to optimize a ResNet model, an established CNN, for the purpose of identifying metastatic tissue in histopathology slides and assess its effectives. 

## Dataset: PatchCamelyeon (PCam)
During this project I used the PatchCamelyeon dataset which consists of 327,680 images (96x96 px) of digitized histopathologic scans of stained sentinel lymph node tissue sections. Each image has a binary label which indicates the presence or absence of a least one pixel of metastatic tissue in the center region of the image (32x32 px). Each observation in this dataset represents one digitized view of a histopathology slide showing lymph node tissue. Training , validation, and testing sets all have 50% positive for metastatic tissue. [PCam Dataset](https://github.com/basveeling/pcam)

## Algorithms: Choosing a baseline, optimization with Adam
To choose a baseline I used pretrained models ResNet-18, ResNet-34, and ResNet-50 from torchvision (PyTorch). These models were chosen as they are established standard CNNs which avoid issues from vanishing or exploding gradients and are commonly used for image analysis (Residual Networks, 2020). I optimized these using stochastic gradient descent (SGD) with the training and validation sets from PCam. The strongest baseline was chosen with the best combination of validation accuracy, negative log likelihood, and area under the curve (AUC). Different components of the model training were kept constant between each model in order to make sure the comparison was fair. This included the input, learning rate, starting weights, and more. This baseline was then optimized with Adam and compared to the optimization with SGD. Confusion matrices were used to assess all the models tested as a summary. Class activation mapping (CAM) and Shapley value analysis was used to assess the activity of the Adam optimized model as well as which regions of the image most heavily contributed towards its classification. Throughout this process there were various progress messages and checks to make sure everything was progressing correctly. 

## Results and Visuals
From the 3 models optimized with SGD, ResNet-34 was found to have the best combination of validation accuracy, negative log likelihood, and AUC. This was chosen for optimization with Adam. A comparison with the optimized ResNet-34 model with SGD showed that Adam optimization seemed to make more extreme changes but resulted in a better overall validation accuracy, NLL, and AUC. Confusion matrix values show that when a 95% sensitivity threshold was used for identifying metastatic tissue, the Adam optimized model had higher overall accuracy but also a higher false negative rate. These results indicate that further optimization with different learning rates and algorithms may be useful in order to lower the false negative rate, as this is a huge problem for diagnosis. In an optimal model the false negative rate would be very low, and the accuracy would be even higher. However, a 89.9% accuracy at threshold is fairly high, leading me to conclude the model was fairly effective. 

The Adam optimized ResNet-34 model was used to generate class activation maps and heatmaps from analysis with Shapley values. Together these maps showed how the model utilized the image as well as which patches (16x16 px) most heavily contributed towards the classification. These figures seem to indicate that potential issues with the model may be due to allowing metastatic tissue outside of the center region of the image contribute towards the classification, or a lack of training on abnormal cancer morphology which looks different from the examples the model was trained on. The high accuracy is reflected in the heatmaps for the examples of true positive and true negative images (labeled TP, TN) as abnormal looking tissue contributed towards a metastatic classification and tissue appearing healthy contributed towards a non-metastatic classification. The two examples of false positive classifications (FP) seem to indicate that abnormal tissue outside of the middle region may have contributed towards this classification. Finally both the false positive (FP) and false negative (FN) examples highlight the nuance needed for cancer diagnosis. Even though areas in the image may look abnormal or normal it may take a expert to fully confirm this. The FN examples look to be normal tissue, but a trained pathologist may spot something the model doesn't, which shows how the bridge between AI and doctors may be formed when analyzing medical imaging. 

![Accuracy, negative log likelihood, and area under the curve (AUC) during optimization of ResNet-18, ResNet-34, and ResNet-50 models with stochastic gradient descent (SGD).](results/sgd_validation_over_training.png)
![Accuracy, negative log likelihood, and AUC during optimization of ResNet-34 with Adam compared to that with SGD.](results/resnet34_sgd_vs_adam_over_training.png)
![Confusion matrix for ResNet-34 optimized with Adam compared to when optimized with SGD.](results/confusion_test_resnet34_sgd_vs_adam.png)
![Class activation maps for eight example images from Adam optimized models. Similar looking images are grouped into sets of four with classifications of true positive, false positive, true negative, and false negative.](results/cam_grid_groups.png)
![Shapley maps of the eight images from the CAM images for comparison.](results/shapley_grid_groups.png)

### References
Fell, C., Mohammadi, M., Morrison, D., Arandjelović, O., Syed, S., Konanahalli, P., Bell, S., Bryson, G., Harrison, D. J., & Harris-Birtill, D. (2023). Detection of malignancy in whole slide images of endometrial cancer biopsies using artificial intelligence. PloS one, 18(3), e0282577. https://doi.org/10.1371/journal.pone.0282577

Residual networks (Resnet)—Deep learning. (2020, June 3). GeeksforGeeks. https://www.geeksforgeeks.org/deep-learning/residual-networks-resnet-deep-learning/

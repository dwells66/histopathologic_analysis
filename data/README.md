# Data: PatchCamelyon
This dataset consists of 327,680 images (96 x 96 px) of histopathologic scans of stained sentinel lymph node tissue. Each image has a binary label indicating the presence or absence of metastatic tissue in at least one pixel in the center (32 x 32 px) region of the image. The data is split into a training set with 262,144 images and a testing set with 32,768 images. Both sets are split evenly with 50% of the images having a binary label indicating metastatic tissue and the other 50% indicating the absence of it. [PCam Dataset](https://github.com/basveeling/pcam)

## Obtaining the Data
The dataset files are listed in this [google drive link](https://drive.google.com/drive/folders/1gHou49cA1s5vua2V5L98Lt8TiWA3FrKB?usp=sharing) also available on PyTorch. These must be unzipped and saved into the data/pcam directory in order to be used in this repository. 

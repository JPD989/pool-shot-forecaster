Pool-ball CNN training and inference
====================================

To detect balls with the published model, start Jupyter in the repository root
or in training/, open 07_Detect_on_video.ipynb and set VIDEO to your input.
The default is data/raw/input.mp4. The notebook loads
data/models/cnn_finetuned_data5.pt and writes a new annotated MP4 beside the
input. This path needs no training datasets.

To train from scratch, extract the three COCO exports below, then run each
notebook from its first cell in a fresh kernel. Paths below are relative to the
repository root. Each trainable stage writes to outputs/checkpoints/. To try
your own final checkpoint in 07, set WEIGHTS to that file.

01_CNN_base.ipynb
    Combine the ball categories from data1, data2 and data3 into one class.
    Train Faster R-CNN at 480/800 and select the best combined validation F1.
02_Generate_Data4.ipynb
    Set RUN_GENERATION to True to render overlapping balls with pooltool.
    The export writes images and COCO boxes to data/raw/data4.
03_CNN_finetune_Data4.ipynb
    Start from 01. Mix one rendered image with three real images at 480/800.
    Select by real validation F1 and compare recovery of rendered ball pairs.
04_Label_video_Data5.ipynb
    Set VIDEO and SPLIT, enable RUN_REVIEW and review the proposals from 03
    in the desktop window. Save corrected boxes and frames to data/raw/data5.
05_CNN_finetune_Data5.ipynb
    Start from 03. Mix each reviewed frame with three real training images
    per epoch at 960/1600. Save the epoch with the highest validation F1.
07_Detect_on_video.ipynb
    Run the selected CNN on full video frames at 960/1600. The score threshold
    defaults to 0.50. Resize pairs give the short-side target and long-side cap.

Datasets and attribution
------------------------
Choose COCO JSON for each Roboflow download. Put train/, valid/ and test/
directly under the corresponding data/raw/data1, data2 or data3 directory.
Keep each _annotations.coco.json alongside the split's original image files.
Counts below are images in the exported COCO manifests, including augmentation.
The base notebook uses train for fitting, valid for selection and test for scoring.

Folder  Dataset and publisher                    Version   Train   Valid   Test
data1   Billiard Pool (ipool)                       6        523     149     74
        Export attribution: https://universe.roboflow.com/ipool/billiard-pool
        Public v6 listing with matching splits and preprocessing:
        https://universe.roboflow.com/billiard-ball-data-set/billiard-pool/dataset/6
data2   Pool Ball V4 (Leonardo Wijaya)              4       3741     415    414
        https://universe.roboflow.com/leonardo-wijaya-bdcih/pool-ball-v4/dataset/4
data3   billiard balls 2 (Ball Vision)              1      10474    1063    642
        https://universe.roboflow.com/ball-vision/billiard-balls-2/dataset/1

All three exports specify Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/). The notebooks map their ball
labels to a single foreground class for training.

Data 4 comprises 240 training, 40 validation and 40 test renders. Notebook 02
recreates the images and matching labels together using seed 4007.
Data 5 comprises 741 reviewed 1920 x 1080 frames of our table. All 741 belong
to the training split. Obtain the reviewed frames and COCO labels from the
team, or use 04 to annotate another recording. Images and videos are shared
separately. Reserve a different recording for an independent table test.

Environment and timing
----------------------
The local training workspace used Python 3.11.1, PyTorch 2.14.1+cu126 and
torchvision 0.29.1+cu126. Its recorded GPU is a GeForce RTX 3050 Ti Laptop
GPU (4 GB). Other versions found in the workspace are NumPy 2.3.5,
Pillow 13.0.0, Matplotlib 3.11.2, OpenCV 5.1.0, filelock 4.2.4,
pooltool-billiards 0.6.0 and Panda3D 1.11.0.dev3702. Use a Jupyter Python
kernel. Notebook 02 needs the pooltool renderer. Notebook 04 needs Tk and a
desktop display. The final five-epoch training run took about 16 minutes,
estimated from the run start and the last checkpoint timestamp. A total time
and a per-stage hardware log for the full training sequence were not recorded.

Recorded results
----------------
01, base checkpoint on the 1,130 Roboflow test images: precision 0.967,
recall 0.973 and F1 0.970 pooled across the three sources. Per-source F1
was 0.945 (Data 1), 0.993 (Data 2) and 0.948 (Data 3).

05, final checkpoint selection: there was no held-out Data 5 split. Each
epoch was scored on the same 120 Roboflow validation images (40 per source,
seed 42). F1 by epoch was 0.9086, 0.9382, 0.9480, 0.9582 and 0.9616.
Epoch 5 supplied the published weights. These are selection scores on the
Roboflow validation sample. Accuracy on independent footage of our table
requires a separate evaluation. Both notebooks use confidence >= 0.50 and
match predictions to ground-truth boxes one-to-one at IoU >= 0.50.

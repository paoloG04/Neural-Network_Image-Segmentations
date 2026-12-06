# Lung Segmentation in CT Scans: U-Net vs SegNet

Group project for **IS507E – Programming for Data Analytics** (Rennes School of Business, MSc International Management, Prof. Ahmed Atil).

We train two convolutional neural networks, **U-Net** and **SegNet**, to segment the lungs in chest CT slices, and compare how well each one does it on the same data and with the same training setup.

## Background

This project builds on an earlier exercise by Santiago Ramírez Delfín: gallbladder segmentation with U-Net and SegNet (`UNET.ipynb`, `SEGNET.ipynb`). As a team, we adapted the same pipeline to a new problem and a new dataset: lung segmentation in chest CT scans. This required reading 16-bit Hounsfield-unit images, applying a lung window, cleaning the data (3 mislabeled masks), retraining both models and evaluating them in full.

## Why this problem matters

Segmentation is the first step of almost every automatic analysis of chest CT scans. Once the lungs are isolated, they can be **measured** (area, volume) or passed to a **classifier** (for example COVID-19, pneumonia or healthy lungs), which then looks only at the lung tissue and not at the rest of the body. Drawing the lungs by hand takes a radiologist several minutes per slice; a network does it in milliseconds and always in the same way.

This project covers that first step: choosing a good segmentation network. The classification step is left as future work. Our dataset has no COVID-19 or pneumonia labels.

## Data

- **Images and masks:** axial chest CT slices (512x512 `.tif`, values in Hounsfield units, HU) in `2d_images/`, each with a binary lung mask with the same file name in `2d_masks/`.
- **Source:** Kaggle dataset *"Finding and Measuring Lungs in CT Data"*, built from the **LIDC-IDRI** collection of The Cancer Imaging Archive (TCIA).

> Armato III, S. G., et al. (2015). *Data from LIDC-IDRI*. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

### Data cleaning: 3 mislabeled masks removed

The original dataset has 267 slices. In our first training run, the worst test cases had a very low Dice (0.48–0.69), but the predictions looked correct. When we opened the masks, we found that **three of them were wrong**. Besides the lungs, they also mark all the air outside the body, inside the circular field of the scanner, as "lung".

![Mislabeled masks](figures/mislabeled_masks.png)

To find every case, we counted for each mask how many "lung" pixels fall outside the body. Only these three have any:

| Slice | % of the mask outside the body |
|---|---|
| `ID_0254_Z_0075` | 65 % |
| `ID_0052_Z_0108` | 44 % |
| `ID_0134_Z_0137` | 42 % |

We removed the three slices (image + mask) and retrained both models with the remaining **264 slices**. Wrong labels hurt twice: in the test set they give a false low score, and in the training set they teach the model to mark air outside the body as lung.

## Repository content

| File / folder | Content |
|---|---|
| `UNET_Lungs.ipynb` | Lung segmentation with U-Net |
| `SEGNET_Lungs.ipynb` | Lung segmentation with SegNet (same pipeline, only the model changes) |
| `2d_images/`, `2d_masks/` | Dataset (264 slices after cleaning) |
| `lung_stats.csv` | Per-slice statistics included with the Kaggle dataset (not used in the notebooks) |
| `figures/` | Figures used in this README |
| `UNET.ipynb`, `SEGNET.ipynb` | Earlier exercise: gallbladder segmentation with the same two models |

The trained weights (`.pth`) are not in the repository because of their size. Running a notebook from top to bottom trains the model again.

## Pipeline

The two notebooks follow exactly the same steps, so the comparison is fair:

1. **Load the data.**
   - Each CT slice is read in HU (`cv2.IMREAD_UNCHANGED`).
   - It is clipped to a lung window from -1000 HU (air) to 400 HU (soft tissue) and scaled to 0–1.
   - Image and mask are resized to 256x256; the mask uses `INTER_NEAREST` so it stays binary.
   - The data is split 70 / 15 / 15 with `random_split` (seed 42): **184 train, 39 validation, 41 test**.
2. **Define the model.**
   - **U-Net:**
     - 4 encoder levels (64 → 512 channels), a 1024-channel bottleneck and a symmetric decoder;
     - **skip connections** copy each encoder output to the decoder (`torch.cat`).
   - **SegNet (simplified):**
     - 4 encoder levels with 2 convolutions each;
     - the decoder upsamples with the **max-pooling indices** saved by the encoder (`MaxUnpool2d`), and there are no skip connections.

     The original SegNet has 5 levels, 13 convolutions and Batch Normalization. We kept it at the same depth as our U-Net and within the concepts allowed for the project.
3. **Metrics and loss.**
   - Dice and IoU measure the overlap with the real mask.
   - The training loss is BCE + Dice.
4. **Train.** Adam (lr = 1e-4), batch size 8, 20 epochs. The weights with the best validation Dice are saved.
5. **Load the best model.**
6. **Evaluate on the test set.**
   - Dice and IoU;
   - pixel-level confusion matrix with precision, recall, F1 and specificity;
   - Dice per image (mean ± std);
   - the best and worst cases.

## Results (test set, 41 slices)

| Metric | U-Net | SegNet |
|---|---|---|
| Dice | **0.979** | 0.973 |
| IoU | **0.967** | 0.959 |
| Precision | **0.980** | 0.975 |
| Recall | **0.986** | 0.980 |
| Dice per image (mean ± std) | **0.982 ± 0.007** | 0.977 ± 0.016 |
| Worst image (Dice) | **0.952** | 0.909 |
| Best validation Dice (epoch) | 0.979 (17) | 0.972 (20) |

*Accuracy (0.992 / 0.989) and specificity (0.994 / 0.992) are also computed in the notebooks, but we do not use them to compare the models. About 75 % of the pixels are background and easy to classify, so both metrics are always high. Pixel-level F1 is the same formula as Dice.*

### Best and worst segmentations

Green = real mask, red = prediction.

![U-Net best and worst](figures/best_worst_unet.png)
![SegNet best and worst](figures/best_worst_segnet.png)

## Insights

1. **Both networks segment the lungs very well** (Dice above 0.97). **U-Net is better in every metric**, and it is also more consistent: its per-image standard deviation is half of SegNet's (0.007 vs 0.016).
2. **Skip connections make the difference at the borders.**
   - U-Net copies the high-resolution features of the encoder into the decoder, so its contours follow the real borders closely.
   - SegNet only keeps the pooling indices, so it loses fine detail. Its contours are noisier, and its worst errors are at the inner borders next to the heart and the mediastinum.
3. **U-Net learns faster.**
   - U-Net passed a validation Dice of 0.95 at epoch 7.
   - SegNet stayed below 0.60 until epoch 7 and only passed 0.95 at epoch 10.
   - Both loss curves go down together for training and validation, so neither model overfits.
4. **Data quality matters as much as the model.**
   - The three mislabeled masks lowered the scores more than any difference between the two architectures did.
   - Looking at the worst cases, and not only at the averages, is what revealed the problem.
   - After cleaning, the worst U-Net case is 0.95, and the remaining errors are in difficult regions: dense tissue next to the lung, and small lungs in the top slices.
5. **Recommendation:** for this task, **U-Net** is the better choice: more accurate, more consistent and faster to train.

**Limitations and future work:**
- The test set is small (41 slices) and the results come from a single split.
- The next step would be to use the segmented lungs for measurement or classification, with a dataset that has diagnosis labels.

## How to run

1. Download the repository (Code → Download ZIP) or clone it.
2. Open `UNET_Lungs.ipynb` or `SEGNET_Lungs.ipynb` in VS Code / Jupyter. In Google Colab, upload the folder to Drive and uncomment the Drive cell at the top.
3. Install the libraries:
   - `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `opencv-python`;
   - `torch`, with CUDA if you have an NVIDIA GPU.
4. Run all cells from top to bottom. A GPU is recommended for training.

## Use of AI tools

The authors declare the use of Claude (Anthropic) as a support tool for programming assistance (debugging and code clean-up), information search, and the improvement of grammar and writing. These tools were used only as assistance. The project idea, the pipeline (adapted from our previous gallbladder segmentation work), the methodology, the decisions about the data, the experiments, and the analysis and conclusions presented in this document were defined, reviewed and validated by the authors.

## Team

- Gustavo Paolo Gaya Guajardo
- Alejandro Longoria Lozano
- Alejandro Madrazo García
- Santiago Ramírez Delfín
- Diego Rodríguez Mendoza

We worked on the project collaboratively rather than splitting it into separate parts: all members took part in adapting the pipeline to the lung dataset, training and evaluating the models, reviewing the results and writing this report.

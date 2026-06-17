# Wetland Project

This repository contains the code, datasets, and related resources for the project **"Deep Learning-Based Segmentation of Visible Wetland Water Bodies from Optical Satellite Imagery"**.
Large image and mask files are not included in this repository. Users should download the dataset manually from Kaggle and place the required files in the correct local folders before running the preprocessing script.
## Folder Structure

```plaintext
wetland_project/
├── data/
│   ├── train/
│   │   ├── images/   # Training images (TIFF format)
│   │   └── masks/    # Corresponding training masks (TIFF format)
│   ├── val/
│   │   ├── images/   # Validation images (TIFF format)
│   │   └── masks/    # Corresponding validation masks (TIFF format)
│   └── test/
│       ├── images/   # Test images (TIFF format)
│       └── masks/    # Corresponding test masks (TIFF format)
│
└── notebooks/
    ├── dataset.py          # PyTorch custom Dataset class for loading RGB TIFF images and binary masks
	│ 
    ├── preparation.ipynb   # Preprocessing notebook:
    │                       # - Converts JPG image-mask pairs to TIFF format
    │                       # - Resizes paired TIFF images and masks to 256 × 256 pixels
    │                       # - Skips conversion/resizing if output TIFF folders already contain files
    │                       
    ├── main_code.ipynb     # Main notebook containing the complete workflow:
    │                       # - Dataset splitting into train/validation/test sets, Data loading
    │                       # - U-Net model setup and testing
    │                       # - Model training, Prediction generation, Evaluation metrics
	│ 						# - Confusion matrix, ROC/AUC, overlays, and visual outputs
	│ 
    └── unet_blocks.py      # Full U-Net architecture implementation:
                            # DoubleConv block, Downclock, UpBlock, OutConv, and Complete UNet model

```

## Usage

- Download the Dataset: Download the public Kaggle dataset:

Satellite Images of Water Bodies

https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies

The large image and mask files are not stored in this repository.
- Place the Original Files: Place the original downloaded image files in: data/images/
- Place the corresponding original mask files in: data/masks/
- For this project, the preprocessing workflow was applied to the sequential filename range water_body_1 to water_body_1000. The files should keep their original matching names so that each image has a corresponding mask.
- Run Data Preparation: Use: notebooks/preparation.ipynb

This notebook converts the original image-mask pairs to TIFF format and resizes them to 256 × 256 pixels. It also checks whether converted or resized TIFF files already exist before rerunning preprocessing steps.
- Run Training and Evaluation: Use: notebooks/main_code.ipynb

This notebook splits the prepared dataset, trains the U-Net model, evaluates it on the test set, and generates output figures and CSV result files.
- dataset Loading: dataset.py defines the custom PyTorch dataset loader for paired RGB TIFF images and binary reference masks.

## Dependencies

- Python
- PyTorch
- Torchvision
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- PIL / Pillow
- JupyterLab / Jupyter Notebook

## Notes

The repository does not include large dataset files or generated output files. These can be recreated locally by downloading the dataset, running preparation.ipynb, and then running main_code.ipynb.

```

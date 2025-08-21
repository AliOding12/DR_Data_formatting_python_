# DR Data Formatting Project

## Overview
This project streamlines the preprocessing and formatting of datasets for deep learning tasks, including classification and segmentation. It provides modular scripts, configuration files, and Jupyter notebooks to automate data cleaning, splitting, normalization, mask alignment, format conversion, and class balancing.

## Project Structure
```
DR_DataFormatting_project/
├── configs/                # YAML configuration files for paths, preprocessing, and splitting
│   ├── paths.yaml
│   ├── preprocessing.yaml
│   └── splitting.yaml
├── datasets/               # Raw datasets
├── formatted_datasets/     # Output: processed and formatted datasets
├── notebooks/              # Jupyter notebooks for demo and experimentation
│   ├── demo_classification.ipynb
│   └── demo_segmentation.ipynb
├── scripts/                # Modular Python scripts for each preprocessing step
│   ├── 01_split_data.py
│   ├── 02_resize_normalize.py
│   ├── 03_clean_data.py
│   ├── 04_align_masks.py
│   ├── 05_convert_format.py
│   ├── 06_balance_classes.py
│   └── utils.py
```

## What It Does
- Automates data preparation for machine learning workflows.
- Cleans, splits, resizes, normalizes, and balances datasets.
- Aligns segmentation masks and converts data formats as needed.
- Provides demo notebooks for classification and segmentation pipelines.

## Why It Does This
- To ensure high-quality, consistent, and reproducible data for deep learning experiments.
- To save time and reduce errors in manual data preprocessing.
- To enable rapid prototyping and experimentation with different data formats and preprocessing strategies.

## How It Works
1. **Configure:** Edit YAML files in `configs/` to set paths and preprocessing options.
2. **Prepare Data:** Place raw datasets in `datasets/`.
3. **Run Scripts:** Execute the Python scripts in `scripts/` sequentially or as needed:
   - `01_split_data.py`: Split data into train/val/test sets.
   - `02_resize_normalize.py`: Resize images and normalize pixel values.
   - `03_clean_data.py`: Remove corrupted or irrelevant samples.
   - `04_align_masks.py`: Align segmentation masks with images.
   - `05_convert_format.py`: Convert data to required formats.
   - `06_balance_classes.py`: Balance class distribution.
4. **Explore:** Use the Jupyter notebooks in `notebooks/` to run demo pipelines and visualize results.
5. **Output:** Processed datasets are saved in `formatted_datasets/`.

### Example Usage
```powershell
# Run data splitting
python scripts/01_split_data.py

# Resize and normalize images
python scripts/02_resize_normalize.py

# Clean data
python scripts/03_clean_data.py

# Align segmentation masks
python scripts/04_align_masks.py

# Convert data format
python scripts/05_convert_format.py

# Balance classes
python scripts/06_balance_classes.py
```

## Requirements
- Python 3.x
- Data science libraries (e.g., numpy, pandas, opencv, scikit-learn, PyYAML)

## Contact
For questions, feedback, or collaboration, contact the project owner:
- **Name:** AliOding12
- **GitHub:** [AliOding12](https://github.com/AliOding12)

---
Contributions and suggestions are welcome! Feel free to fork, open issues, or reach out for more information.

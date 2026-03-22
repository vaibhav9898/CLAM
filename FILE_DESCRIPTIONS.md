# CLAM Repository — File & Directory Descriptions

This document provides a detailed explanation of every file and directory in the repository.

---

## Project Overview

**CLAM (Clustering-constrained Attention Multiple Instance Learning)** is a deep-learning-based, weakly-supervised method for classifying Whole Slide Images (WSIs) in computational pathology. It uses attention-based Multiple Instance Learning (MIL) to automatically identify diagnostically relevant tissue regions while requiring only slide-level labels (i.e., no patch-level annotations). The key innovation is an instance-level clustering step that constrains and refines the feature space, enabling data-efficient learning on large-scale medical image datasets.

**High-level pipeline:**
```
WSI files
    ↓
Tissue Segmentation & Patch Coordinate Extraction  (create_patches_fp.py)
    ↓
Deep Feature Extraction  (extract_features_fp.py)
    ↓
Cross-Validation Split Generation  (create_splits_seq.py)
    ↓
Model Training  (main.py)
    ↓
Evaluation  (eval.py)
    ↓
Attention Heatmap Visualisation  (create_heatmaps.py)
```

---

## Root-Level Python Scripts

### `main.py` — Training Entry Point

The primary training script. It orchestrates k-fold cross-validation for WSI classification using any of the CLAM or baseline MIL models.

**What it does:**
1. Parses command-line arguments (task, model type, hyperparameters, data paths, etc.).
2. Creates a results directory and logs the experiment configuration.
3. Loads the `Generic_MIL_Dataset` with the selected task CSV and feature directory.
4. Iterates over each fold, calling `train()` from `utils/core_utils.py`.
5. Aggregates per-fold metrics and writes `summary.csv`.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--data_root_dir` | Root directory containing pre-extracted feature files |
| `--task` | Classification task (`task_1_tumor_vs_normal` or `task_2_tumor_subtyping`) |
| `--model_type` | Architecture (`clam_sb`, `clam_mb`, or `mil`) |
| `--k` | Number of cross-validation folds (default: 10) |
| `--max_epochs` | Maximum training epochs (default: 200) |
| `--lr` | Learning rate (default: 1e-4) |
| `--bag_loss` | Slide-level loss (`ce` or `svm`) |
| `--inst_loss` | Instance-level clustering loss (CLAM models only) |
| `--model_size` | Network size (`small` or `big`) |
| `--drop_out` | Dropout probability (default: 0.25) |
| `--B` | Number of patches to sample for instance loss (default: 8) |
| `--label_frac` | Fraction of training labels to use |
| `--subtyping` | Enable multi-class subtyping mode |

**Outputs:**
- `results/{exp_code}/experiment_{exp_code}.txt` — experiment configuration
- `results/{exp_code}/split_{i}_results.pkl` — per-fold results
- `results/{exp_code}/summary.csv` — aggregated metrics

---

### `eval.py` — Model Evaluation

Evaluates a trained model checkpoint on a specified dataset split and computes performance metrics.

**What it does:**
1. Loads a trained model checkpoint via `initiate_model()`.
2. Creates the evaluation dataset for the requested split (`train`, `val`, `test`, or `all`).
3. Runs inference and computes AUC, accuracy, and per-class metrics.
4. Saves predictions and metrics per fold.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--data_root_dir` | Feature file directory |
| `--models_exp_code` | Experiment code (directory) of the trained model |
| `--save_exp_code` | Output directory name for evaluation results |
| `--task` | Classification task |
| `--split` | Split to evaluate (`train`, `val`, `test`, or `all`) |
| `--model_type` | Model architecture |
| `--k` | Number of folds |

**Outputs:**
- `eval_results/EVAL_{save_exp_code}/fold_{i}.csv` — per-slide predictions
- `eval_results/EVAL_{save_exp_code}/summary.csv` — aggregated metrics

---

### `build_preset.py` — Segmentation Parameter Preset Builder

Creates a CSV template with custom segmentation and patching parameters that can be reused across different WSI datasets or scanning protocols.

**What it does:**
Parses command-line arguments for every segmentation/patching parameter and writes them to a CSV file inside the `presets/` directory.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--preset_name` | Output filename |
| `--seg_level` | Pyramid level used for segmentation (default: -1, auto-select) |
| `--sthresh` | Threshold value for binary segmentation (default: 8) |
| `--mthresh` | Median filter kernel size (default: 7) |
| `--use_otsu` | Use Otsu's method instead of manual threshold |
| `--close` | Morphological closing iterations (default: 4) |
| `--a_t` | Minimum tissue contour area (default: 100) |
| `--a_h` | Maximum hole area to keep (default: 16) |
| `--max_n_holes` | Maximum number of holes per contour (default: 8) |
| `--white_thresh` | Saturation cutoff for white-patch filtering (default: 5) |
| `--black_thresh` | RGB cutoff for black-patch filtering (default: 50) |

**Output:** `presets/{preset_name}.csv`

---

### `create_patches.py` — Patch Extraction (Legacy Pipeline)

Segments tissue in WSIs and extracts actual patch *images*, saving them in HDF5 files. This is the older, storage-intensive pipeline.

**What it does:**
1. Loads a list of WSI files from a source directory.
2. For each slide, calls `WholeSlideImage.segmentTissue()` to isolate tissue regions.
3. Extracts patch images (default 256×256 pixels) from tissue regions.
4. Filters blank/artefact patches (white/black thresholds).
5. Saves patch images and their coordinates to an HDF5 file.
6. Optionally produces segmentation mask images and stitched reconstructions.

**Limitations vs fast pipeline:** Stores full patch images → high storage and time cost. For new projects, `create_patches_fp.py` is preferred.

**Outputs:**
- `{save_dir}/masks/` — segmentation visualisation images
- `{save_dir}/patches/` — HDF5 files containing patch images + coordinates
- `{save_dir}/stitches/` — downsampled stitched WSI reconstructions
- `{save_dir}/process_list_autogen.csv` — per-slide processing metadata

---

### `create_patches_fp.py` — Patch Coordinate Extraction (Fast Pipeline)

Modern, efficient pipeline that stores only patch *coordinates* (not images), enabling on-the-fly image loading during feature extraction.

**What it does:**
Same workflow as `create_patches.py`, but calls `WholeSlideImage.process_contours()` which writes only `(x, y)` coordinate arrays to HDF5 instead of pixel data.

**Advantages over `create_patches.py`:**
- ~100× faster per slide
- Orders of magnitude less disk space
- Requires `extract_features_fp.py` for downstream feature extraction

**Outputs:** Same directory structure as `create_patches.py`, but HDF5 files contain coordinates only.

---

### `extract_features.py` — Feature Extraction (Legacy Pipeline)

Loads patch images from HDF5 files produced by `create_patches.py` and extracts deep features using a pretrained encoder.

**What it does:**
1. Opens each patch HDF5 file.
2. Batches patches through a pretrained encoder (ResNet-50, UNI, CONCH).
3. Saves feature vectors and corresponding coordinates.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--data_dir` | Directory containing `patches/` HDF5 files |
| `--csv_path` | CSV listing slide IDs to process |
| `--feat_dir` | Output directory |
| `--model_name` | Encoder (`resnet50_trunc`, `uni_v1`, `conch_v1`) |
| `--batch_size` | Batch size (default: 256) |
| `--target_patch_size` | Resize patches before encoding (default: 224) |

**Outputs:**
- `{feat_dir}/h5_files/` — HDF5 files with feature vectors and coordinates
- `{feat_dir}/pt_files/` — PyTorch `.pt` tensors (features only, for fast loading)

---

### `extract_features_fp.py` — Feature Extraction (Fast Pipeline)

Modern feature extractor that loads patch regions on-the-fly from original WSI files using the coordinates produced by `create_patches_fp.py`.

**What it does:**
Same as `extract_features.py`, but uses `Whole_Slide_Bag_FP` to read image tiles directly from the original WSI at runtime rather than from pre-saved patches.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--data_h5_dir` | Directory containing coordinate HDF5 files |
| `--data_slide_dir` | Directory containing original WSI files |
| `--csv_path` | CSV listing slide IDs |
| `--feat_dir` | Output directory |
| `--model_name` | Encoder model |
| `--batch_size` | Batch size |
| `--target_patch_size` | Resize patches before encoding |

**Outputs:** Same structure as `extract_features.py`.

---

### `create_heatmaps.py` — Attention Heatmap Generation

Generates interpretable attention heatmap visualisations that show which regions of each WSI the trained model focuses on.

**What it does:**
1. Reads a YAML configuration file specifying model checkpoint, encoder, and visualisation settings.
2. Loads the trained model.
3. For each slide in a process list CSV:
   - Extracts features from patches (on-the-fly).
   - Runs model inference to obtain attention weights.
   - Maps attention scores back to spatial coordinates.
   - Renders a colour-coded heatmap overlaid on the original tissue image.
   - Optionally saves the highest-attention patches.

**Configuration keys (YAML):**
| Key | Description |
|-----|-------------|
| `vis_level` | Pyramid level for rendering |
| `alpha` | Overlay transparency |
| `cmap` | Colour-map / colormap name (e.g., `jet`) |
| `blank_canvas` | Use plain background instead of H&E image |
| `use_ref_scores` | Normalise scores by percentile |
| `blur` | Apply Gaussian blur to heatmap |
| `binarize` | Binary threshold mode |

**Outputs:** Heatmap images overlaid on WSIs, saved per slide.

---

### `create_splits_seq.py` — Cross-Validation Split Generation

Creates stratified k-fold cross-validation splits for model training, respecting patient-level grouping.

**What it does:**
1. Loads a dataset CSV and instantiates `Generic_WSI_Classification_Dataset`.
2. Computes per-class sizes for validation and test sets.
3. Generates k folds with patient-level stratification (all slides from the same patient end up in the same fold).
4. Saves split files to disk.

**Key parameters:**
| Parameter | Description |
|-----------|-------------|
| `--task` | Classification task |
| `--k` | Number of folds (default: 10) |
| `--label_frac` | Fraction of labels to use (default: 1.0) |
| `--val_frac` | Validation fraction (default: 0.1) |
| `--test_frac` | Test fraction (default: 0.1) |
| `--seed` | Random seed |

**Outputs (per fold `i`):**
- `splits/{task}_{label_frac*100}/splits_{i}.csv` — slide-level train/val/test assignments
- `splits/{task}_{label_frac*100}/splits_{i}_bool.csv` — boolean split matrix
- `splits/{task}_{label_frac*100}/splits_{i}_descriptor.csv` — split metadata

---

## `dataset_modules/` — Dataset Classes

### `dataset_modules/dataset_generic.py` — Generic Dataset Handling

Core dataset management for WSI classification using CSV-based metadata.

**Classes:**

#### `Generic_WSI_Classification_Dataset`
Base dataset class. Loads slide metadata from a CSV and handles stratification.

| Method | Description |
|--------|-------------|
| `__init__()` | Loads CSV, filters rows, prepares patient/slide stratification |
| `filter_df()` | Filter rows by label or custom criteria |
| `df_prep()` | Converts string labels to integers; removes ignored classes |
| `patient_data_prep()` | Aggregates slide labels to patient level |
| `cls_ids_prep()` | Builds per-class index lists |
| `summarize()` | Prints dataset statistics |
| `create_splits()` | Generates k-fold splits with class-balanced, patient-level stratification |
| `set_splits()` | Activates a specific fold |
| `return_splits()` | Returns `(train, val, test)` dataset objects |
| `__getitem__()` | Returns `(features, label)` for one WSI |

**Expected CSV columns:** `case_id`, `slide_id`, `label`

#### `Generic_MIL_Dataset`
Extends `Generic_WSI_Classification_Dataset` for MIL feature loading.

- Loads pre-computed features from `h5_files/` or `pt_files/` subdirectories.
- Returns feature tensors and labels.
- Supports optional feature caching.

---

### `dataset_modules/dataset_h5.py` — HDF5 Dataset Loading

PyTorch `Dataset` classes for loading patch data from HDF5 files.

**Classes:**

#### `Whole_Slide_Bag`
Loads pre-extracted *patch images* from HDF5 (legacy pipeline). Each `__getitem__` call reads a patch image, applies transforms, and returns it with its coordinate.

#### `Whole_Slide_Bag_FP`
Loads patch *coordinates* from HDF5 and reads image regions from the original WSI file on-the-fly using OpenSlide (fast pipeline).

| Method | Description |
|--------|-------------|
| `__init__()` | Opens HDF5 coordinate file and WSI object |
| `__getitem__()` | Reads image region from WSI at stored coordinate, applies transforms |

#### `Dataset_All_Bags`
Simple dataset that wraps a CSV file of slide IDs. Used to iterate over slides during feature extraction.

---

### `dataset_modules/wsi_dataset.py` — WSI Region Dataset

Generates patch crops from a specified rectangular region of a WSI, used during heatmap generation.

**Class: `Wsi_Region`**

| Parameter | Description |
|-----------|-------------|
| `wsi_object` | `WholeSlideImage` instance |
| `top_left`, `bot_right` | Region boundaries (default: whole slide) |
| `level` | Pyramid level (default: 0) |
| `patch_size` | Patch dimensions (default: 256×256) |
| `step_size` | Stride between patches (default: 256×256) |
| `contour_fn` | Contour-checking strategy (`four_pt_hard`, `four_pt_easy`, `center`, `basic`) |

`__getitem__()` returns the patch at the given grid index after applying the specified transforms.

---

## `models/` — Model Architectures

### `models/model_clam.py` — CLAM Model Implementation

Implements the core CLAM attention-MIL architectures.

**Classes:**

#### `Attn_Net`
Simple (ungated) attention network.
- Architecture: `L → D (Tanh) → 1` (optional dropout)
- `forward(x)` returns `(attention_scores, features)`

#### `Attn_Net_Gated`
Gated attention network.
- Architecture: two parallel branches (`Tanh` and `Sigmoid`), element-wise product, then projection.
- Improves attention quality over `Attn_Net`.

#### `CLAM_SB` (Single-Branch CLAM)
Main classification model for binary or multi-class tasks.

| Component | Description |
|-----------|-------------|
| Feature projection | `embed_dim → size[1]` (e.g., 1024 → 512) |
| Attention network | `Attn_Net` or `Attn_Net_Gated` |
| Bag classifier | `size[1] → n_classes` |
| Instance classifiers | One per class; used for clustering loss |

`forward(h, label, instance_eval, ...)`:
1. Projects input features.
2. Computes attention weights.
3. Aggregates features as a weighted sum.
4. Classifies the aggregated representation.
5. Optionally evaluates instance-level clustering loss by selecting the top-k highest- and lowest-attended patches.

Returns: `logits`, `Y_prob`, `Y_hat`, `A_raw`, `results_dict`

#### `CLAM_MB` (Multi-Branch CLAM)
Extension of `CLAM_SB` with one separate attention branch per class, providing more expressive multi-class modelling.

---

### `models/model_mil.py` — Standard MIL Baselines

Simpler MIL baselines for comparison against CLAM.

**Classes:**
- `MIL_fc` — attention-based MIL for binary classification
- `MIL_fc_mc` — multi-class extension of `MIL_fc`

---

### `models/builder.py` — Encoder Factory

Factory module for constructing pretrained encoder models.

**Key function: `get_encoder(model_name, target_img_size)`**

| `model_name` | Encoder |
|-------------|---------|
| `resnet50_trunc` | Truncated ResNet-50 (ImageNet pretrained) |
| `uni_v1` | UNI Vision Transformer (pathology-specific) |
| `conch_v1` | CONCH contrastive histopathology encoder |

Returns `(model, transforms)` ready for feature extraction.

---

### `models/resnet_custom_dep.py` — Custom ResNet-50

Defines a truncated ResNet-50 that removes the final classification head, outputting 1024-dimensional feature vectors instead.

---

### `models/timm_wrapper.py` — TIMM Model Wrapper

**Class: `TimmCNNEncoder`**
A thin wrapper around TIMM models that standardises the `forward()` interface for use in feature extraction scripts.

---

## `utils/` — Utilities

### `utils/core_utils.py` — Training Loop

Contains the main training logic and helper classes used by `main.py`.

**Classes:**

#### `Accuracy_Logger`
Tracks per-class and overall accuracy during training and evaluation.

| Method | Description |
|--------|-------------|
| `log(Y_hat, Y)` | Records a single prediction |
| `log_batch(Y_hat, Y)` | Records a batch of predictions |
| `get_summary(c)` | Returns accuracy for class `c` |

#### `EarlyStopping`
Implements patience-based early stopping.

| Method | Description |
|--------|-------------|
| `__call__(epoch, val_loss, model, ckpt_name)` | Checks stopping criterion; saves best model |
| `save_checkpoint(val_loss, model, ckpt_name)` | Persists model weights |

**Key function: `train(datasets, cur, args)`**

Full training loop for one fold:
1. Creates `DataLoader`s for train/val/test sets.
2. Builds the model (`CLAM_SB`, `CLAM_MB`, or `MIL`).
3. Initialises Adam optimiser and cosine learning-rate scheduler.
4. For each epoch: forward pass → compute bag + instance losses → backward pass → validation → early stopping.
5. Runs final test evaluation.

Returns: `(results_dict, test_auc, val_auc, 1-test_acc, 1-val_acc)`

---

### `utils/eval_utils.py` — Evaluation Utilities

**Key functions:**

| Function | Description |
|----------|-------------|
| `initiate_model(args, ckpt_path)` | Loads model architecture and populates weights from checkpoint |
| `eval(dataset, args, ckpt_path)` | Runs inference on all slides; computes AUC, accuracy, and confusion matrix |
| `summary(model, loader, args)` | Core evaluation loop; returns per-slide predictions and metrics |

---

### `utils/file_utils.py` — File I/O Utilities

| Function | Description |
|----------|-------------|
| `save_pkl(filename, obj)` | Serialises object to a `.pkl` file using pickle |
| `load_pkl(filename)` | Deserialises a `.pkl` file |
| `save_hdf5(output_path, asset_dict, attr_dict, mode)` | Saves array data to HDF5 format |

---

### `utils/utils.py` — General Utilities

| Function | Description |
|----------|-------------|
| `seed_torch(seed)` | Sets random seeds across Python, NumPy, and PyTorch |
| `get_simple_loader(dataset, batch_size, num_workers)` | Creates a `DataLoader` with sensible defaults |
| `collate_MIL(batch)` | Custom collate function for variable-length MIL bags |
| `collate_features(batch)` | Collate function for feature extraction batches |
| `generate_split(cls_ids, val_num, test_num, samples)` | Generates stratified train/val/test indices |
| `nth(iterable, n, default)` | Returns the nth element from an iterable |

---

### `utils/constants.py` — Model Constants

Defines `MODEL2CONSTANTS`, a dictionary mapping each encoder name to its preprocessing constants (mean and std values for normalisation).

---

### `utils/transform_utils.py` — Image Transforms

**Key function: `get_eval_transforms(mean, std, target_img_size)`**

Builds a `torchvision.transforms.Compose` pipeline (resize → centre crop → tensor → normalise) used before feeding patches to the encoder.

---

## `vis_utils/` — Visualisation Utilities

### `vis_utils/heatmap_utils.py` — Heatmap Generation

All functions needed to render attention heatmaps on WSIs.

**Key functions:**

| Function | Description |
|----------|-------------|
| `score2percentile(score, ref)` | Converts a raw attention score to a percentile rank |
| `drawHeatmap(scores, coords, slide_path, wsi_object, vis_level, **kwargs)` | Renders colour-coded attention overlay on WSI |
| `initialize_wsi(wsi_path, seg_mask_path, seg_params, filter_params)` | Segments tissue and prepares WSI for heatmap computation |
| `compute_from_patches(wsi_object, ...)` | Batch-extracts features, obtains attention scores, and saves results to HDF5 |

---

## `wsi_core/` — Whole Slide Image Processing

### `wsi_core/WholeSlideImage.py` — Core WSI Class

The central class for all WSI I/O and processing.

**Class: `WholeSlideImage`**

**Initialisation:** Opens the slide with OpenSlide; stores pyramid level dimensions and downsample factors.

**Key methods:**

| Method | Description |
|--------|-------------|
| `getOpenSlide()` | Returns the raw OpenSlide object |
| `initXML(xml_path)` | Loads tumour annotations from Aperio XML |
| `initTxt(annot_path)` | Loads annotations from plain-text format |
| `segmentTissue(seg_level, sthresh, mthresh, close, use_otsu, filter_params)` | Detects tissue regions: converts to HSV → median filter → threshold → morphological closing → contour detection → area filtering → hole detection |
| `createPatches_bag_hdf5(patch_size, step_size, **kwargs)` | Legacy: extracts patch images and saves to HDF5 |
| `process_contours(patch_size, step_size, **kwargs)` | Fast: saves only patch coordinates to HDF5 |
| `read_region(location, level, size)` | Extracts an image region at a given pyramid level |
| `visHeatmap(scores, coords, vis_level, **kwargs)` | Renders an attention heatmap on the slide thumbnail |
| `saveSegmentation(mask_file)` | Persists segmentation contours to a pickle file |

**Key attributes:**

| Attribute | Description |
|-----------|-------------|
| `contours_tissue` | List of tissue region contours (OpenCV format) |
| `holes_tissue` | List of hole contours within tissue regions |
| `level_dim` | Image dimensions at each pyramid level |
| `level_downsamples` | Downsample factor for each pyramid level |

---

### `wsi_core/wsi_utils.py` — WSI Helper Utilities

Low-level utility functions used by `WholeSlideImage`.

| Function | Description |
|----------|-------------|
| `isWhitePatch(patch, satThresh)` | Returns `True` if patch has low saturation (mostly white/background) |
| `isBlackPatch(patch, rgbThresh)` | Returns `True` if patch has very low RGB values (mostly black/artefact) |
| `coord_generator(x_start, x_end, x_step, y_start, y_end, y_step)` | Generator yielding `(x, y)` patch coordinates on a regular grid |
| `initialize_hdf5_bag(first_patch)` | Creates initial HDF5 file structure |
| `savePatchIter_bag_hdf5(patch)` | Appends a single patch to an open HDF5 file |
| `save_hdf5(output_path, asset_dict, attr_dict, mode)` | Generic HDF5 array writer |
| `sample_indices(source, args_dict)` | Sub-samples a coordinate array |
| `screen_coords(coords, screen_size, level_dim)` | Removes coordinates that fall outside slide bounds |
| `StitchPatches(hdf5_file_path, downscale, ...)` | Reconstructs a stitched WSI thumbnail from saved patch images |
| `StitchCoords(hdf5_file_path, wsi_object, downscale, ...)` | Reconstructs a stitched thumbnail from coordinate-only HDF5 files |

---

### `wsi_core/util_classes.py` — Contour Checking Classes

Implements several strategies for determining whether a patch coordinate falls within a tissue contour.

| Class | Strategy |
|-------|----------|
| `isInContourV1` | Checks only the top-left corner of the patch |
| `isInContourV2` | Checks the patch centre |
| `isInContourV3_Easy` | Checks all four corners (lenient; any corner inside = accept) |
| `isInContourV3_Hard` | Checks four corners with a centre-shift (strict; all must be inside) |
| `Contour_Checking_fn` | Factory that returns the correct class based on `contour_fn` string |

---

### `wsi_core/batch_process_utils.py` — Batch Processing Utilities

**Key function: `initialize_df(slides, seg_params, filter_params, vis_params, patch_params)`**

Builds a `pandas.DataFrame` where each row corresponds to one slide and each column holds one processing parameter. Allows per-slide parameter overrides before batch processing begins.

---

## `docs/` — Documentation

| File | Description |
|------|-------------|
| `README.md` | Comprehensive project documentation: installation, WSI segmentation, feature extraction, dataset preparation, training, evaluation, heatmap generation, pretrained checkpoints, and references |
| `INSTALLATION.md` | Step-by-step environment setup instructions (conda, dependencies) |
| `README_old.md` | Documentation for the deprecated legacy pipeline (`create_patches.py` + `extract_features.py`) |

---

## `presets/` — Segmentation Parameter Presets

Pre-tuned CSV parameter files for different tissue types / scanner protocols. Loaded via `--preset` flag in patching scripts.

| File | Description |
|------|-------------|
| `bwh_biopsy.csv` | Parameters optimised for biopsy samples from Brigham and Women's Hospital |
| `bwh_resection.csv` | Parameters for surgical resection samples |
| `tcga.csv` | Parameters for TCGA whole-slide images |

Each CSV row contains: `seg_level`, `sthresh`, `mthresh`, `close`, `use_otsu`, `a_t`, `a_h`, `max_n_holes`, `vis_level`, `line_thickness`, `white_thresh`, `black_thresh`, `use_padding`, `contour_fn`.

---

## `splits/` — Cross-Validation Splits

Pre-generated split files for the provided demo datasets. Used directly by `main.py` and `eval.py`.

| Directory | Description |
|-----------|-------------|
| `task_1_tumor_vs_normal_75/` | 75% labelled data splits for binary tumour vs. normal classification (10 folds) |
| `task_2_tumor_subtyping_50/` | 50% labelled data splits for 3-class tumour subtyping (10 folds) |

**Per-fold files:**
- `splits_{i}.csv` — slide IDs assigned to train / val / test
- `splits_{i}_bool.csv` — boolean membership matrix
- `splits_{i}_descriptor.csv` — descriptive statistics for the fold

---

## `dataset_csv/` — Dataset Metadata CSVs

CSV files that link slide identifiers to class labels. Required by all training and evaluation scripts.

| File | Description |
|------|-------------|
| `tumor_vs_normal_dummy_clean.csv` | 50-slide binary classification dataset (columns: `case_id`, `slide_id`, `label` ∈ {`tumor_tissue`, `normal_tissue`}) |
| `tumor_subtyping_dummy_clean.csv` | Multi-class subtyping dataset (columns: `case_id`, `slide_id`, `label` ∈ {`subtype_1`, `subtype_2`, `subtype_3`}) |

---

## `heatmaps/` — Heatmap Resources

### `heatmaps/configs/`

YAML configuration templates for `create_heatmaps.py`.

| File | Description |
|------|-------------|
| `config_template.yaml` | Example configuration covering experiment paths, data arguments, patching parameters, encoder selection, model checkpoint, and all heatmap visualisation options |

### `heatmaps/demo/`

Sample data for a quick end-to-end heatmap demonstration.

| Path | Description |
|------|-------------|
| `demo/slides/` | Two example WSI files (`C3L-01663-21.svs`, `C3L-03262-22.svs`) |
| `demo/ckpts/s_0_checkpoint.pt` | Pre-trained CLAM checkpoint for the demo |

### `heatmaps/process_lists/`

CSV files that specify which slides to process and their ground-truth labels.

| File | Description |
|------|-------------|
| `heatmap_demo_dataset.csv` | Slide list with labels for the demo heatmap run |

---

## Other Root-Level Files

| File | Description |
|------|-------------|
| `env.yml` | Conda environment specification listing all Python and system dependencies (PyTorch, OpenSlide, OpenCV, scikit-learn, etc.) |
| `LICENSE.md` | GPL-3.0 open-source license |
| `.gitignore` | Specifies files and directories excluded from version control (compiled files, data, model checkpoints, etc.) |

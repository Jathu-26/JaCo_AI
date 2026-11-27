# Coconut AI Reliability Audit

Local Streamlit research application for five-class coconut disease classification, robustness, explanation and calibration studies. No weights, images or measured findings are bundled. The [Mendeley dataset](https://data.mendeley.com/datasets/gh56wbsnj5/1) must be downloaded and split under your own data governance process.

## Windows setup

Use the existing Python 3.12 environment at the repository root:

```powershell
Set-Location 'C:\Users\jeyar\Desktop\Research\Model'
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
Set-Location .\coconut_ai_reliability
python -m pip install -r requirements.txt
python -m pytest -q tests --basetemp .pytest_local
python -m streamlit run app.py --server.address localhost --server.port 8501
```

PyTorch CUDA users should install the appropriate PyTorch wheel for their installed CUDA driver before installing the remaining requirements. CPU inference works but Grad-CAM and dataset sweeps may be slow. A CUDA GPU with at least 8 GB VRAM is recommended for training with batch size 16; reduce batch size if memory is limited.

For the optional Chrome browser smoke test, install `requirements-browser.txt`, start the app in one PowerShell window, then run `python tests/browser_smoke.py` in another. The test uses the locally installed Chrome executable.

## Data and checkpoints

Create `data/train`, `data/validation`, `data/test`; inside each, create one folder per exact class name in `config.yaml`. Keep one field scene or near-duplicate group in only one split. **Leakage Review** checks decoded-pixel hashes, source IDs, perceptual hashes and structural similarity; unresolved candidates block training. Researchers can reject visual false positives or create a new group-aware split without changing the original dataset. Do not use test images for model choice, temperature fitting or threshold selection. Keep an immutable record of split IDs and source IDs.

Train each model, ideally with three independent seeds (store each checkpoint separately before the next run):

```powershell
python train.py --model resnet50 --seed 42 --epochs 20
python train.py --model efficientnet_b0 --seed 42 --epochs 20
```

The default training script starts from random weights. Larger training data and a tuned training schedule may be needed. Checkpoints must be dictionaries containing `state_dict` and `metadata`, with exact architecture, ordered classes and preprocessing fields matching `config.yaml`. The loader rejects raw ImageNet weights and mismatched heads. Training writes the best validation-loss checkpoint to `models/<model>.pth`, including training configuration, seeds and train/validation IDs. External coconut-trained checkpoints can be converted to that format after independently checking their class order and preprocessing.

## Research workflow

### Dataset Studio and self-trained models

Open **Dataset Studio**, create a dataset profile, and select it in the sidebar. New profiles start with six classes, including **Healthy — No Disease**; the legacy five-class profile remains available. Add or rename classes without editing source code. Use **Dataset Management** to upload individual images, multiple images, a folder, or a ZIP. Folder names propose labels, and saved images receive IDs, checksums, dimensions, capture groups, verification state, and a dataset version. The Studio gallery supports filtering, batch relabelling, verification, editing, deletion, quality checks, and version snapshots. Export the labelled library and class mapping from the Studio.

Prepare a 70/15/15 split in Dataset Studio after verifying labels. The splitter groups capture IDs, exact duplicates, and near duplicates before assignment and saves `split_manifest.csv` and `split_config.json`. It refuses to replace an existing split or produce a training/validation split missing a class. Both ResNet-50 and EfficientNet-B0 use this same split. Use a new dataset profile when preparing a different split. Test images are held out from training and validation-based model selection.

Open **Model Training** to train ResNet-50, EfficientNet-B0, both sequentially, or the smaller JaCo CNN. Choose random initialization or ImageNet transfer learning for the two standard architectures. The background process records real batch and epoch events, saves the best validation-loss checkpoint, and writes a last-epoch state for resuming after cancellation. ImageNet weights may need a first-time download; random initialization works offline. A CPU can train, although the standard architectures will be slow. Checkpoints store ordered classes, preprocessing, split and dataset IDs, training settings, history, validation metrics, seeds, and software versions.

Use **Trained Models** to export, rename, import, compare, and select compatible checkpoints. **Disease Detection** accepts one image, multiple images, or a folder and reports class probabilities plus separate uncertain and poor-quality statuses. The selected model's class list controls available predictions: a five-class model cannot predict Healthy. The existing **Automated Testing**, H1, H2, and H3 pages accept checkpoints trained in the selected profile. H3 temperature fitting uses validation images; missing masks remain unevaluated, and symptom alignment for Healthy samples is marked not applicable. The Image Processing batch tab can take a Dataset Studio split directly and preserves source IDs, labels, and split assignment in its manifest.

### Downloadable image processing

The **Batch Folder** tab accepts image files, a browser folder upload, a ZIP with nested class folders, or a local server folder path. It stages originals under `generated_datasets/<run-id>/originals` and writes each output immediately under `outputs/<transformation>/<severity>/<original class path>`. Source files are never changed. The CSV manifest records source IDs, labels, split, parameters, seeds, paths, mask paths, status and errors. The JSON configuration records the reproducible settings. A source image ID cannot be assigned to a different split in another generated run.

Batch foreground processing uses GrabCut or a supplied white-foreground mask. Inspect the saved mask preview and upload a corrected mask with the same relative path or a unique filename to create a revised run. Failed segmentation is recorded as a failure. Foreground exports are transparent PNGs. The scientific background-only image replaces foreground pixels with the original image-wide per-channel RGB mean; this neutral replacement does not perform cosmetic inpainting. Background replacement is a separate transformation. Generated test datasets can be selected by transformation and severity on **Automated Testing** for H1, H2 and H3. The automated audit composites transparent foreground PNGs over neutral gray before RGB model evaluation.

Open **Image Processing** in the sidebar and upload a PNG or JPEG. Use the brightness, blur, and noise sliders to preview and download each result. Brightness below 1 darkens the image and above 1 brightens it. In **Combine effects**, choose any two or all three effects; the same three sliders control the combined image. Download the foreground and background separately, or replace the background with a color, an uploaded image, or a blurred copy of the original. Choose PNG or JPEG for each download; PNG preserves transparency in the separated images, while JPEG fills empty areas with white. Automatic separation estimates the subject from the image; upload a white-foreground, black-background mask when a more precise boundary is needed. This page works without a trained checkpoint.

### Automated one-click audit

The first sidebar page, **Automated Audit**, accepts a single image, multiple images, an entire folder (`Folder` upload mode), or a ZIP. A ZIP can contain class folders such as `Bud Rot/image01.jpg`; alternatively upload a CSV manifest with `image_id,label` columns. Class labels must match `config.yaml` exactly. Duplicate or unreadable files appear in the failure table. Optional foreground and expert symptom masks are matched to input images by filename stem. Masks are never invented.

Select ResNet-50, EfficientNet-B0 or both, then click **RUN ALL TESTS**. Separate buttons run H1, H2 or H3. The page shows progress, baseline predictions, the nine H1 corruptions, all three H2 heatmaps and their insertion/deletion measures, H3 confidence decisions, model summaries and a searchable per-image report. Download the results ZIP for CSV files, originals, overlays, heatmaps and JSON provenance; download the PDF for a compact research report. The ZIP's `audit.json` contains checkpoint metadata, seed, split ID, software versions, parameters and detailed experiment history.

For H3, provide a separate labelled validation upload or use the prepared `data/validation` split. The uploaded test set must have labels to calculate ECE, accuracy, NLL or Brier. Unlabelled images still receive exploratory predictions and confidence decisions. Standard Eigen-CAM is class agnostic. Insertion/deletion on every image is computationally expensive on CPU; begin with a small labelled subset and then run the planned held-out set. The system records unavailable mask-dependent tests and processing errors rather than treating them as successes.

The app requires coconut-trained checkpoints. The locally prepared `data` split does not itself create `models/resnet50.pth` or `models/efficientnet_b0.pth`; run `train.py` to create those files. The CPU-only machine may take a long time to train and audit a large dataset.

1. **Phase 1:** Populate the three splits, inspect duplicates, train or load checkpoints, then use Model Evaluation for a test-set baseline and per-image predictions.
2. **Phase 2:** Upload an image on H1, select brightness, blur or noise and inspect predictions. Run a labelled test-set severity sweep for accuracy, macro-F1 and flip rate. Upload a foreground mask for background interventions; inspect its quality and the foreground control. Use paired confidence intervals before assessing the predefined 5-point and 10% hypotheses.
3. **Phase 3:** On H2, upload the same image and generate Grad-CAM, Grad-CAM++ and class-agnostic Eigen-CAM. Run the shared blockwise insertion/deletion protocol. Upload expert symptom and foreground masks for alignment and background attribution. Symptom overlap alone is not faithfulness.
4. **Phase 4:** On H3, run validation and test calibration. Temperature is fitted only on validation logits. The page shows ECE, NLL, multiclass Brier, accuracy, risk–coverage and a validation-selected 80% coverage threshold. Per-image thresholding is exploratory. Labelled ID and OOD groups are needed for defensible OOD detection metrics; the `ood_detection` function provides AUROC/AUPR for such groups.
5. **Phase 5:** Use Model Comparison and Statistical Analysis with identical held-out test IDs. Export CSV, charts and configuration from the relevant pages. Repeat training over three seeds and report sample sizes, intervals, effect sizes and corrected p-values where appropriate.

`modules/reporting.py` supplies a provenance record schema and CSV writer for scripted experiments. Every published result should include checkpoint ID, split ID, image ID, experiment parameters, random seed and UTC timestamp. Never describe a single-image result as a dataset-level conclusion.

## Troubleshooting

- **Missing checkpoint:** Train locally or add a compatible coconut-trained checkpoint. The dashboard never substitutes ImageNet predictions.
- **Class mismatch:** Match the exact class order and preprocessing in `config.yaml` to checkpoint metadata.
- **No labelled samples:** Check split and class folder names; they are case sensitive in configuration.
- **CUDA memory error:** Reduce training batch size or use CPU. Avoid running full H2 faithfulness on very large images.
- **Invalid mask:** Use a binary image with substantial foreground and background; visually inspect its alignment with the input image.
- **Package install failure:** Use Python 3.11/3.12 and an environment with compatible PyTorch and torchvision builds.

The dashboard does not generate claims or substitute synthetic outcomes for missing research data.

## Updated research dashboard

The sidebar now groups pages into Overview, Data and Training, Evaluation, Analysis and Reports. **Dashboard** shows actual image counts, available checkpoints and measured audit metrics; unavailable results display “Not Available.” Use the theme toggle in the sidebar for a light or dark presentation.

**Dataset Management** previews ZIP, multiple-image or folder uploads, checks labels and duplicate/corrupt images, and can save a validated upload to `datasets/<timestamp>`. **Dataset Splitting** previews train/validation/test proportions and can generate an active split only when `data/` is empty; it will not overwrite the existing prepared split. The source library must contain all five configured class folders. The current prepared split remains available for training and evaluation.

**Model Training** starts `train.py` in a managed background process, writes event and console logs under `results/training`, displays real epoch losses, accuracy and macro-F1, and requests cancellation via a flag checked between batches. Refresh Progress reads the process log without restarting it. The image size control follows `config.yaml` so checkpoint preprocessing stays consistent. The checkpoint is marked complete only after the training process saves it.

**Trained Models** lists checkpoint metadata and distinguishes validation metrics from test results. **Individual Image Results** searches the current automated audit and opens H1, H2 and H3 detail tabs. **Export Reports** previews the selected model and experiment date and downloads actual audit artifacts. No benchmark values or research findings are bundled.

## Manual and batch image labelling

Open **Dataset Management**. The **Individual Images** tab accepts one or many PNG/JPEG files; each preview has its own disease dropdown. The **Folder / Batch** tab accepts a folder, multiple files or labelled ZIP archives. Choose a label for each folder and apply it to that folder's images, then correct individual labels in the gallery. When a path contains one of the configured disease folder names, it appears as a suggestion; you must review and confirm those suggestions before saving. The optional advanced CSV input (`image_id,label`) remains available.

**Save Labels** writes images with unique generated IDs into `datasets/labelled/<class>/` and creates `datasets/labelled/manifest.csv` automatically. The saved-image table lets you search, filter, preview and correct labels. Changing an existing label requires an explicit overwrite confirmation. The CSV tracks original filenames, hashes, labels, source and update timestamps.

For new labelled library images, **Add reviewed labelled images to training split** checks active train, validation and test images for duplicates, then adds only unique reviewed images to `data/train/<class>/`. It never adds them to the held-out validation or test splits. If an image already belongs to an active split, changing its saved label moves its active file within the same split to the corrected class folder. An unlabelled correction moves it to that split's `Unlabelled` folder, where training and labelled evaluation exclude it. Label changes and additions create `results/REEVALUATION_REQUIRED.json` and a history in `results/label_changes.jsonl`; older model and experiment results need review or rerunning. The H1, H2, H3 and training pipelines read the active split folders, so corrected active labels are used in subsequent runs.

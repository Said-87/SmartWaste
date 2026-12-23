# Smart Waste Classification System

A compact, student-friendly semester project that classifies a single waste item as cardboard, glass, metal, paper, plastic, or trash. It uses transfer learning with MobileNetV2 and EfficientNetB0 and a native Streamlit dashboard.

## Run the saved classifier

From this project directory on the configured Windows machine, run `E:\swv\Scripts\python.exe -m streamlit run app.py`. No training is needed. The ensemble classified 778 of 917 test images correctly (84.84%). The original MobileNetV2 scored 79.06% on this split. With a 50% score cutoff, 835 predictions qualified for advice and 741 were correct (88.74%). See [the report](documentation/project_report.md) for the validation procedure.

## Experiments

Run `python challenger.py` to train an EfficientNetB0 classifier using frozen features and the saved split. It writes a separate model and validation results under `experiments/efficientnetb0/`. Only compare on validation during development. Run `python compare.py` to compare the two models with their equal-weight average. It writes selected.keras and comparison.json to the experiment folder without replacing the active classifier. The included notebook retrains MobileNetV2 only.

Running `python train.py` replaces the active checkpoint. Back up models and results before retraining. For a longer run use `python train.py --epochs 40`. Run evaluation again after training. Evaluation selects a cutoff using validation before measuring test performance. If no threshold meets the accuracy and coverage targets it falls back to 60%.

## Requirements

- Python 3.10–3.12 (Python 3.12 recommended)
- Internet access for the first dataset download and ImageNet weights download
- About 2 GB free space for the prepared images, downloaded artifacts, and Python packages
- CPU works; training speed depends on the computer. Google Colab GPU instructions are in `notebooks/training.ipynb`.

For a fresh installation and retraining, use these commands on Windows from this folder.

```powershell
py -3.12 -m venv E:\swv
E:\swv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_dataset.py --include-realwaste
python train.py
python evaluate.py
python -m streamlit run app.py
```

The app does not train on startup. If TensorFlow does not install on native Windows, use WSL2 or the provided Colab notebook and copy the exported `models` and `results` artifacts into this project.
The short virtual-environment path above avoids Windows' legacy maximum-path limitation while installing TensorFlow headers. Use a short writable path on your machine if `E:\swv` is unavailable.

## Dataset and methodology

`download_dataset.py` downloads the public [TrashNet repository](https://github.com/garythung/trashnet) and extracts its published `dataset-resized.zip`. It verifies each image, skips corrupt files, removes exact SHA-256 duplicates, and reports actual class counts in `results/dataset_statistics.json`. No images or metrics are fabricated. The downloader requires no account. If automated downloading is unavailable, download and extract the repository ZIP, extract `data/dataset-resized.zip` into a folder, then run `python download_dataset.py --source-dir "C:\path\to\dataset-resized"` to prepare and count those real images.

To add more real-world photos, run `python download_dataset.py --include-realwaste`. This also downloads [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), a 4,752-image landfill dataset released under CC BY 4.0 (DOI: [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)); the importer uses a pinned [Hugging Face mirror](https://huggingface.co/datasets/shahzaibvohra/realwaste). It downloads only the 3,587 images in Cardboard, Glass, Metal, Paper, Plastic, and Miscellaneous Trash (mapped to `trash`), skipping Food Organics, Textile Trash, and Vegetation because they do not match this project's labels. The downloader reports image progress and retries failed requests. It verifies files and removes exact duplicates against the existing dataset. Expect about 455 MiB of source images and allow roughly 1.5 GB of extra free space for the cache and prepared copies. After importing, run `python train.py` and `python evaluate.py` to regenerate the model and metrics.

The split is stratified 70%/15%/15% with seed 42. The split file stores relative filenames and labels; the script checks that no path appears in two subsets. All images are resized to 224 × 224 when loaded. Training-only rotation, horizontal/vertical translation, zoom, and horizontal flip augmentations are part of the model's training behavior. Pixel scaling is identical to MobileNetV2 `preprocess_input`.

The model starts with a frozen ImageNet MobileNetV2 base and a six-class classification head. Training uses class-weighted sparse categorical cross-entropy to reduce the effect of class imbalance, with light rotation, translation, zoom, horizontal flips, contrast and brightness augmentation. By default, training runs up to 10 head-training epochs followed by up to 10 fine-tuning epochs; only the last 30 backbone layers are unfrozen, Batch Normalization stays frozen, and fine-tuning uses a lower learning rate. Each stage uses validation-loss early stopping (patience 5), and the best validation-loss checkpoint is kept as `models/waste_classifier.keras`. Use `python train.py --epochs 20` to run the default schedule; fewer epochs are split between the two stages when possible.

## Project files and generated results

- `download_dataset.py`, `train.py`, `evaluate.py`: reproducible data and ML pipeline
- `utils.py`: shared image handling, classification, bin suggestions, and splitting
- `app.py`: Predict, Dataset, and Performance dashboard pages
- `models/class_indices.json`: stable model output-index mapping
- `results/dataset_statistics.json`, `dataset_splits.json`, `training_history.json`: measured data and run metadata
- `results/evaluation_metrics.json`, `prediction_examples.json`, and PNG charts: held-out evaluation
- `screenshots/`: genuine screenshots of the Predict, Dataset, Performance, and low-confidence views
- `tests/`: focused image decoding, split, video-frame, and disposal-guidance checks
- `notebooks/training.ipynb`: Google Colab workflow
- `documentation/`: short report and viva guide

Results and charts appear only after successful training and evaluation. The dashboard explains which step is missing rather than displaying placeholder metrics.

## Tests

```powershell
pytest -q
```

## Webcam notes

Open the app on localhost or HTTPS. Choose **Predict → Live webcam → Start camera** and allow camera access. If the preview is dark, select the HD camera in the device list and close any other app using the camera. Center one item inside the square in good light. The preview starts while the classifier warms up. **Stop camera** or leaving the live tab releases the camera.

The browser previews video locally, with audio disabled. It sends a 224 × 224 JPEG of the center square to the Streamlit server only after the previous sample has been processed. A separate Python worker keeps the saved TensorFlow model warm for live, upload and snapshot predictions. Live results average up to three samples and withhold bin advice when the current prediction disagrees with the average. Uniform frames and camera changes clear the history. This six-class model cannot reliably detect unrelated objects or empty scenes.

## ScreenShots
![alt text](screenshots/dataset.png)
![alt text](screenshots/low_confidence.png)
![alt text](screenshots/performance.png)
![alt text](screenshots/predict.png)


## License and attribution

TrashNet dataset source: [garythung/trashnet](https://github.com/garythung/trashnet). Consult the source repository's license and cite TrashNet in submitted academic work.

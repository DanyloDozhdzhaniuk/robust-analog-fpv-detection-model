<div align="center">

# ROBUST ANALOG FPV DETECTION MODEL

### Distortion-resilient person and car detection model for analog FPV DVR footage, fine-tuned on YOLO26m

[![Hugging Face](https://img.shields.io/badge/-Hugging%20Face-yellow?logo=huggingface&labelColor=black&color=yellow)](https://huggingface.co/DanyloDozhdzhaniuk/robust-analog-fpv-detection-model)

**[Usage](#usage) · [Pipeline Explanation](#pipeline-explanation)**

<img src="docs/tiers.png">

</div>

<br/>

Source code for dataset creation, training, and evaluation of the [DanyloDozhdzhaniuk/robust-analog-fpv-detection-model](https://huggingface.co/DanyloDozhdzhaniuk/robust-analog-fpv-detection-model) model. The trained weights, along with details about the training data and evaluation results are located on its Hugging Face page.

## Usage

### Setup

#### Clone the Repository and Install Dependencies

```bash
git clone https://github.com/DanyloDozhdzhaniuk/robust-analog-fpv-detection-model
cd robust-analog-fpv-detection-model
pip install -r requirements.txt
```

#### Preparing the files

Make sure to prepare the FPV drone footage you will build the dataset on. Ensure that it is high quality, as [filters.py](filters.py) will add custom analog noise and artifact filters to the provided footage.

### Pipeline Execution
To build a dataset, train the model, and evaluate it, make sure to run the files in the following order:

[build_dataset.py](build_dataset.py) (`build_dataset()`) -> [transplant_yolo_weights.py](transplant_yolo_weights.py) (`transplant_yolo_weights()`) -> [train_model.py](train_model.py) (`train()`) -> [evaluate_model.py](evaluate_model.py) (`evaluate()`)

Before training make sure to create a data.yaml file (See [data.example.yaml](data.example.yaml)).

## Pipeline Explanation

### [build_dataset.py](build_dataset.py)

1. Breaks the provided footage into frames and saves overlapping 640x640 tiles. Saves the detected objects into corresponding .txt files.

2. Applies analog distortion filters to original tiles. Tiles are labeled by applied tiers.

3. Splits altered tiles and their .txt files into train, val and test, creating a finished dataset for future steps. Train, val, and test splits contain 70%, 20%, 10% of all collections (clean, tier1, tier2, tier3) respectively.

Filters applied for each tier:

<div align="center">

| Tiers | Filters (in the application order) |
| --- | --- |
| clean | none |
| tier1 | light `reduce_quality()`, light `color_bleed()` |
| tier2 | medium `reduce_quality()`, medium `color_bleed()`, `interlacing_artifacts()` |
| tier3 | heavy `reduce_quality()`, heavy `color_bleed()`, `analog_static()`, `sync_error()` |

</div>

Intensities of all filters are configurable.

### [transplant_yolo_weights.py](transplant_yolo_weights.py) 

Keeps only the person and car classes from the chosen YOLO model (must strictly have 80 classes). During training, no weights will be cleared from the original model, keeping the pretrained knowledge for these classes. 

### [train_model.py](train_model.py)

Contains a function to start the training. Original parameters are what I used during the initial training. You may change the parameters if you prefer. Keep in mind that I trained the model returned by the `transplant_yolo_weights()` function, as explained above.

### [evaluate_model.py](evaluate_model.py)

Used for evaluating the fine-tuned YOLO model. Returns a dictionary storing mAP50, mAP50-95, precision, and recall. If you need more metrics, you can add them in the `return` statement. 

## License

This repository contains files that use the Ultralytics library, so it inherits Ultralytics' [AGPL-3.0](LICENSE) license.
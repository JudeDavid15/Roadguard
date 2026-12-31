# RoadGuard
## Reliable Vulnerable Road User Detection Under Adverse Driving Conditions

RoadGuard is a computer vision project investigating vulnerable road user (VRU) detection in driving scenes using **YOLO26n** and the **BDD100K dataset**.

The detector focuses on two classes:
- Pedestrians
- Riders

The project investigates how training-data distribution, environmental conditions, and input resolution affect detection performance. It also includes ONNX model export, inference optimization, and a CPU-based deployment pipeline.

## Key Experiments

- Fine-tuning a pretrained YOLO26n detector on BDD100K.
- Image-level oversampling of rider-containing training images.
- Original versus oversampled model comparison.
- Environmental condition analysis across weather, time of day, and scene categories.
- 640 × 640 versus 960 × 960 input resolution comparison.
- Object-size-based detection recall analysis.
- Class-confusion and false-positive analysis.
- ONNX export and PyTorch/ONNX numerical equivalence testing.
- CPU inference benchmarking and Streamlit deployment.

## Model Details

| Property | Value |
|---|---|
| Architecture | YOLO26n |
| Dataset | BDD100K |
| Classes | Pedestrian, Rider |
| Input resolutions | 640 × 640, 960 × 960 |
| Deployment format | ONNX |
| Inference runtime | ONNX Runtime |
| Execution provider | CPUExecutionProvider |

Two model variants are provided:
- **Original:** trained using the original training distribution.
- **Oversampled:** trained with duplicated rider-containing training images.

## Validation Results

### Original vs. Oversampled (640 resolution)

| Metric | Original | Oversampled |
|---|---:|---:|
| Precision | 0.6576 | 0.6733 |
| Recall | 0.4279 | 0.4407 |
| mAP50 | 0.4854 | 0.5051 |
| mAP50-95 | 0.2376 | 0.2521 |

### Class-wise AP50

| Class | Original | Oversampled |
|---|---:|---:|
| Pedestrian | 0.5684 | 0.5746 |
| Rider | 0.4023 | 0.4356 |

### Resolution Comparison (Original Model)

| Resolution | mAP50 | mAP50-95 | Recall |
|---|---:|---:|---:|
| 640 | 0.4854 | 0.2376 | 0.4279 |
| 960 | 0.5365 | 0.2690 | 0.4728 |

Higher resolution improved validation detection metrics, but increased inference cost.

These are standard Ultralytics validation metrics. They are distinct from the custom fixed-threshold metrics documented in the experiment report.

## ONNX Deployment and Benchmarking

The trained models were exported to ONNX and evaluated using ONNX Runtime.

**CPU benchmark — Oversampled 640 model**

| Metric | Result |
|---|---:|
| Images processed | 10,000 |
| Mean pipeline latency | 49.66 ms/image |
| Median pipeline latency | 47.40 ms/image |
| Approximate throughput | 20.14 images/sec |

Benchmark conducted using ONNX Runtime CPU on Kaggle. This is not an edge-device benchmark.

**PyTorch vs. ONNX comparison**

On a 200-image sample:
- 172 matched detections.
- Mean matched bounding-box IoU: 0.9943.
- Mean confidence difference: 0.0045.

These results indicate close agreement on the evaluated sample, not universal equivalence.

## Installation

Clone the repository:

```bash
git clone https://github.com/JudeDavid15/Roadguard.git
cd RoadGuard
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running Inference

Run inference on a single image:

```bash
python src/roadguard_inference.py --model models/roadguard_oversampled_640.onnx --source path/to/image.jpg --output outputs
```

Run inference on a directory:

```bash
python src/roadguard_inference.py --model models/roadguard_oversampled_640.onnx --source path/to/images --output outputs
```

For 960-resolution inference:

```bash
python src/roadguard_inference.py --model models/roadguard_oversampled_960.onnx --source path/to/image.jpg --output outputs --imgsz 960
```

Optional arguments:

| Argument | Default | Description |
|---|---:|---|
| `--imgsz` | 640 | Input resolution |
| `--conf` | Model configuration | Confidence threshold override |
| `--iou` | 0.40 | NMS IoU threshold |

## Streamlit Interface

Launch the interactive application:

```bash
python -m streamlit run app.py
```

The interface provides image-based inference and visualized detection outputs.

## Dataset

RoadGuard uses the BDD100K dataset for training and evaluation.

The dataset is not included in this repository. Obtain it through its official distribution and follow the applicable dataset terms.

## Detailed Experiment Report

The complete experimental methodology, training comparisons, environmental condition analysis, object-size analysis, class-confusion results, ONNX validation, benchmarking methodology, and limitations are documented separately.

**[Read the Final Experiment Report](docs/final_experiment_report.md)**

## Limitations

- Rider annotations are substantially fewer than pedestrian annotations.
- Image-level oversampling duplicates complete images, including pedestrians and background content.
- Small vulnerable road users remain difficult to detect.
- Higher input resolution increases inference cost.
- Confidence thresholds were selected using the validation set.
- The test split was used for exploratory diagnostics and was not kept completely untouched.
- Environmental comparisons are descriptive, not causal.
- CPU latency depends on hardware and runtime configuration.
- This project is an experimental detector, not a collision-avoidance system or safety-critical application.

## Reproducibility and Licensing

Training and evaluation were conducted using Kaggle with a Tesla T4 GPU. Deployment benchmarking used ONNX Runtime CPU.

Check the applicable licenses and terms for YOLO26, pretrained weights, ONNX exports, and BDD100K before redistribution.

# RoadGuard — Final Experiment Report

Report updated: 2026-12-28

## 1. Project overview

RoadGuard investigates vulnerable road user (VRU) detection under varying driving conditions using BDD100K. The detector focuses on two classes: pedestrian and rider.

The experiments compare a YOLO26n model fine-tuned on the original training distribution with a model trained using image-level oversampling of rider-containing training images. Both checkpoints are evaluated at 640 and 960 pixel input resolutions.

The work examines detection quality, class confusion, object-size effects, environmental subsets, and CPU inference deployment.

## 2. Dataset and training

- Dataset: BDD100K.
- Classes: pedestrian and rider.
- Training images: 70,000 original; 73,590 after oversampling.
- Validation images: 10,000.
- Test images: 20,000.
- Original training annotations: 91,405 pedestrians and 4,521 riders.
- Oversampling method: duplicate rider-containing training images once.
- Model: YOLO26n, fine-tuned for 10 epochs.

Oversampling duplicates complete images, not individual rider objects. It therefore also repeats pedestrians and background content in those images; it is not strict class balancing.

## 3. Validation detection performance

The following results use class-specific confidence thresholds: pedestrian 0.20, rider 0.30 at 640 and 0.40 at 960. NMS IoU is 0.40 and the one-to-one matching IoU threshold is 0.50.

The following table counts wrong-class predictions among matched ground-truth/prediction pairs at the fixed evaluation thresholds. It does not include unmatched ground-truth objects or unmatched predictions.


| Model | Class | GT | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original_640 | Pedestrian | 13262 | 6824 | 2639 | 6438 | 72.11% | 51.46% | 60.06% |
| Original_640 | Rider | 649 | 201 | 79 | 448 | 71.79% | 30.97% | 43.27% |
| Oversampled_640 | Pedestrian | 13262 | 6895 | 2755 | 6367 | 71.45% | 51.99% | 60.19% |
| Oversampled_640 | Rider | 649 | 240 | 127 | 409 | 65.40% | 36.98% | 47.24% |
| Original_960 | Pedestrian | 13262 | 7844 | 3159 | 5418 | 71.29% | 59.15% | 64.65% |
| Original_960 | Rider | 649 | 215 | 88 | 434 | 70.96% | 33.13% | 45.17% |
| Oversampled_960 | Pedestrian | 13262 | 7992 | 3458 | 5270 | 69.80% | 60.26% | 64.68% |
| Oversampled_960 | Rider | 649 | 258 | 112 | 391 | 69.73% | 39.75% | 50.64% |

Predictions and ground-truth boxes were matched using class-agnostic Hungarian assignment based on IoU. Matches below the IoU threshold of 0.50 were rejected. Classification errors were then accounted for using the matched prediction and ground-truth classes: wrong-class matches count as a false negative for the ground-truth class and a false positive for the predicted class. This matching procedure is used for fixed-threshold diagnostics and is not equivalent to COCO evaluation.

### Interpretation

- Increasing resolution from 640 to 960 improves rider recall for both training variants.
- Oversampling improves rider recall at both resolutions.
- Oversampled 960 achieves the highest rider F1 in this comparison.
- Rider precision decreases after oversampling, reflecting an increase in false rider predictions.
- Pedestrian F1 changes very little between the original and oversampled models.

These are custom fixed-threshold validation metrics, not COCO mAP. Thresholds were selected using this validation set, so the results are not an independent estimate of performance.

## 4. Rider performance by object size

Object size is defined using ground-truth bounding-box height in the original image: small below 32 pixels, medium from 32 to 64 pixels, and large at least 64 pixels.

| Model | Size | GT | Correct rider TP | FN | Recall |
|---|---|---:|---:|---:|---:|
| Original_640 | Small | 163 | 2 | 161 | 1.23% |
| Original_640 | Medium | 200 | 36 | 164 | 18.00% |
| Original_640 | Large | 286 | 163 | 123 | 56.99% |
| Oversampled_640 | Small | 163 | 4 | 159 | 2.45% |
| Oversampled_640 | Medium | 200 | 46 | 154 | 23.00% |
| Oversampled_640 | Large | 286 | 190 | 96 | 66.43% |
| Original_960 | Small | 163 | 7 | 156 | 4.29% |
| Original_960 | Medium | 200 | 54 | 146 | 27.00% |
| Original_960 | Large | 286 | 154 | 132 | 53.85% |
| Oversampled_960 | Small | 163 | 15 | 148 | 9.20% |
| Oversampled_960 | Medium | 200 | 66 | 134 | 33.00% |
| Oversampled_960 | Large | 286 | 177 | 109 | 61.89% |

### Interpretation

Small riders remain difficult to detect across all configurations. The oversampled 960 model reaches 9.20% recall for small riders, 33.00% for medium riders, and 61.89% for large riders.

Higher resolution provides a substantial improvement for small and medium riders, while the large-object results change less consistently.

## 5. Class confusion

Class confusion was measured by examining matched ground-truth and predicted boxes. A rider matched to a pedestrian prediction is a rider classification error, not a correct rider detection.

| Model | Rider predicted as pedestrian | Pedestrian predicted as rider |
|---|---:|---:|
| Original 640 | 120 | 21 |
| Oversampled 640 | 99 | 39 |
| Original 960 | 125 | 34 |
| Oversampled 960 | 97 | 40 |

Oversampling reduces rider-to-pedestrian confusion in these matched objects, while pedestrian-to-rider confusion increases slightly.

## 6. Environmental condition analysis

Condition-wise evaluation compared the original and oversampled models
across weather, time-of-day and scene categories.

The comparison covered 12 groups:
- Weather: clear, overcast, rainy, snowy, partly cloudy and undefined.
- Time of day: daytime, night and dawn/dusk.
- Scene: city street, highway and residential.

### Mean changes after oversampling

Changes below are unweighted means across the 12 groups for each class.

| Metric | Pedestrian | Rider |
|---|---:|---:|
| Precision | +5.92 percentage points | -0.91 percentage points |
| Recall | -2.08 percentage points | +3.70 percentage points |
| AP50 | +0.89 percentage points | +3.42 percentage points |
| AP50-95 | +0.38 percentage points | +2.70 percentage points |

### Consistency across groups

- Rider recall improved in all 12 groups.
- Rider AP50 and AP50-95 improved in all 12 groups.
- Rider precision improved in 4 groups and declined in 8.
- Pedestrian precision improved in all 12 groups.
- Pedestrian AP50 and AP50-95 improved in 10 groups and declined in 2.
- Pedestrian recall improved in 2 groups, declined in 9 and was unchanged in 1.

### Interpretation and limitations

The results suggest that rider-containing image oversampling improves
rider detection across the evaluated condition groups, particularly in
recall and AP. However, rider precision does not improve consistently.

Pedestrian precision improves consistently, while pedestrian recall
declines in most groups. This illustrates a trade-off rather than a
uniform improvement across both classes.

The averages are unweighted across groups, so they should not be
interpreted as pooled dataset-wide performance changes. The condition
groups overlap across weather, time and scene dimensions. Group sizes
also vary: weather groups contain 738-5,346 images, time-of-day groups
778-5,258 images, and scene groups 1,253-6,112 images.

Some groups have relatively few rider annotations, making their
individual estimates less stable. These comparisons are descriptive,
not causal; differences in object size, class frequency and scene
composition may contribute to the observed results.


## 7. Model export and deployment

- Export format: ONNX.
- Deployment runtime: ONNX Runtime.
- Execution provider: CPUExecutionProvider.
- Exported input sizes: 640 and 960.
- Raw model output shapes: 640 -> (1, 6, 8400); 960 -> (1, 6, 18900).

Numerical comparisons between PyTorch and ONNX outputs showed close agreement. A 200-image detection comparison at 640 matched 172 detections, with a mean matched IoU of 0.9943. This is evidence of strong agreement on that sample, not proof of universal equivalence.

The deployment implementation includes image preprocessing, ONNX inference, class-wise NMS, coordinate restoration, annotated output, and a Streamlit interface.

A 10,000-image CPU CLI run of the 640 model measured approximately 49.66 ms mean pipeline latency per image, or approximately 20.14 images per second, in the Kaggle environment. This is a benchmark of that environment and implementation, not an edge-device guarantee.

## 8. Limitations

1. Rider annotations are substantially fewer than pedestrian annotations.
2. Image-level oversampling repeats other content in rider-containing images.
3. Small rider detection remains weak, even at 960 resolution.
4. Higher resolution increases inference cost.
5. Confidence thresholds were selected on the validation set.
6. The test set was used for earlier exploratory analysis and diagnostics; it was not kept completely untouched throughout the project.
7. Condition-wise comparisons are observational and potentially confounded.
8. CPU latency depends on hardware, runtime, preprocessing, and postprocessing.
The environmental condition groups overlap across dimensions, and the reported unweighted group averages do not account for differences in group sample size.

## 9. Conclusion

The experiments indicate that both higher input resolution and rider-containing image oversampling can improve rider detection recall. The strongest rider fixed-threshold F1 result among the tested configurations came from the oversampled model at 960 resolution.

However, the improvement is not free: rider precision decreases, small-object recall remains low, and 960-resolution inference is computationally more expensive. The results support a trade-off between detection performance and inference cost rather than a universally superior configuration.

RoadGuard is an experimental object-detection and deployment project. It does not establish collision prediction, autonomous-driving safety, or real-world safety guarantees.
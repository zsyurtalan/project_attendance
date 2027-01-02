# Test B - SCRFD + LBPH - Experiment 1

Classroom templates: 01, 02, 03, 04

Composite images: 7

**End-to-end accuracy: 0.00% (0/56).**

The denominator includes all ground truth faces, including missed faces.

## Overall results

| Metric | Value |
| --- | ---: |
| Ground Truth faces | 56 |
| Detected faces | 56 |
| Matched detections | 56 |
| Missed faces | 0 |
| Correct identities | 0 |
| Wrong identities | 56 |
| Unknown | 0 |
| False detections | 0 |
| End-to-end accuracy | 0.00% |
| Recognition accuracy | 0.00% |
| Detection precision | 100.00% |
| Detection recall | 100.00% |
| Detection F1 | 100.00% |

## Experimental settings

SCRFD: 1024x1024 input, confidence 0.50, NMS 0.40.

Faces are aligned using five SCRFD landmarks, resized to 112x112 and converted to grayscale.

LBPH radius: 1, neighbors: 8, grid: 8x8.

Identity prediction uses closed-set top-1 LBPH matching. No calibrated Unknown threshold is applied.

Reference images: 3662

Reference identities: 240

Ground truth is evaluated after predictions are generated. Bounding boxes are matched one-to-one using IoU >= 0.40.

## Per-composite results

| Composite | GT | Detected | Missed | Correct | Wrong | Unknown | False detections | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| composite_001_near_08p_template_01.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_002_near_08p_template_01.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_003_near_08p_template_02.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_004_near_08p_template_02.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_005_near_08p_template_03.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_006_near_08p_template_04.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |
| composite_007_near_08p_template_04_test.png | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 0.00% |

## Processing time

- Detection: 3.206 seconds
- Recognition: 2.789 seconds
- Total inference: 5.995 seconds

## Train/test source audit

- Unique test sources: 55
- Gallery photos checked: 3662
- Exact SHA256 overlaps: 0
- Source paths remapped: 56

## Detailed results

- [Per-face results](faces.csv)
- [Per-image results](images.csv)
- [Per-identity results](identities.csv)
- [Raw predictions](predictions.json)
- [Experiment summary](summary.json)

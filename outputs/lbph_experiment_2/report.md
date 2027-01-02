# Test B - SCRFD + LBPH - Experiment 2

Classroom templates: 05, 06

Composite images: 5

**End-to-end accuracy: 5.33% (4/75).**

The denominator includes all ground truth faces, including missed faces.

## Overall results

| Metric | Value |
| --- | ---: |
| Ground Truth faces | 75 |
| Detected faces | 75 |
| Matched detections | 75 |
| Missed faces | 0 |
| Correct identities | 4 |
| Wrong identities | 71 |
| Unknown | 0 |
| False detections | 0 |
| End-to-end accuracy | 5.33% |
| Recognition accuracy | 5.33% |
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
| composite_008_near_15p_template_05.png | 15 | 15 | 0 | 2 | 13 | 0 | 0 | 13.33% |
| composite_009_near_15p_template_05.png | 15 | 15 | 0 | 0 | 15 | 0 | 0 | 0.00% |
| composite_010_near_15p_template_06.png | 15 | 15 | 0 | 1 | 14 | 0 | 0 | 6.67% |
| composite_011_near_15p_template_06.png | 15 | 15 | 0 | 1 | 14 | 0 | 0 | 6.67% |
| composite_012_near_15p_template_06.png | 15 | 15 | 0 | 0 | 15 | 0 | 0 | 0.00% |

## Processing time

- Detection: 2.491 seconds
- Recognition: 3.898 seconds
- Total inference: 6.389 seconds

## Train/test source audit

- Unique test sources: 75
- Gallery photos checked: 3662
- Exact SHA256 overlaps: 0
- Source paths remapped: 75

## Detailed results

- [Per-face results](faces.csv)
- [Per-image results](images.csv)
- [Per-identity results](identities.csv)
- [Raw predictions](predictions.json)
- [Experiment summary](summary.json)

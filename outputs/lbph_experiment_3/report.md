# Test B - SCRFD + LBPH - Experiment 3

Classroom templates: 08, 09

Composite images: 6

**End-to-end accuracy: 4.08% (12/294).**

The denominator includes all ground truth faces, including missed faces.

## Overall results

| Metric | Value |
| --- | ---: |
| Ground Truth faces | 294 |
| Detected faces | 293 |
| Matched detections | 293 |
| Missed faces | 1 |
| Correct identities | 12 |
| Wrong identities | 281 |
| Unknown | 0 |
| False detections | 0 |
| End-to-end accuracy | 4.08% |
| Recognition accuracy | 4.10% |
| Detection precision | 100.00% |
| Detection recall | 99.66% |
| Detection F1 | 99.83% |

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
| classroom_09_composite_02.png | 59 | 58 | 1 | 2 | 56 | 0 | 0 | 3.39% |
| composite_013_far_59p_template_09.png | 59 | 59 | 0 | 1 | 58 | 0 | 0 | 1.69% |
| composite_014_far_59p_template_09.png | 59 | 59 | 0 | 4 | 55 | 0 | 0 | 6.78% |
| composite_015_far_59p_template_09.png | 59 | 59 | 0 | 2 | 57 | 0 | 0 | 3.39% |
| composite_016_near_29p_template_08.png | 29 | 29 | 0 | 3 | 26 | 0 | 0 | 10.34% |
| composite_017_near_29p_template_08.png | 29 | 29 | 0 | 0 | 29 | 0 | 0 | 0.00% |

## Processing time

- Detection: 2.708 seconds
- Recognition: 13.682 seconds
- Total inference: 16.390 seconds

## Train/test source audit

- Unique test sources: 244
- Gallery photos checked: 3662
- Exact SHA256 overlaps: 0
- Source paths remapped: 235

## Detailed results

- [Per-face results](faces.csv)
- [Per-image results](images.csv)
- [Per-identity results](identities.csv)
- [Raw predictions](predictions.json)
- [Experiment summary](summary.json)

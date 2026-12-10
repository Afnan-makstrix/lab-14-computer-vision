# Vision Lab 14 | When two detections overlap

[Launch notebook](https://colab.research.google.com/github/Afnan-makstrix/lab-14-computer-vision/blob/main/Lab14_Ulcer_Detection.ipynb) | [Interactive demo](explore.html)

Adapted from [Muhammad Bilal Butt?s Lab 14](https://github.com/TheBilalButt/Computer-Vision-Labs/tree/main/lab%2014).

## What This Lab Is About

A bright reflection can look like an ulcer, and two nearby ulcers can overlap enough for a detector to discard one. This lab explores both problems with a sliding-window SVM on synthetic images.

## Run in Google Colab

Click **Open in Colab** and select **Runtime → Run all**. The notebook generates its own images and runs on CPU.

In the last cell, leave the separation at **35 pixels** and move the NMS threshold from **0.50** to **0.70**. The dashed pink box becomes solid when both detections survive.

## Detection Pipeline

| Step | Method |
|---|---|
| Generate images | 50 training frames and 24 test frames, seed 81 |
| Extract features | HOG for edges and LBP for texture |
| Detect candidates | Linear SVM with 20 × 20 and 36 × 36 windows |
| Remove duplicates | Greedy non-maximum suppression at IoU 0.40 |

## Results

![Reference boxes, SVM predictions, precision-recall curve and threshold sweep](benchmark.svg)

The detector achieved **0.987 AP at IoU 0.50** across 48 synthetic targets. The angled highlight and smaller spot simulate glare. Repeated layouts make this synthetic test unusually easy. The lower plots show how changing the SVM cutoff affects precision and recall.

Only the classical detector was evaluated. Clinical performance and CNN and transformer comparisons remain unmeasured.

## Assessment Questions

<details><summary>Why can NMS erase a real neighbor?</summary>

NMS compares predictions to each other. Two different targets can have overlapping boxes above the cutoff. DETR uses Hungarian assignment during training to pair each reference with one query. Unmatched queries learn the no-object class. Standard inference reads the predicted set without Hungarian matching or greedy NMS. Crowded targets can still be missed.

</details>

<details><summary>Why use a feature pyramid for tiny targets?</summary>

An image pyramid repeats feature extraction across resized inputs. Work grows with their total pixel count. An FPN shares a backbone and combines deep semantic features with finer spatial maps through lateral connections. Fine maps help localize small boundaries, although detail lost during early downsampling cannot always be recovered.

</details>

<details><summary>How would you balance missed targets and glare alarms?</summary>

On validation data, choose the highest sensitivity that meets a predefined false-alarm budget per frame. Check tiny targets and glare-heavy frames separately. Mine difficult glare negatives and tune focal loss weighting to reduce the influence of easy backgrounds. CIoU penalizes poor overlap, center displacement and aspect mismatch. It improves localization supervision but does not set the alarm threshold. Freeze the cutoff before independent evaluation.

</details>

## Lab Files

- [Colab notebook](Lab14_Ulcer_Detection.ipynb)
- [Python experiment](benchmark.py)
- [Offline NMS simulator](explore.html) — download and open in a browser


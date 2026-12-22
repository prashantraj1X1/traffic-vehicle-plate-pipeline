# Traffic vehicle and plate pipeline: report

Author: Prashant Raj. Repository: https://github.com/prashantraj1X1/traffic-vehicle-plate-pipeline

## 1. Summary

I built a pipeline that detects vehicles with YOLOv8s, tracks them with ByteTrack, reads plates with a plate detector plus OCR, and writes `results.csv`.
It runs end to end on a Colab T4 in about 40 seconds for a 6.9 second clip (about 10 frames per second including plate reading).
On my one labelled clip it over-counts badly: 30 vehicles found against about 12 real ones (24 cars vs about 10, 6 buses vs 2), mainly because the tracker gives one vehicle several IDs.
Plates: 1 of the 2 readable plates was read exactly, and no wrong plate was output; the other 28 vehicles were left empty because their plates were too small to read.
This evaluation is small and rough (one 6.9 second clip, counted by eye), so the numbers show where the pipeline breaks and are not a reliable accuracy estimate.

## 2. Data

- **Evaluation clip:** one 6.9 second clip at 60 fps, from https://www.pexels.com/video/bustling-ankara-city-traffic-in-daylight-34762051/, licence: Pexels License (free to use for personal and commercial purposes, attribution not required) (reuse allowed). It shows a busy street with a bus, a van and several cars, with Turkish plates (for example `06 T 1110`). It contains no motorcycles.
- **Labels:** I counted vehicles by eye from one annotated picture per second. I counted the van as a car. I did not label the exact first-seen time of each vehicle. I read two plates myself: `06T1110` and `06CHA533`.
- **Pretrained models, used as they are, with no training or fine-tuning by me:**
  - YOLOv8s (Ultralytics, trained on COCO). Ultralytics is licensed AGPL-3.0.
  - Licence-plate detector `yolo-v9-t-384-license-plate-end2end` from open-image-models (MIT).
  - Plate OCR `cct-xs-v1-global-model` from fast-plate-ocr (MIT).
- **Assumptions about the hidden video** (from the hiring team's answers): 1 to 2 minutes, 1080p, 25 to 30 fps, fixed roadside camera, daytime, mostly Indian plates. My clip does not match this: it is 6.9 seconds, 60 fps, and has non-Indian plates.
- No private footage was recorded, and no readable plates are included in the repository.

## 3. Approach

1. **Detect** cars, motorcycles, buses and trucks with YOLOv8s. I chose a pretrained model because there was no time to train, and it is fast on a T4. `agnostic_nms` is on, so one object gets one box even if two classes overlap.
2. **Track** with ByteTrack so a vehicle is counted once, and can survive being briefly hidden behind another vehicle.
3. **Summarise** each track: the class is the one with the highest total confidence over all frames (so a few wrong frames do not change it), and `first_seen_seconds` is the first frame divided by fps. Tracks seen in fewer than 3 frames are dropped.
4. **Read plates** only on vehicles at least 110 pixels tall, every 3rd frame, at most 8 reads per vehicle, to save time. A plate detector finds the plate, and OCR reads it. Tall (two-line) crops are cut in half and placed side by side before OCR.
5. **Vote** the plate text over all reads. Output is uppercase letters and digits only. The winning text must be at least 6 characters, be read the same way at least twice, and have average confidence of at least 0.60. Otherwise the field is empty, because empty is better than a wrong plate. One plate string can belong to only one vehicle.

I fixed two problems after the first run on my clip: the same plate was assigned to several different vehicles, and one object was counted under two classes. The fixes were step 5's ownership rule and `agnostic_nms`.

## 4. Results

| What you measured       | Result                                                    | How many items    | On which data |
| ----------------------- | --------------------------------------------------------- | ----------------- | ------------- |
| Car count               | 24 predicted vs about 10 counted by eye (error about +14) | about 10 cars     | 1 clip, 6.9 s |
| Bus count               | 6 predicted vs 2 counted (error +4)                       | 2 buses           | same clip     |
| Truck count             | 0 predicted vs 0 counted                                  | 0 trucks          | same clip     |
| Motorcycle count        | 0 predicted vs 0 counted                                  | 0 motorcycles     | same clip     |
| Plate exact match       | 1 of 2 (50%)                                              | 2 readable plates | same clip     |
| Plates output but wrong | 0 of 1 output                                             | 1 plate output    | same clip     |
| Runtime on T4           | about 40 s for 416 frames (about 10 frames per second)    | 1 run             | same clip     |

Counts by eye are approximate (I judged 8 to 10 cars plus the van). Even with that uncertainty, the pipeline reports about 2.4 times too many cars and 3 times too many buses.
At a speed of 10 frames per second, a 2 minute video at 30 fps (3600 frames) would take about 6 minutes, plus install and weight download, which fits in the 20 minute limit. I have not measured this on a long video.

## 5. Where it fails

1. **One vehicle, many IDs (the main error).** The tracker made at least 28 IDs in 7 seconds for about 12 real vehicles. For example, the same car appeared as ID 19 and again as ID 28, and another car as ID 22. Likely causes: small, distant cars with weak detections that flicker on and off, vehicles hidden behind the large bus. Each new ID becomes an extra row in `results.csv`.
2. **Class flicker for the van.** The van was labelled bus in one second, truck in the next, and car at other times. COCO has no "van" class, so its confidence stays low (about 0.44 on one frame). Class voting reduces this but does not remove it.
3. **Plates are readable on only the nearest vehicles.** Distant cars are too small for the plate detector, which is expected from the brief. The van's plate `06CHA533` was read as `06CHA535` (one wrong character) in an earlier version of the pipeline, and in the final version it was left empty because of the stricter voting rule.
4. **Not tested:** Indian plate formats, two-line motorcycle plates, motorcycles in general (none in my clip), night, rain, and a fixed roadside camera at the specified height.

## 6. What I cut or did not finish

- No training or fine-tuning. All models are pretrained.
- Only one short clip, labelled by eye. No per-vehicle first-seen timing check, no pooled evaluation over several clips, no character-level plate score beyond the 2 plates.
- No tuning of tracker settings or of the minimum track length to reduce ID switches, which is the first thing I would do next.
- No comparison of different OCR models.
- No handling of vehicles that leave and re-enter beyond treating each as a new vehicle, which matches the brief.
- I did not test the pipeline on a clip that looks like the hidden video (Indian roads, 1080p, roadside).

## 7. How to reproduce

Follow `setup.md` in the repository: clone, `pip install -r requirements.txt`, then `python run.py /content/video.mp4 --out outputs/results.csv` in a fresh Colab with a T4 GPU. The unit tests run with `python -m pytest -q` (20 tests). `evaluate.py` compares a results file with a labelled CSV. My evaluation was by hand-counting, so the headline numbers above are from my own count and the pipeline's output, not from `evaluate.py`.

## Tools and AI assistance

I used Claude (Anthropic) for planning, explaining the concepts, reviewing code and writing most of the code for the plate-reading module, the tracking aggregation, the evaluation script and the documents. I ran the pipeline in Colab, checked its output against the video myself, and counted the vehicles and read the plates by hand. Models and libraries: Ultralytics YOLOv8 and ByteTrack, open-image-models, fast-plate-ocr, OpenCV, ONNX Runtime, pytest.

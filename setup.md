# Setup and run

Tested target: Google Colab, free T4 GPU, no Google Drive, no keys.

## 1. Open Colab

Runtime > Change runtime type > T4 GPU.

## 2. Install (about 1-2 minutes)

```
!git clone https://github.com/prashantraj1X1/traffic-vehicle-plate-pipeline.git
%cd traffic-vehicle-plate-pipeline
!pip install -q -r requirements.txt
```

## 3. Put the video in place

Upload it in the Colab Files pane as `/content/video.mp4`, or download it:

```
!wget -q "https://www.pexels.com/video/bustling-ankara-city-traffic-in-daylight-34762051/" -O /content/video.mp4
```

## 4. Run the pipeline

```
!python run.py /content/video.mp4 --out outputs/results.csv
```

Model weights (YOLOv8s, plate detector, plate OCR) download automatically on first run.

## 5. Output

`outputs/results.csv` (inside the repo folder), one row per unique vehicle:

| column               | meaning                                              |
| -------------------- | ---------------------------------------------------- |
| `vehicle_class`      | car, motorcycle, bus or truck                        |
| `plate_text`         | uppercase letters and digits only, empty if not read |
| `first_seen_seconds` | seconds from the start of the video                  |

## 6. Tests and evaluation (optional)

```
!python -m pytest -q
!python evaluate.py --pred outputs/results.csv --gt data/labels/clip1.csv
```

(`data/` is not committed. See README for the label format and the evaluation clips link.)

## Notes

- Expected runtime on a T4 for a 1-2 minute 1080p video: about 3 minutes including install.
- Options: `--no-plates` skips plate reading; `--imgsz 640` is faster; `--conf 0.3` is the detection threshold.
- Package versions are pinned in `requirements.txt`.

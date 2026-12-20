# traffic-vehicle-plate-pipeline
Pipeline that counts vehicles per class (car, motorcycle, bus, truck) and reads number plates from traffic video. YOLO + ByteTrack + plate OCR.


# Traffic Vehicle and Plate Pipeline

Takes a traffic video and outputs:
- the number of vehicles per class (car, motorcycle, bus, truck)
- the number-plate text of each vehicle it can read

Output: `results.csv` with columns `vehicle_class`, `plate_text`, `first_seen_seconds` (one row per unique vehicle).

## How it works
1. Detect vehicles in each frame (YOLO).
2. Track each vehicle across frames so it is counted once (ByteTrack).
3. Find and read the plate, voting across frames (plate detector + OCR).
4. Write one row per vehicle to `results.csv`.

## Run it
See [setup.md](setup.md).

## Tests
`python -m pytest`

## Status
Work in progress.

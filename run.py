import argparse

from trafficpipe.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Count vehicles and read plates in a traffic video.")
    ap.add_argument("video", help="path to input video")
    ap.add_argument("--out", default="outputs/results.csv", help="where to write results.csv")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--no-plates", action="store_true", help="skip plate reading")
    args = ap.parse_args()
    run(args.video, args.out, args.weights, args.conf, args.imgsz, read_plates=not args.no_plates)

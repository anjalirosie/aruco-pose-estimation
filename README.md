# aruco-pose-estimation

Those square QR-code-looking stickers in robotics labs let a camera figure out exactly where it is in the room. This project teaches a camera to do that and checks how accurate it is.

**Technical side:** Camera calibration, ArUco marker detection, and working out where the camera is from markers on a wall. I didn't have a way to know the true camera position with a real camera, so I wrote a small renderer (with lens distortion, blur and noise). That way I know the exact ground truth and can measure the error.

![localization](media/localization.gif)

![calibration views](media/calibration.png)

## Results

Calibration from 15 chessboard views: fx/fy came out as 799.7/799.9 (true value 800), cx/cy as 479.9/359.9 (true 480/360), and reprojection error was 0.10 px.

Camera localization using 6 wall markers over 40 frames: 2.7 mm average position error (max 6.4 mm) and 0.07° rotation error.

Single 15 cm marker, error vs distance:

| distance | full pipeline | no distortion correction | no subpixel corners |
|---|---|---|---|
| 0.5 m | 0.7 mm | 6.9 mm | 1.3 mm |
| 1 m | 2.0 mm | 10.1 mm | 6.2 mm |
| 2 m | 11 mm | 21 mm | 24 mm |
| 3 m | 39 mm | 62 mm | 62 mm |
| 4 m | 128 mm | 156 mm | 157 mm |

Things I learned from this: correcting for distortion matters a lot up close, subpixel corner refinement helps at mid range, the error grows really fast with distance, and using several markers together is way more accurate than one.

## Files

- `vision/camera.py`: pinhole + distortion model
- `vision/render.py`: the synthetic renderer
- `vision/calibrate.py`: chessboard calibration
- `vision/markers.py`: detection, per-marker pose (IPPE_SQUARE), camera pose from all markers (SQPnP + LM refinement)
- `experiments.py`: prints the tables above
- `demo.py`: makes the images

## Running it

```
pip install -r requirements.txt
python -m pytest
python experiments.py
python demo.py
```

## Limitations

The rendered images are cleaner than real ones (no lighting changes, motion blur or occlusion). Next I want to try it with a real webcam and printed markers, and combine it with odometry in a Kalman filter.

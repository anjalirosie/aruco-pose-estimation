# Camera Calibration and ArUco Marker Localization

How accurately can a robot work out where it is from a camera and a few printed square
tags? This project calibrates a camera, detects ArUco markers, estimates their 6-DOF
poses, and localizes the camera from a wall of known markers. It **measures** every step
against exact ground truth, using a small synthetic renderer with a realistic distorted
lens. No camera or printed markers are needed.

![Localization demo](media/localization.gif)

*Left: the camera's view with detected markers and their estimated 3D axes. Right: the
camera's true path (black) and the path estimated from the markers alone (red dashes).*

![Calibration views](media/calibration.png)

## Results

**Calibration** (15 chessboard views, Zhang's method):

| Parameter | True | Estimated |
|---|---|---|
| fx, fy (px) | 800, 800 | 799.7, 799.9 |
| cx, cy (px) | 480, 360 | 479.9, 359.9 |
| k1 (radial distortion) | −0.180 | −0.182 |
| Reprojection RMS | | 0.10 px |

**Camera localization from 6 wall markers** (40 frames, 1.8 to 2.3 m away): mean position
error **2.7 mm** (max 6.4 mm), mean rotation error **0.07°**.

**Single-marker pose error vs distance** (15 cm marker, median of 12 random views), with an
ablation of two common shortcuts:

| Distance | Full pipeline | Without the distortion model | Without sub-pixel corners |
|---|---|---|---|
| 0.5 m | **0.7 mm** | 6.9 mm | 1.3 mm |
| 1.0 m | **2.0 mm** | 10.1 mm | 6.2 mm |
| 2.0 m | **11 mm** | 21 mm | 24 mm |
| 3.0 m | **39 mm** | 62 mm | 62 mm |
| 4.0 m | **128 mm** | 156 mm | 157 mm |

**Takeaways:**
1. Calibrating lens distortion matters most up close, where skipping it is about 10x worse.
2. Sub-pixel corner refinement roughly halves the error at mid range.
3. Error grows much faster than distance, because a far marker covers few pixels and depth
   is inferred from its apparent size. A single small marker is fine for docking but not
   for room-scale localization.
4. Using all six markers together gives 2.7 mm at 2 m, versus 11 mm from one marker. More
   points spread over a wider area constrain the pose far better.

## What's inside

| File | What it does |
|---|---|
| `vision/camera.py` | Pinhole and distortion camera model (OpenCV conventions), `look_at` camera poses |
| `vision/render.py` | Synthetic renderer: perspective-warps marker and chessboard textures, applies real lens distortion via an inverse map, adds blur and noise |
| `vision/calibrate.py` | Chessboard detection, sub-pixel refinement, `calibrateCamera` |
| `vision/markers.py` | ArUco detection, per-marker pose (IPPE_SQUARE), camera localization from a marker map (SQPnP + Levenberg–Marquardt refinement) |
| `vision/scenes.py` | Marker wall, single-marker scene, camera path |
| `experiments.py` | Calibration accuracy and the distance and ablation table |
| `demo.py` | Writes `media/` |
| `tests/` | 7 tests: geometry conventions, calibration accuracy, pose and localization accuracy, the distortion ablation, empty images |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python experiments.py      # prints the tables above
python demo.py             # regenerates media/
```

To use a real webcam, print a chessboard and a few markers from `DICT_4X4_50`. Calibrate
with `calibrate_from_images` on about 15 photos, then pass the result to `MarkerLocalizer`.

## Design choices

- **Synthetic data with exact ground truth.** With a real camera you can't easily know the
  true pose to a millimetre, so you can't measure error. Rendering the scenes myself means
  every number in the tables is a real measured error. The renderer includes the things
  that make real images hard: lens distortion, blur, sensor noise and perspective.
- **Distortion applied as an inverse map.** For each output pixel,
  `cv2.undistortPoints` finds where it came from in an ideal pinhole image, and
  `cv2.remap` samples there. That's the same model calibration estimates, so the test is
  fair but not trivial.
- **k3 fixed during calibration.** With mild distortion, k3 is poorly observable and just
  trades off against k2. Freezing it gave stable estimates, which is the classic bias and
  variance trade-off in model fitting.
- **The right PnP solver for each job.** `IPPE_SQUARE` is exact and fast for the 4 corners
  of a single square. For many markers, `SQPNP` gives the global optimum, then
  `solvePnPRefineLM` polishes it by minimising reprojection error.
- **Report the reprojection error.** It's available at runtime without ground truth, so a
  robot can use it to reject bad pose estimates.
- **Ablation, not just a headline number.** Turning features off one at a time shows *which*
  parts of the pipeline matter, and by how much.

## Limitations and next steps

- The renderer has no lighting variation, motion blur or occlusion, so real images will be
  harder. The next step is to try it on a webcam and compare.
- Markers are coplanar (one wall). Markers on two walls would constrain the pose better.
- Fuse marker poses with wheel odometry in a Kalman filter, combining this with my
  [localization project](https://github.com/anjalirosie/robot-localization).
- Publish the pose as a ROS 2 `geometry_msgs/PoseStamped` and TF.

## License

MIT

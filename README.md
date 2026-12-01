<div align="center">

# FaceImage · Meme Cam

### Make a face at your webcam and get the meme that matches it, live.

## Your expression and your hand gesture pick the meme, in real time.

**Bring your own memes. No training data. Runs locally in Python.**

Face blendshapes · hand-gesture recognition · one-key training mode · runs from VS Code

<img src="docs/media/demo-hands-up.png" width="100%" alt="Meme Cam window: camera view on the left with both hand skeletons and the label 'gesto: manos_arriba', the matching hands-up meme on the right at 90%, and the meme gallery with live scores along the bottom">

<sub>The hands-up meme used as the camera input: both open hands are read as the <code>manos_arriba</code> (hands up) gesture and the matching meme wins with 90%. The bar at the bottom shows the live score of every meme.</sub>

<br>

| **52** | **21 × 2** | **7** | **9 / 10** | **5 / 5** |
|:---:|:---:|:---:|:---:|:---:|
| facial blendshapes compared every frame | hand landmarks tracked (up to two hands) | hand gestures recognised | sample memes whose gesture is detected automatically | gesture memes matched to themselves (88 to 98%) |

[How it works](#how-it-works) · [Gestures](#gestures) · [Controls](#controls) · [Add your own memes](#add-your-own-memes) · [Tech stack](#tech-stack) · [Run it locally](#run-it-locally) · [Author](#author)

</div>

---

## The idea

Reaction memes are all about one specific face and one specific gesture. **Meme Cam turns your webcam into a meme remote:** pull a face, raise a hand, and the program shows the meme from your own folder that looks the most like you right now.

You choose the memes. Drop any images into `memes/`, and the program reads the face and the hand gesture in each one. No dataset, no model training: just your pictures.

## How it works

1. **Read the face.** MediaPipe Face Landmarker turns every webcam frame into 52 blendshape scores (jaw open, smile, brow raise, squint, pucker...).
2. **Read the hands.** MediaPipe Hand Landmarker tracks 21 points per hand. Simple geometric rules turn them into a named gesture: which fingers are extended, how wide the palm looks (facing the camera or side-on), which way the hand points, where it is relative to the face, and whether the two hands touch.
3. **Read the memes.** The same two models run once on every image in `memes/`. Each meme gets a face vector and a gesture, saved in `gestos.json` so you can fix any mistake by hand.
4. **Score every meme.** The gesture decides: if you make the meme's gesture, that meme starts at 50% and the face adds the rest. If the meme needs a gesture you are not making, its score drops. Memes without hands are matched on the face alone.
5. **Make the face comparison fair.** Faces are compared symmetrically (left and right averaged), so mirroring and small head turns do not matter. Gaze direction is ignored, and head-angle-sensitive shapes count less. If you calibrate your neutral face, it is subtracted first, so glasses or a resting squint do not count as an expression.
6. **Stay stable.** The face is smoothed between frames, the gesture is a majority vote over the last 8 frames, and a new meme has to win for 5 frames in a row before it replaces the current one.

### Training mode

Matching your face against a stranger's photo is always approximate. Press **T** and the program walks you through every meme: it shows the meme with "IMITA ESTO" (copy this), counts down, and records your own version of the face. From then on each meme is matched against **you**, which is far more precise.

<p>
<img src="docs/media/demo-timeout.png" width="49%" alt="The timeout meme used as input: one horizontal hand in front of the chest is read as the 'tiempo' gesture and the timeout meme is shown">
<img src="docs/media/demo-peace.png" width="49%" alt="The grimace meme used as input: index and middle finger up are read as the 'paz' gesture and the grimace meme is shown at 97%">
</p>

## Gestures

| Gesture | How to make it | Sample meme |
|---|---|---|
| `rezar` (pray) | Hands pressed together in front of the mouth or chest | any praying meme |
| `stop` | One open hand facing the camera | `mano_stop.jpg` |
| `tiempo` (timeout) | A T with both hands, or one horizontal hand in front of the chest | `tiempo_fuera.jpg` |
| `manos_arriba` (hands up) | Both hands open at face height, far apart | `grito_manos_arriba.jpg` |
| `encogerse` (shrug) | Open hands low and out to the sides | `sonrisa_encogido.jpg` |
| `paz` (peace) | Index and middle finger up, the rest folded | `mueca_dientes.jpg` |
| `ninguno` (none) | No hands: the face decides alone | `cara_asco.jpg`, `mirada_fija.jpg`, ... |

The gesture the program sees is always shown in yellow at the top right of your camera view.

## Controls

The interface is in Spanish. With the window focused:

| Key | Action |
|---|---|
| **T** | Training mode: neutral face first, then copy every meme in turn |
| **N** | Calibrate your neutral face (no meme shows when you are not doing anything) |
| **TAB** / **C** | Select a meme / record your own face and gesture for it |
| **H** | Turn gesture recognition on or off |
| **+** / **-** | Raise or lower the minimum similarity (35% by default) |
| **R** | Reload `memes/` and `gestos.json` |
| **Q** / **ESC** | Quit |

## Add your own memes

1. Put `.png`, `.jpg`, `.webp` or `.bmp` images in `memes/` and press **R**.
2. Each new meme gets its gesture detected automatically and written to `gestos.json`. If it is wrong, edit the value (`rezar`, `stop`, `tiempo`, `manos_arriba`, `encogerse`, `paz` or `ninguno`) and press **R**.
3. Images with no detectable face (cartoons, animals) still work: select them with **TAB** and press **C** to record your own version.

Your recorded faces and settings live in `referencias.json`, which stays on your machine and is not committed.

## Tech stack

- **Language:** Python 3.12
- **Vision:** MediaPipe Tasks (Face Landmarker with blendshapes, Hand Landmarker), downloaded automatically on first run
- **Video and UI:** OpenCV window with the camera, the meme and a live score gallery
- **Matching:** NumPy: weighted, symmetric blendshape distance plus rule-based gesture classification
- **Editor:** VS Code launch configuration included (press F5)

## Run it locally

You need Python 3.12 and a webcam.

```sh
git clone https://github.com/santiagoalvarezv/FaceImage.git
cd FaceImage
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python memecam.py
```

In VS Code, open the folder, open `memecam.py` and press **F5**.

- More than one camera? Pick another one with `python memecam.py 1`.
- Black image? Open the webcam's privacy shutter, close other apps using the camera (Teams, Discord, OBS), and check *Settings > Privacy > Camera > Let desktop apps access your camera*.

## Author

Built by **Santiago Alvarez**.

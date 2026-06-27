# 🪄 Invisibility Cloak — Real-Time Computer Vision Project

Turn yourself invisible on webcam, Harry Potter style — and toggle it on/off
just by showing an open palm to the camera. No remote, no keyboard needed
to activate it.

Built with **OpenCV** (camera + drawing), **MediaPipe** (AI body
segmentation + hand tracking), and **NumPy** (fast pixel blending).

---

## 1. What this project actually does

1. Opens your webcam.
2. Asks you to step out of frame for 3 seconds and remembers that empty
   background image.
3. From then on, every frame: an AI model decides which pixels are "you"
   and which are "background".
4. If invisibility is ON, your pixels get replaced with the remembered
   background → you vanish.
5. A second AI model watches your hand. Hold up an **open palm** for about
   half a second to toggle invisibility ON/OFF.
6. FPS (frames per second) is shown on screen.
7. Press **Q** to quit.

No prior Python or AI experience required to run it — just follow the
steps below exactly, in order.

---

## 2. What you need to install first

You need **three things** on your computer before this project will run:

| # | What | Why |
|---|------|-----|
| 1 | Python (3.10, 3.11, or 3.12) | The language this project is written in |
| 2 | pip | Comes bundled with Python — installs the libraries we need |
| 3 | A webcam | Built-in laptop camera or USB webcam both work |

> ⚠️ **Important:** MediaPipe (the AI library) currently supports Python
> versions **3.9 through 3.12**. If you install Python 3.13 or newer, the
> install step later may fail. Python 3.11 is the safest pick if you're
> installing fresh.

### 2.1 Installing Python

**Windows:**
1. Go to [python.org/downloads](https://www.python.org/downloads/)
2. Download **Python 3.11.x** (not the very newest version).
3. Run the installer. **Very important:** on the first install screen,
   check the box that says **"Add python.exe to PATH"** before clicking
   Install. This step trips up almost everyone — don't skip it.
4. After installing, open **Command Prompt** (search "cmd" in the Start
   Menu) and type:
   ```
   python --version
   ```
   You should see something like `Python 3.11.x`. If you instead see an
   error like "python is not recognized," the PATH checkbox above wasn't
   ticked — reinstall and make sure to check it.

**macOS:**
1. Go to [python.org/downloads](https://www.python.org/downloads/) and
   download the macOS installer for Python 3.11.x, or if you have
   [Homebrew](https://brew.sh), run:
   ```
   brew install python@3.11
   ```
2. Open **Terminal** and check it worked:
   ```
   python3 --version
   ```

**Linux:**
Most distributions already have Python 3. Check with:
```
python3 --version
```
If it's older than 3.9 or newer than 3.12, install 3.11 via your package
manager (e.g. `sudo apt install python3.11` on Ubuntu/Debian).

---

## 3. Getting the project files onto your computer

You should have a folder called `invisibility-cloak` containing:

```
invisibility-cloak/
├── main.py              <- the program itself
├── requirements.txt     <- list of libraries to install
├── README.md            <- this file
└── models/              <- AI model files get downloaded here automatically
```

Put this folder somewhere easy to find, for example:
- Windows: `C:\Users\YourName\Desktop\invisibility-cloak`
- macOS/Linux: `~/Desktop/invisibility-cloak`

---

## 4. Opening a terminal in the project folder

You need a command-line window pointed *at* the `invisibility-cloak`
folder before any command will work.

**Windows:**
1. Open the `invisibility-cloak` folder in File Explorer.
2. Click on the address bar at the top (where the folder path is shown),
   type `cmd`, and press Enter. A black terminal window opens already
   inside that folder.

**macOS:**
1. Open Finder, navigate to the `invisibility-cloak` folder.
2. Right-click the folder → "New Terminal at Folder" (or open Terminal
   and type `cd ` followed by dragging the folder into the window, then
   press Enter).

**Linux:**
Right-click inside the folder in your file manager → "Open Terminal Here"
(exact wording varies by distro).

From here on, every command below is typed into that terminal window.

---

## 5. (Strongly recommended) Create a virtual environment

A "virtual environment" is just an isolated box for this project's
libraries, so they don't clash with anything else Python-related on your
computer. You don't *have* to do this, but skipping it is the #1 cause of
confusing errors for beginners, so please don't skip it.

**Windows (cmd):**
```
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```
python3 -m venv venv
source venv/bin/activate
```

After running the activate command, you should see `(venv)` appear at the
start of your terminal line. That means it worked. You'll need to run the
"activate" line again every time you open a new terminal to work on this
project (the `python -m venv venv` line is only needed once, ever).

---

## 6. Installing the required libraries

With your virtual environment active (you see `(venv)` in the prompt),
run:

```
pip install -r requirements.txt
```

This reads `requirements.txt` and installs OpenCV, NumPy, and MediaPipe
automatically. It can take a couple of minutes — that's normal, MediaPipe
is a fairly large library.

If you see a wall of text scroll by ending in something like
`Successfully installed mediapipe-... numpy-... opencv-python-...`, you're
done with this step.

### If `pip install` fails

- **"pip is not recognized"** → Python wasn't added to PATH. Reinstall
  Python and tick the PATH checkbox (Windows), or use `pip3` instead of
  `pip` (macOS/Linux).
- **MediaPipe fails to find a matching version** → Your Python version is
  too new (3.13+) or too old (<3.9). Install Python 3.11 as described in
  step 2 and recreate the virtual environment with that version.

---

## 7. Running the project

Still in the same terminal, with `(venv)` showing, run:

```
python main.py
```

(On macOS/Linux you may need `python3 main.py` instead.)

### What happens when you run it:

1. **First run only:** it downloads two small AI model files into a new
   `models/` folder. You'll see messages like
   `[setup] Downloading Selfie Segmentation model...`. This needs an
   internet connection once — after that, it works fully offline.
2. A countdown (`3... 2... 1...`) — **step out of the camera's view**
   during this countdown so it can learn what the empty background looks
   like.
3. A window pops up showing your live camera feed with FPS and a status
   label in the corner.
4. **Hold up an open palm** (all fingers spread out, facing the camera)
   for about half a second — the cloak will activate and your body will
   be replaced by the background. Show the open palm again to turn it
   back off.
5. Press **Q** on your keyboard (with the video window focused) to close
   the program.

### Tips for it working well

- Use it in a room with **steady, even lighting** — segmentation gets
  confused if the lighting changes drastically after you capture the
  background (e.g. someone turns a light on/off).
- Keep the camera **still** — if it moves after the background is
  captured, the background image won't line up anymore and the effect
  will look broken.
- Stay roughly **0.5–2 meters** from the camera — this is the distance
  range the underlying AI model was trained for.
- If gestures aren't being detected, make sure your **whole hand** is
  visible in frame and reasonably well-lit.

---

## 8. Stopping and restarting later

To run it again later:
1. Open a terminal in the project folder (step 4).
2. Activate the virtual environment again:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`
3. Run `python main.py` (or `python3 main.py`).

You only need to repeat the `pip install -r requirements.txt` step if you
delete the `venv` folder or move the project somewhere new.

---

## 9. Project structure explained

```
invisibility-cloak/
│
├── main.py             All the code: webcam capture, AI segmentation,
│                        hand-gesture detection, mask smoothing, and the
│                        final on-screen blending — organized into a single
│                        InvisibilityCloakApp class with clearly commented
│                        methods.
│
├── requirements.txt    The exact Python libraries this project depends on,
│                        so anyone (including future-you) can recreate the
│                        environment with one command.
│
├── README.md           This guide.
│
└── models/             Created automatically on first run. Holds the two
    │                    downloaded AI model files:
    ├── selfie_segmenter.tflite   (figures out person vs. background)
    └── hand_landmarker.task      (tracks hand/finger positions)
```

---

## 10. How the computer vision actually works (short version)

- **Background capture:** the very first clean frame is saved in memory
  as a NumPy array — just a grid of pixel color values.
- **Segmentation:** each frame is fed into Google's Selfie Segmentation
  neural network, which outputs a "confidence mask" — a grayscale image
  the same size as your video, where each pixel's brightness says how
  confident the model is that *that* pixel is a person (1.0) vs.
  background (0.0).
- **Smoothing:** because that mask can flicker frame to frame, we blend
  each new mask with a running average of recent masks (an exponential
  moving average) and clean it up with morphological filtering, so the
  outline of "you" stays stable instead of jittering.
- **Blending:** NumPy lets us do `final_pixel = frame * (1 - mask) +
  background * mask` for the *entire image at once* using vectorized
  array math, instead of slow pixel-by-pixel loops — this is what makes
  the whole pipeline fast enough to run live.
- **Gesture detection:** MediaPipe's Hand Landmarker returns 21 (x, y, z)
  points per detected hand (fingertips, knuckles, wrist). We check
  whether each fingertip is farther from the wrist than its base
  knuckle — if four fingers all pass that test, we call it an "open
  palm" and toggle the cloak.

---

## 11. Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| Black window / no camera feed | Wrong camera index. Open `main.py`, find `CAMERA_INDEX = 0` near the top, try changing it to `1`. |
| "Could not open webcam" | Another app (Zoom, Teams, etc.) might be using the camera — close it and retry. |
| Very low FPS / laggy | Close other heavy apps; try a lower-resolution webcam setting; make sure you're not running other GPU/CPU-heavy programs at the same time. |
| Cloak effect looks "jumpy" at the edges | Improve lighting, avoid backlighting, and don't move the camera after the background is captured. |
| Gesture doesn't register | Make sure your whole hand and all fingers are clearly visible and well-lit; hold the open palm steady for about a second. |
| `ModuleNotFoundError: No module named 'cv2'` (or similar) | Your virtual environment isn't active, or `pip install -r requirements.txt` didn't complete. Re-activate the venv and re-run the install command. |

---

## 12. Ideas for extending this project (optional, for your portfolio)

- Add a second gesture (e.g. fist) to take a screenshot of the invisible effect.
- Let the user press a key to re-capture the background without restarting.
- Swap the plain background-replacement for a fun virtual background image
  instead of just "the room behind you."
- Add a small on-screen hand-landmark skeleton overlay for visual feedback
  before the gesture triggers.

Enjoy — and good luck with your portfolio! 🎓

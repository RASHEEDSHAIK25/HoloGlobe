
# 🌍 HoloGlobe AI

### Real-Time Gesture-Controlled 3D Earth Visualization Using Computer Vision

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-orange)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-blue?logo=numpy)
![Tests](https://img.shields.io/badge/Tests-62%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Overview

HoloGlobe AI is a real-time, touchless human-computer
interaction system that allows users to create and
manipulate an interactive 3D Earth using natural hand
gestures captured through a standard webcam.

The application combines computer vision, hand landmark
tracking, geometric gesture recognition, mathematical
3D rendering, and inertia-based motion physics to deliver
an interactive augmented-reality-style experience.

No specialized sensors, VR headsets, or external
motion controllers are required.

## ✨ Key Features

- Real-time two-hand tracking using MediaPipe.
- Landmark-based gesture recognition.
- Gesture-controlled Earth creation.
- Single-hand movement and positioning.
- Two-hand dynamic scaling.
- Index-finger-controlled 3D rotation.
- V-sign-based inertial spinning.
- Two-hand catching to stop rotation.
- Friction-based rotational deceleration.
- Adaptive rendering resolution.
- Precomputed sphere geometry and rendering cache.
- Professional lightweight heads-up display (HUD).
- Real-time FPS and Earth telemetry.
- Modular and maintainable Python architecture.
- 62 passing automated regression tests.

## 🎥 Project Demonstration

A demonstration video showcasing all six gesture
interactions will be added here.

## 🖐️ Gesture Controls

| Gesture | Action |
|---|---|
| Two pinches together, then apart | Create Earth |
| Single-hand pinch and drag | Move Earth |
| Two-hand pinch and spread | Scale Earth |
| Index finger pointing and movement | Rotate Earth |
| V sign near Earth | Activate inertial spinning |
| Two open palms beside Earth | Catch and stop Earth |

## ⌨️ Keyboard Controls

| Key | Action |
|---|---|
| Q | Quit application |
| R | Reset application |
| H | Toggle hand landmark visualization |
| Space | Toggle automatic rotation |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[OpenCV Frame Processing]
    B --> C[MediaPipe Hand Landmark Tracking]
    C --> D[Gesture Recognition]
    D --> E[Interaction Controllers]
    E --> F[Earth Creation]
    E --> G[Movement]
    E --> H[Scaling]
    E --> I[Rotation]
    E --> J[Inertia Physics]
    E --> K[Two-Hand Catching]
    F --> L[Globe State and Transformations]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M[Adaptive 3D Globe Renderer]
    M --> N[Professional HUD]
    N --> O[Real-Time Visual Output]
```

## 🧠 Technical Implementation

### 1. Hand Landmark Tracking

MediaPipe detects up to two hands and extracts
21 landmarks per detected hand.

Landmark coordinates are used to identify hand
positions, finger configurations, and spatial
relationships.

### 2. Gesture Recognition

Geometric rules based on landmark distances,
finger angles, and normalized pinch ratios
are used to recognize hand gestures.

Pinch hysteresis helps reduce rapid switching
between pinch and release states.

### 3. Earth Creation and Transformation

A state-based controller manages the Earth
creation lifecycle:

IDLE → ARMED → CREATING → ACTIVE

Dedicated controllers manage translation,
scaling, and rotation while coordinating
interaction priorities.

### 4. Mathematical 3D Rendering

The Earth renderer uses:

- Spherical geometry.
- Equirectangular texture mapping.
- Rotation transformations.
- Longitude and latitude calculations.
- Directional lighting.
- Atmospheric rim shading.
- Alpha blending with webcam frames.

The sphere is rendered using NumPy and OpenCV
without requiring a dedicated 3D game engine.

### 5. Inertia Physics

The spinning mechanism simulates rotational
inertia using angular velocity and exponential
friction-based damping.

Angular velocity decreases over time according to:

ω(t) = ω₀ × fᵗ

Where:

- ω(t) is the current angular velocity.
- ω₀ is the initial angular velocity.
- f is the friction factor.
- t is elapsed simulation time.

Rotation stops when angular velocity falls
below the configured minimum threshold or
when a valid catching gesture is detected.

### 6. Interaction Conflict Management

Interaction priorities prevent competing
gestures from simultaneously controlling
the Earth.

Movement, scaling, manual rotation, spinning,
and catching are coordinated to maintain
consistent application behavior.

### 7. Rendering Optimization

Performance improvements include:

- Adaptive internal rendering resolution.
- Precomputed spherical geometry.
- Cached rendered globe images.
- Vectorized NumPy calculations.
- Region-of-interest image compositing.
- Lightweight OpenCV HUD rendering.

These optimizations reduce unnecessary
per-frame computation.

## 📊 Performance Benchmark

The original implementation was compared
against the final optimized application.

| Scenario | Original FPS | Final FPS | Improvement |
|---|---:|---:|---:|
| Idle | 20 | 25 | 25% |
| Earth visible | 10 | 15 | 50% |
| Moving Earth | 10 | 15 | 50% |

### Test Environment

- Processor: Intel Core i5-12450HX
- Graphics: NVIDIA GeForce RTX 2050 (4 GB)
- RAM: 12 GB
- Python: 3.10
- Requested webcam resolution: 1280 × 720

The results represent approximate observed
FPS during local webcam testing.

Performance may vary depending on hardware,
camera configuration, lighting, and workload.

The presence of a dedicated GPU does not imply
that GPU acceleration was used.

## 🧪 Testing and Validation

The project includes automated regression
tests for its rotation, inertia, and catching
controllers.

| Test Module | Tests | Result |
|---|---:|---|
| Rotation | 16 | Passed |
| Inertia | 23 | Passed |
| Catching | 23 | Passed |
| **Total** | **62** | **Passed** |

Additional manual webcam testing verified:

- All six gesture interactions.
- Gesture conflict management.
- Inertial deceleration.
- Two-hand catching.
- Reset and recreation.
- Keyboard controls.
- Professional HUD functionality.
- Application stability.

All 62 automated tests passed in the final
local regression test run.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| OpenCV | Webcam processing and visualization |
| MediaPipe | Hand detection and landmark tracking |
| NumPy | Vectorized mathematics and rendering |
| Mathematics | Geometry and transformations |
| unittest | Automated regression testing |
| Git | Version control |

## 📂 Project Structure

```text
HoloGlobe-AI/
│
├── assets/
│   ├── earth.jpg
│   └── hand_landmarker.task
│
├── core/
│   ├── hand_tracking.py
│   ├── gesture_recognition.py
│   ├── globe_renderer.py
│   ├── transformations.py
│   ├── movement_controller.py
│   ├── scaling_controller.py
│   ├── rotation_controller.py
│   ├── inertia_controller.py
│   ├── catching_controller.py
│   └── ui_renderer.py
│
├── tests/
│   ├── test_rotation.py
│   ├── test_inertia.py
│   └── test_catching.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

External assets must be obtained separately
using the setup instructions below.

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10
- Git
- Working webcam
- Internet connection for initial setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/RASHEEDSHAIK25/HoloGlobe-AI.git
cd HoloGlobe-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure Required Assets

Create an `assets` directory if it does not
already exist.

Download the MediaPipe Hand Landmarker model
from the official model distribution:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Save it as:

```text
assets/hand_landmarker.task
```

Obtain an appropriately licensed 2:1
equirectangular Earth texture in JPEG format.

Save it as:

```text
assets/earth.jpg
```

External assets are not bundled with the
repository pending redistribution checks.

### Step 5: Run the Application

```bash
python main.py
```

Ensure your webcam is enabled and available.

## 🔬 Running Automated Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected summary:

```text
Ran 62 tests

OK
```

## 💡 Potential Applications

- Touchless human-computer interaction.
- Interactive educational visualization.
- Virtual geography learning.
- Gesture-controlled presentations.
- Augmented-reality-style interfaces.
- Interactive scientific visualization.
- Research prototypes for spatial computing.

## ⚠️ Current Limitations

- Currently supports a single Earth object.
- Gesture recognition depends on webcam visibility.
- Poor lighting and hand occlusion may affect tracking.
- Uses geometric gesture rules rather than a
  custom-trained gesture classification model.
- Visualization is displayed on a conventional screen.
- Does not produce a physical hologram.
- Rendering performance depends on available hardware.

## 🔮 Future Enhancements

- General-purpose 3D object manipulation.
- Importing external 3D models.
- More robust gesture stabilization.
- GPU-accelerated rendering.
- Voice-assisted interaction.
- Multi-object spatial interaction.
- Component-level mechanical visualization.
- Browser-based interactive visualization.

These features are proposed future extensions
and are not part of the current implementation.

## 🎓 Learning Outcomes

This project demonstrates practical experience in:

- Real-time computer vision.
- Hand landmark tracking.
- Geometric gesture recognition.
- 3D mathematical transformations.
- Physics-based motion simulation.
- State machine design.
- Modular software architecture.
- Performance optimization.
- Automated software testing.
- Human-computer interaction.

## 🙏 Acknowledgements

- MediaPipe for hand landmark tracking.
- OpenCV for computer vision and visualization.
- NumPy for numerical computing.
- The following project for gesture-controlled
  globe visualization inspiration:

  https://github.com/chrisoh-zip/3d-globe

HoloGlobe AI is developed as a modular
implementation of gesture-controlled
Earth visualization.

## 📜 Licensing

A project license has not yet been selected.

Third-party models, textures, and dependencies
remain subject to their respective licenses.

## 👨‍💻 Author

### Shaik Rasheed Baba

AI/ML & Generative AI | Data Engineering | Data Analytics

- GitHub: https://github.com/RASHEEDSHAIK25
- LinkedIn: https://www.linkedin.com/in/rasheed-baba-shaik-72067a253/
- Portfolio: https://rasheed-shaik-portfolio.vercel.app/

---

⭐ If you find this project interesting, consider
giving the repository a star.


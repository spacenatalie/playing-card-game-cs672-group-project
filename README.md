
# Playing Card Detection and Game Classification

A computer vision application that detects playing cards, groups them into
individual hands, and identifies the casino game being played.

Currently supported games:

- Blackjack
- EZ Baccarat
- Pai Gow Poker

The application uses a pretrained Roboflow object detection model, spatial
clustering algorithms, and rule-based game classification. A FastAPI backend
and React frontend provide an interactive interface for image analysis.

## Important Commands - Windows PowerShell

Run from the repository root. Use separate terminals for backend and frontend.
`npm.cmd` avoids PowerShell execution-policy errors with `npm.ps1`.

```powershell
# Initial setup: Python dependencies and shared photo dataset
& "C:\Program Files\Git\bin\bash.exe" setup.sh

# Create .env only if it does not already exist
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env

# Activate the Python virtual environment
.\.venv\Scripts\Activate.ps1

# Install frontend dependencies
npm.cmd --prefix frontend install

# Terminal 1: backend
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: frontend
npm.cmd --prefix frontend run dev -- --host 127.0.0.1

# Check backend health
Invoke-RestMethod http://127.0.0.1:8000/api/health

# CLI detection: default Pai Gow photo
.\.venv\Scripts\python.exe -m backend.app.logic.detect_cards

# CLI detection: specific photo
.\.venv\Scripts\python.exe -m backend.app.logic.detect_cards "data/raw/Blackjack/IMG_0221.JPG"

# Update the photo dataset without reinstalling dependencies
.\.venv\Scripts\python.exe scripts/download_dataset.py

# Install/update backend dependencies
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt

# Check installed Python dependencies
.\.venv\Scripts\python.exe -m pip check

# Build the frontend
npm.cmd --prefix frontend run build

# Stop a running server: Ctrl+C in its terminal
```

Backend documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Vite normally starts on port 5173 and chooses another port if it is occupied.
Its `/api` requests are forwarded to FastAPI on port 8000.

## Requirements and Setup

- Python 3.12, installed before running setup.
- Node.js 22.12+ or a compatible newer LTS.
- Git for Windows with Git Bash (for `setup.sh` on Windows).
- Internet access for dependencies, dataset synchronization, and first model load.
- A Roboflow API key in a root-level `.env` file:

```dotenv
ROBOFLOW_API_KEY=your_key_here
```

## Project Structure

```text
project/
|-- backend/
|   |-- app/
|   |   |-- main.py
|   |   |-- routes/
|   |   |   |-- health.py
|   |   |   `-- detection.py
|   |   |-- services/
|   |   |   `-- analysis.py
|   |   `-- logic/
|   |       |-- card.py
|   |       |-- detect_cards.py
|   |       |-- game_classifier.py
|   |       |-- adaptive_clustering.py
|   |       `-- hands.py
|   `-- requirements.txt
|-- frontend/
|   |-- src/
|   |   |-- main.jsx
|   |   `-- styles.css
|   |-- package.json
|   `-- package-lock.json
|-- evaluation/
|   |-- ground_truth/
|   |-- output/
|   |-- metrics.py
|   |-- run_configs.py
|   |-- classifier_oracle.py
|   |-- generate_ground_truth.py
|   |-- validate_ground_truth.py
|   |-- check_clusters.py
|   `-- test_metrics.py
|-- scripts/
|   |-- download_dataset.py
|   `-- download_blackjack.py
|-- docs/
|   `-- screenshots/
|-- examples/
|-- data/raw/
|-- results/
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- setup.sh
`-- README.md
```

### Core Components

| Component | Responsibility |
|---|---|
| `detect_cards.py` | Image preprocessing, neural network inference, duplicate removal, clustering, annotation, and CLI |
| `card.py` | Card representation and interpretation of detection labels |
| `game_classifier.py` | Rule-based game identification |
| `adaptive_clustering.py` | Adaptive DBSCAN and hierarchical agglomerative clustering |
| `hands.py` | Alternative spatial hand grouping |
| `analysis.py` | Coordinates backend image analysis |
| `main.jsx` | Image upload, camera capture, preview, and detection results |
| `metrics.py` | Detection, grouping, and classification evaluation metrics |
| `run_configs.py` | Controlled experimental configuration sweeps |
| `classifier_oracle.py` | Classifier evaluation using ground-truth hands |

## Using the Web App

### Frontend

![Card detection frontend showing an uploaded image, detection controls, and results](docs/screenshots/frontend.png)

1. Start FastAPI and Vite using the commands above.
2. Open the local URL printed by Vite.
3. Upload a JPEG, PNG, or WebP image, or select **Open camera** and **Take photo**.
4. Check the image preview, then select **Detect**.
5. View the annotated image, detected cards, clusters, and estimated game.
6. Use **Show original** to compare the original photo.

## Dataset

Photos come from the [shared Google Drive dataset](https://drive.google.com/drive/folders/1PHnC9VpQLjnUSbdeKTIo35dhUNGg487V?usp=sharing)
and are stored in:

```text
data/raw/Blackjack/
data/raw/Baccarat/
data/raw/Pai-Gow-Poker/
```

The dataset can be synchronized without reinstalling dependencies:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

### Labeled Evaluation Dataset

The labeled evaluation dataset was expanded from 9 to 29 photographs
covering all three supported casino games.

| Game | Development | Test | Total |
|---|---:|---:|---:|
| Blackjack | 8 | 5 | 13 |
| EZ Baccarat | 8 | 5 | 13 |
| Pai Gow Poker | 3 | 0 | 3 |
| **Total** | **19** | **10** | **29** |

Ground-truth annotations are stored as JSON files under:

```text
evaluation/ground_truth/
```

Each annotation records:

- Image path
- Game type
- Card ranks and suits
- Card membership within individual hands
- Deck design
- Lighting conditions
- Camera angle
- Occlusion characteristics
- Development or test split

Development images are used for algorithm selection and parameter
optimization. Test images are reserved for final held-out evaluation.

The annotations describe card identities and hand membership rather than
object detection bounding boxes.

## Detection Pipeline

The application uses the pretrained Roboflow model:

```text
playing-cards-ow27d/4
```

The image analysis pipeline consists of the following stages:

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[Whole-Image and Tiled Inference]
    C --> D[Non-Maximum Suppression]
    D --> E[Duplicate Removal]
    E --> F[Spatial Hand Clustering]
    F --> G[Game Classification]
    G --> H[Annotated Image and Results]
```

### Image Preprocessing and Detection

Images are resized to a maximum dimension of 1280 pixels.

The detection model performs whole-image and tiled inference to identify
playing card ranks and suits, including partially overlapping cards.

The optimized detection configuration uses:

| Parameter | Value |
|---|---:|
| Maximum image dimension | 1280 pixels |
| Tile width | 480 pixels |
| Tile height | 384 pixels |
| Tile overlap | 20% |
| Inference scales | 1.0 |
| Confidence threshold | 0.10 |
| NMS overlap threshold | 0.25 |

This configuration requires a median of 13 inference calls per image,
compared with 232 calls for the original multi-scale configuration.

### Hand Clustering

Detected card coordinates are normalized relative to image dimensions
before spatial clustering is performed.

Three primary clustering approaches have been evaluated.

#### Fixed DBSCAN

The original implementation uses:

```python
DBSCAN(eps=0.112, min_samples=1)
```

Cards are grouped based on their spatial proximity.

A fixed distance threshold is simple and computationally inexpensive,
but different casino games exhibit different card spacing and hand layouts.

Small thresholds can fragment individual hands, while large thresholds
can merge neighboring hands.

#### Adaptive DBSCAN

Adaptive DBSCAN estimates an image-specific clustering threshold using
nearest-neighbor distances between detected cards.

The algorithm:

1. Normalizes detected card coordinates.
2. Computes pairwise distances between cards.
3. Determines the nearest-neighbor distance for each card.
4. Calculates a selected quantile of the nearest-neighbor distances.
5. Multiplies the resulting distance by a configurable scaling factor.
6. Clamps the threshold to a predefined range.
7. Performs DBSCAN using the estimated threshold.

This allows the clustering algorithm to adapt to differences in card
spacing and image composition.

#### Hierarchical Agglomerative Clustering

Hierarchical clustering begins with individual card detections and
progressively merges clusters according to their spatial distances.

Two linkage strategies are supported:

- **Complete linkage:** Uses the maximum distance between points in
  neighboring clusters.
- **Average linkage:** Uses the average pairwise distance between points
  in neighboring clusters.

Unlike DBSCAN, hierarchical clustering can reduce unintended merging
caused by chains of neighboring detections.

The distance threshold is estimated using the same nearest-neighbor
approach employed by adaptive DBSCAN.

Both adaptive and hierarchical clustering implementations are located in:

```text
backend/app/logic/adaptive_clustering.py
```

The default application pipeline continues to use fixed DBSCAN.
The improved clustering algorithms are currently available through
the experimental evaluation framework.

## Game Classification

The game classifier identifies casino games using the sizes of the
detected card clusters.

Rules are evaluated in the following order:

| Game | Rule |
|---|---|
| Pai Gow Poker | At least two seven-card clusters, or at least two five-card and two two-card clusters |
| EZ Baccarat | Exactly two clusters, each containing two or three cards |
| Blackjack | At least two clusters, with at most one single-card cluster |
| Unknown | No rule matches |

Classification is dependent on the accuracy of both card detection
and hand clustering.

False-positive detections, missing cards, fragmented hands, and merged
hands can cause incorrect game classification.

## Evaluation Framework

The evaluation framework supports reproducible comparisons between
different detection and clustering configurations without permanently
modifying the application pipeline.

Experimental settings are applied before each evaluation and restored
afterward.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Detection Precision | Proportion of predicted card identities that match ground truth |
| Detection Recall | Proportion of ground-truth card identities recovered |
| Detection F1 | Harmonic mean of detection precision and recall |
| Grouping Accuracy | Proportion of ground-truth cards assigned to matching predicted hands |
| Exact Hand Recovery | Proportion of ground-truth hands recovered with exact card membership |
| Mean Hand Count Error | Mean absolute difference between predicted and actual hand counts |
| Game Accuracy | Proportion of images assigned the correct game |
| Inference Calls | Number of neural network inference calls per image |
| Processing Time | Time spent on preprocessing, detection, duplicate removal, and clustering |

Detection metrics compare card identity multisets rather than bounding-box
localization. Consequently, detection F1 should not be interpreted as
object detection mean average precision (mAP).

Metrics should be interpreted together. For example, high grouping accuracy
does not necessarily imply exact hand recovery or correct game classification.

### Experimental Configurations

The evaluation framework supports parameter sweeps covering:

- Image tile dimensions
- Tile overlap
- Inference scales
- Detection confidence thresholds
- Non-maximum suppression thresholds
- Duplicate removal thresholds
- Fixed DBSCAN distance thresholds
- Adaptive DBSCAN scaling factors and quantiles
- Hierarchical clustering scaling factors
- Complete and average linkage strategies

Available configurations can be listed using:

```powershell
python -m evaluation.run_configs --list
```

## Experimental Results

All results in this section were obtained using the 19-image development
dataset.

The pretrained neural network remained unchanged throughout these
experiments.

### Detection Optimization

| Configuration | Median Inference Calls | Detection F1 | Median Processing Time |
|---|---:|---:|---:|
| Original multi-scale inference | 232 | 87.1% | 6.74 s |
| Single-scale inference | 78 | 86.9% | 2.26 s |
| Optimized larger tiles | 13 | 94.6% | 0.41 s |

Increasing tile dimensions and eliminating redundant inference scales
improved card detection performance while substantially reducing the
number of inference calls.

The optimized detection configuration was retained for subsequent
clustering experiments.

### Clustering and Game Classification

| Configuration | Detection F1 | Grouping Accuracy | Exact Hand Recovery | Mean Hand Count Error | Game Accuracy |
|---|---:|---:|---:|---:|---:|
| Original DBSCAN (eps=0.112) | 94.6% | 65.2% | 32.6% | 3.05 | 10.5% |
| Fixed DBSCAN (eps=0.180) | 94.6% | 74.1% | 46.3% | 2.68 | 47.4% |
| Adaptive DBSCAN (factor=1.25, q=0.75) | 94.6% | 84.5% | 55.2% | 1.79 | 42.1% |
| Adaptive DBSCAN (factor=1.50, q=0.75) | 94.6% | 81.3% | 55.4% | 1.58 | 52.6% |
| Hierarchical complete linkage (factor=2.50) | 94.6% | 85.9% | 52.5% | 0.79 | 68.4% |
| **Hierarchical average linkage (factor=2.50)** | **94.6%** | **88.2%** | **58.4%** | **1.05** | **73.7%** |

The best overall experimental configuration is:

```text
hierarchical_average_f250
```

This configuration uses:

| Parameter | Value |
|---|---|
| Clustering algorithm | Agglomerative hierarchical clustering |
| Linkage | Average |
| Nearest-neighbor quantile | 0.75 |
| Distance scaling factor | 2.50 |
| Minimum distance threshold | 0.03 |
| Maximum distance threshold | 0.35 |

### Overall Improvements

Compared with the original fixed DBSCAN configuration using optimized
detection settings:

| Metric | Original | Improved | Change |
|---|---:|---:|---:|
| Detection F1 | 94.6% | 94.6% | Unchanged |
| Grouping accuracy | 65.2% | 88.2% | +23.0 percentage points |
| Exact hand recovery | 32.6% | 58.4% | +25.8 percentage points |
| Mean hand count error | 3.05 | 1.05 | 65.6% reduction |
| Game classification | 10.5% | 73.7% | +63.2 percentage points |
| Median processing time | 0.41 s | 0.39 s | Comparable |
| Median inference calls | 13 | 13 | Unchanged |

Game classification improved from 2 correctly classified images to
14 correctly classified images out of 19.

These improvements were achieved through spatial clustering changes
without retraining or fine-tuning the underlying neural network.

### Performance by Game

Results for `hierarchical_average_f250`:

| Game | Images | Detection F1 | Grouping Accuracy | Exact Hand Recovery | Game Accuracy |
|---|---:|---:|---:|---:|---:|
| Blackjack | 8 | 92.5% | 83.3% | 48.7% | 87.5% |
| EZ Baccarat | 8 | 96.5% | 100.0% | 81.2% | 75.0% |
| Pai Gow Poker | 3 | 95.5% | 70.0% | 23.0% | 33.3% |
| **Overall** | **19** | **94.6%** | **88.2%** | **58.4%** | **73.7%** |

Different games benefit from different clustering strategies due to
differences in card spacing, hand sizes, and table layouts.

The strongest observed grouping configurations for individual games were:

| Game | Configuration | Grouping Accuracy |
|---|---|---:|
| Blackjack | `adaptive_f125_q75` | 90.1% |
| EZ Baccarat | `hierarchical_average_f250` | 100.0% |
| Pai Gow Poker | `hierarchical_complete_f250` | 76.2% |

These results motivate future investigation into game-aware clustering
strategies.

### Classifier Oracle Experiment

To isolate the performance of the game classifier from detection and
clustering errors, the classifier was evaluated using manually annotated
ground-truth hands instead of predicted clusters.

| Game | Correct Classifications | Accuracy |
|---|---:|---:|
| Blackjack | 8/8 | 100% |
| EZ Baccarat | 8/8 | 100% |
| Pai Gow Poker | 3/3 | 100% |
| **Overall** | **19/19** | **100%** |

The classifier correctly identified every development image when supplied
with ground-truth hands.

This establishes that the existing classification rules correctly handle
the annotated development layouts and that upstream detection and
clustering errors are major contributors to downstream classification
failures.

It does not establish that the classifier correctly handles every possible
casino game layout.

## Reproducing the Experiments

Run the following commands from the repository root.

### Windows PowerShell

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Validate ground-truth annotations
python -m evaluation.validate_ground_truth

# List available configurations
python -m evaluation.run_configs --list

# Run classifier oracle experiment
python -m evaluation.classifier_oracle
```

### Detection Baseline

```powershell
python -m evaluation.run_configs --configs baseline single_scale big_tiles --split dev --repeats 1 --group-by true_game --detail big_tiles --out evaluation/output/baseline_dev.csv
```

### Fixed DBSCAN Parameter Sweep

```powershell
$configs = python -m evaluation.run_configs --list | Where-Object { $_ -like "big_eps_*" }

python -m evaluation.run_configs --configs $configs --split dev --repeats 1 --group-by true_game --detail big_eps_180 --out evaluation/output/clustering_sweep_dev.csv
```

### Adaptive DBSCAN Parameter Sweep

```powershell
$configs = python -m evaluation.run_configs --list | Where-Object { $_ -like "adaptive_*" }

python -m evaluation.run_configs --configs big_eps_112 big_eps_180 $configs --split dev --repeats 1 --group-by true_game --detail adaptive_f125_q75 --out evaluation/output/adaptive_sweep_dev.csv
```

### Hierarchical Clustering Parameter Sweep

```powershell
$configs = python -m evaluation.run_configs --list | Where-Object { $_ -like "hierarchical_*" }

python -m evaluation.run_configs --configs adaptive_f125_q75 adaptive_f150_q75 $configs --split dev --repeats 1 --group-by true_game --detail hierarchical_complete_f250 --out evaluation/output/hierarchical_sweep_dev.csv
```

### Compare Original and Improved Clustering

```powershell
python -m evaluation.run_configs --configs big_eps_112 hierarchical_average_f250 --split dev --repeats 1 --group-by true_game --detail hierarchical_average_f250 --out evaluation/output/clustering_comparison_dev.csv
```

### Held-Out Evaluation

After algorithm selection and parameter optimization are complete,
the selected configuration can be evaluated against the held-out test
dataset.

```powershell
python -m evaluation.run_configs --configs big_eps_112 hierarchical_average_f250 --split test --repeats 1 --group-by true_game --detail hierarchical_average_f250 --out evaluation/output/final_test.csv
```

Parameters should be frozen before running held-out evaluation.
Test results should not be used for subsequent parameter optimization.

### Evaluation Outputs

Experimental results are written to CSV files under:

```text
evaluation/output/
```

Each CSV contains per-image evaluation metrics, configuration names,
processing times, inference counts, and classification results.

The evaluation script also prints aggregate metrics, per-game performance,
classification errors, and detailed per-image results.

Processing times depend on hardware, model initialization, and runtime
conditions.

## Current Limitations

- Card detection can produce false positives, missed cards, and duplicate
  predictions.
- High detection F1 does not necessarily imply correct hand grouping.
- High grouping accuracy does not necessarily imply exact hand recovery.
- Game classification remains sensitive to incorrect cluster sizes.
- Pai Gow Poker is underrepresented in the evaluation dataset.
- The dataset contains only three Pai Gow Poker images and no dedicated
  held-out Pai Gow Poker examples.
- Experimental results have been obtained on the development dataset.
  Final held-out evaluation remains pending.
- The pretrained neural network has not been retrained or fine-tuned.
- Detection annotations do not currently provide bounding boxes for
  supervised object detection training.
- Improved clustering algorithms have not yet replaced the default
  application pipeline.
- CPU inference can be slower depending on hardware and runtime conditions.

## Future Work

- Integrate the selected clustering algorithm into the application pipeline.
- Investigate game-aware clustering strategies.
- Improve duplicate removal and false-positive filtering.
- Improve classification robustness when hands are imperfectly detected.
- Expand the labeled Pai Gow Poker dataset.
- Evaluate performance across different deck designs, lighting conditions,
  camera angles, and degrees of card occlusion.
- Create bounding-box annotations for neural network fine-tuning.
- Fine-tune the card detection model using an expanded training dataset.
- Identify dealer and player hands.
- Calculate hand values and determine game outcomes.
- Conduct final held-out evaluation.

## Linux and macOS

Run these commands from the repository root after installing Python 3.12
and Node.js:

```bash
# Initial setup
bash setup.sh

# Create .env if absent and fill in ROBOFLOW_API_KEY
[ -f .env ] || cp .env.example .env

# Install frontend dependencies
npm --prefix frontend install

# Terminal 1: backend
./.venv/bin/python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: frontend
npm --prefix frontend run dev -- --host 127.0.0.1

# CLI detection
./.venv/bin/python -m backend.app.logic.detect_cards "data/raw/Blackjack/IMG_0221.JPG"

# Validate ground truth
./.venv/bin/python -m evaluation.validate_ground_truth

# List experimental configurations
./.venv/bin/python -m evaluation.run_configs --list

# Classifier oracle experiment
./.venv/bin/python -m evaluation.classifier_oracle

# Compare original and improved clustering
./.venv/bin/python -m evaluation.run_configs --configs big_eps_112 hierarchical_average_f250 --split dev --group-by true_game --detail hierarchical_average_f250 --out evaluation/output/clustering_comparison_dev.csv

# Frontend build
npm --prefix frontend run build
```

## Repository Guidelines

Do not commit:

- `.env` files containing API keys
- Downloaded raw datasets
- Python virtual environments
- Temporary annotation drafts
- Generated CLI images
- `node_modules/`
- `frontend/dist/`
- Model caches

Retain:

- `.env.example`
- Application source code
- Evaluation source code
- Verified ground-truth annotations
- Selected experimental results
- Documentation
- Dependency manifests
- `frontend/package-lock.json`

Use `.gitignore` to prevent unnecessary generated files and sensitive
credentials from entering the repository.

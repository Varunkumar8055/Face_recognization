# FaceNet Face Recognition

A small, local command-line project that uses FaceNet embeddings to enroll people
from photos and recognize faces in another photo. MTCNN detects and crops faces;
InceptionResnetV1 generates the FaceNet embeddings. The face database stays on
your computer.

## Setup

Use Python 3.10 or newer. From this folder, create and activate a virtual
environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The pretrained VGGFace2 model weights are downloaded the first time the app
runs. A CUDA-enabled PyTorch install is optional; the project uses the CPU when
CUDA is unavailable.

## Usage

Enroll one person per photo (you can enroll multiple photos with the same name):

```powershell
python main.py enroll --name "Alex" --image .\photos\alex1.jpg
python main.py enroll --name "Alex" --image .\photos\alex2.jpg
```

Recognize all detected faces in a photo:

```powershell
python main.py recognize --image .\photos\group.jpg
```

The database is stored at `data/faces.json` by default. Override it with
`--database`, and adjust the cosine-similarity match threshold with
`--threshold` (between -1 and 1; default `0.6`):

```powershell
python main.py recognize --image .\photos\group.jpg --threshold 0.7
```

Enrollment requires exactly one detected face so a name is not accidentally
associated with the wrong person. Recognition reports `Unknown` when the best
similarity is below the threshold. Similarity thresholds depend on image
quality and should be calibrated for your photos.

## Privacy

Face embeddings are biometric data. Use photos only with the subjects' consent,
keep the generated database private, and remove `data/faces.json` when it is no
longer needed.

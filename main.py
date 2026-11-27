import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image, UnidentifiedImageError


DEFAULT_DATABASE = Path("data/faces.json")
DEFAULT_THRESHOLD = 0.6


class FaceRecognizer:
    def __init__(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.detector = MTCNN(keep_all=True, device=self.device)
        self.model = (
            InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        )

    def embeddings_from_image(self, image_path: Path) -> torch.Tensor:
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            raise ValueError(f"Could not open image '{image_path}': {error}") from error

        faces = self.detector(image)
        if faces is None:
            raise ValueError(f"No face detected in '{image_path}'.")

        with torch.no_grad():
            embeddings = self.model(faces.to(self.device))
            return F.normalize(embeddings, p=2, dim=1)


def load_database(database_path: Path) -> dict[str, list[list[float]]]:
    if not database_path.exists():
        return {}
    try:
        with database_path.open("r", encoding="utf-8") as database_file:
            data = json.load(database_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read database '{database_path}': {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"Database '{database_path}' must contain a JSON object.")
    return data


def save_database(database_path: Path, database: dict[str, list[list[float]]]) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with database_path.open("w", encoding="utf-8") as database_file:
        json.dump(database, database_file, indent=2)


def enroll(recognizer: FaceRecognizer, name: str, image_path: Path, database_path: Path) -> None:
    embeddings = recognizer.embeddings_from_image(image_path)
    if embeddings.shape[0] != 1:
        raise ValueError(
            f"Enrollment requires exactly one face; found {embeddings.shape[0]}."
        )

    database = load_database(database_path)
    database.setdefault(name, []).append(embeddings[0].cpu().tolist())
    save_database(database_path, database)
    print(f"Enrolled '{name}' from {image_path}.")


def recognize(
    recognizer: FaceRecognizer,
    image_path: Path,
    database_path: Path,
    threshold: float,
) -> None:
    database = load_database(database_path)
    if not database:
        raise ValueError(
            f"No enrolled faces found in '{database_path}'. Enroll a person first."
        )

    known_embeddings: dict[str, torch.Tensor] = {}
    for name, samples in database.items():
        if not isinstance(name, str) or not isinstance(samples, list) or not samples:
            raise ValueError(f"Invalid face samples for database entry '{name}'.")
        known_embeddings[name] = F.normalize(
            torch.tensor(samples, dtype=torch.float32, device=recognizer.device),
            p=2,
            dim=1,
        )

    detected_faces = recognizer.embeddings_from_image(image_path)
    for face_number, embedding in enumerate(detected_faces, start=1):
        scores = {
            name: float((samples @ embedding).max().item())
            for name, samples in known_embeddings.items()
        }
        best_name = max(scores, key=scores.get)
        best_score = scores[best_name]
        if best_score >= threshold:
            print(f"Face {face_number}: {best_name} (similarity {best_score:.3f})")
        else:
            print(f"Face {face_number}: Unknown (best similarity {best_score:.3f})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enroll and recognize faces using FaceNet embeddings."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    enroll_parser = commands.add_parser("enroll", help="Add one face image to the database.")
    enroll_parser.add_argument("--name", required=True, help="Name to associate with the face.")
    enroll_parser.add_argument("--image", required=True, type=Path, help="Path to an image.")
    enroll_parser.add_argument(
        "--database", type=Path, default=DEFAULT_DATABASE, help="Face database JSON path."
    )

    recognize_parser = commands.add_parser(
        "recognize", help="Recognize faces in an image."
    )
    recognize_parser.add_argument("--image", required=True, type=Path, help="Path to an image.")
    recognize_parser.add_argument(
        "--database", type=Path, default=DEFAULT_DATABASE, help="Face database JSON path."
    )
    recognize_parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum cosine similarity to accept a match (default: {DEFAULT_THRESHOLD}).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "enroll" and not args.name.strip():
        parser.error("--name must not be empty.")
    if args.command == "recognize" and not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1.")

    recognizer = FaceRecognizer()
    if args.command == "enroll":
        enroll(recognizer, args.name.strip(), args.image, args.database)
    else:
        recognize(recognizer, args.image, args.database, args.threshold)


if __name__ == "__main__":
    main()

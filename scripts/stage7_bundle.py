"""Pack everything a computer WITHOUT the dataset needs to run the web app: outputs/stage7/demo_data.zip.

Contents: the fine-tuned ResNet, both demo catalogues, the catalogue photos, and the validation
query photos to search with. Extract it in the project folder. It contains dataset photos, so keep
it inside the team and never publish it.

Run from the project root (after stage5b_catalogue.py build and stage6_catalogue.py):
    python scripts/stage7_bundle.py
"""
import sys
import zipfile
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.cnn import CATALOGUE, MODEL
from stylematch.data import SUBSET, load_metadata, photo_file
from stylematch.pipeline import STORE

OUT = ROOT / "outputs" / "stage7" / "demo_data.zip"

if __name__ == "__main__":
    files = [MODEL, CATALOGUE, STORE / "demo_catalogue.joblib", SUBSET / "metadata.csv"]
    files += [photo_file(r["path"]) for r in joblib.load(CATALOGUE)["records"]]
    files += [photo_file(r["path"]) for r in load_metadata("val_query")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as archive:
        for file in files:
            kind = zipfile.ZIP_STORED if file.suffix == ".jpg" else zipfile.ZIP_DEFLATED  # photos are already compressed
            archive.write(file, file.relative_to(ROOT).as_posix(), kind)
    print(f"{len(files)} files, {OUT.stat().st_size / 1e6:.0f} MB: {OUT.relative_to(ROOT).as_posix()}")

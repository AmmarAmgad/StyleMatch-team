"""One zip file with all garment crops the CNN needs, so training on Colab needs no dataset folders.

The zip contains crops.csv (one line per crop) and the crops themselves.
"""
import csv
import io
import zipfile

import cv2
import numpy as np

FIELDS = ("file", "set", "path", "item_id", "variant", "category")
QUALITY = 95  # JPEG quality of the stored crops


def write_crops(path, parts):
    """`parts` gives (set name, record, RGB crop) one after the other."""
    rows = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, record, crop in parts:
            file = f"{name}/{len(rows):06}.jpg"
            jpeg = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1]
            archive.writestr(file, jpeg.tobytes())
            rows.append({"file": file, "set": name, **{f: record[f] for f in FIELDS[2:]}})
        text = io.StringIO()
        writer = csv.DictWriter(text, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        archive.writestr("crops.csv", text.getvalue())
    return rows


class Crops:
    """The crops of one set, in their original order."""

    def __init__(self, path, name):
        self.path, self.archive = path, None
        with zipfile.ZipFile(path) as archive:
            rows = csv.DictReader(io.StringIO(archive.read("crops.csv").decode()))
            self.records = [r for r in rows if r["set"] == name]
        if not self.records:
            raise ValueError(f"{path} contains no crops of the set {name!r}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        """Crop number i as an RGB array."""
        if i >= len(self):
            raise IndexError(i)
        if self.archive is None:  # opened late: every loading process needs its own open file
            self.archive = zipfile.ZipFile(self.path)
        data = np.frombuffer(self.archive.read(self.records[i]["file"]), np.uint8)
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

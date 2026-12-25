"""Start the real server, run 3 searches with validation query photos, save the answers, stop the server.

Run from the project root:
    .venv\\Scripts\\python scripts/stage5b_live_test.py
"""
import json
import random
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stylematch.data import load_metadata, photo_file

OUT = ROOT / "outputs" / "stage5b"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8000"


def main():
    queries = random.Random(5).sample(load_metadata("val_query"), 3)
    server = subprocess.Popen([sys.executable, "-m", "api.main"], cwd=ROOT)
    start = time.time()
    try:
        while True:  # the server answers when the catalogue is loaded
            try:
                print("health", httpx.get(f"{URL}/health").json(), f"ready after {time.time() - start:.0f} s")
                break
            except httpx.ConnectError:
                if server.poll() is not None or time.time() - start > 120:
                    raise SystemExit("the server did not start")
                time.sleep(0.5)

        turned = BytesIO()
        Image.open(photo_file(queries[2]["path"])).rotate(90, expand=True).save(turned, "JPEG", quality=95)  # anticlockwise
        files = [photo_file(q["path"]).read_bytes() for q in queries[:2]] + [turned.getvalue()]
        box = dict(zip(("x1", "y1", "x2", "y2"), queries[1]["box"]))
        searches = [("automatic_crop", {}), ("manual_box", box), ("rotated_90", {"rotate": 90})]
        for (name, fields), record, data in zip(searches, queries, files):
            t = time.perf_counter()
            response = httpx.post(f"{URL}/search", files={"file": ("photo.jpg", data)}, data={"k": 10, **fields}, timeout=60)
            seconds, answer = time.perf_counter() - t, response.json()
            (OUT / f"{name}.json").write_text(json.dumps(answer, indent=2), encoding="utf-8")
            ranks = [r["rank"] for r in answer["results"] if r["item_id"] == record["item_id"]]
            print(f"{name}: status {response.status_code}, {record['path']} ({record['category']}), route {answer['route']}, "
                  f"type {answer['garment_type']}, {seconds:.2f} s, rank of the correct item: {ranks[0] if ranks else 'not in the top 10'}")
        photo = httpx.get(URL + answer["results"][0]["photo_url"])
        print("first photo:", photo.status_code, photo.headers["content-type"], len(photo.content), "bytes")
        try:
            large = httpx.post(f"{URL}/search", files={"file": ("large.jpg", bytes(20_000_000))}, timeout=60)
            print("20 MB upload:", large.status_code, large.json())
        except httpx.TransportError as error:
            print("20 MB upload: connection closed by the server,", type(error).__name__)
        print("docs page:", httpx.get(f"{URL}/docs").status_code)
    finally:
        server.terminate()
        server.wait(20)
        print("server stopped")


if __name__ == "__main__":
    main()

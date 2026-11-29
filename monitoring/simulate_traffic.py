"""Send traffic to a running MICRO service to exercise the dashboards and alerts.

    python -m monitoring.simulate_traffic --requests 40                 # normal DeepPCB test boards
    python -m monitoring.simulate_traffic --requests 40 --drift dark    # photos unlike the training data
    python -m monitoring.simulate_traffic --url http://<ec2-ip> --bad 5 # also send invalid uploads (4xx)

Drift modes change the photos the way real-world inputs differ from DeepPCB scans:
  dark     under-exposed photo           blur    out-of-focus camera
  invert   negative / light-on-dark      phone   rotated, rescaled, noisy phone shot
  camera   blur and/or sensor noise (the drift retraining.pipeline fixes)
Only the standard library is used, so it runs anywhere Python and Pillow are installed.
"""

import argparse
import io
import json
import random
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from preprocessing.dataset import DEFAULT_DATA_ROOT


def _post(url, fields, files, timeout=180):
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, (filename, data, content_type) in files.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                   f"Content-Type: {content_type}\r\n\r\n".encode())
        body.write(data + b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(url, data=body.getvalue(), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        return error.code, None


def distort(image, mode, rng):
    if mode == "dark":
        return image.point(lambda v: int(v * 0.45))
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(3))
    if mode == "invert":
        return ImageOps.invert(image)
    if mode == "camera":
        from retraining.corruptions import camera

        return camera(image, rng)
    if mode == "phone":
        image = image.rotate(rng.uniform(-12, 12), expand=True, fillcolor=(90, 110, 90))
        image = image.resize((int(image.width * 1.6), int(image.height * 1.2)))
        pixels = np.asarray(image, dtype=np.float32)
        pixels = pixels * 0.6 + 60 + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 18, pixels.shape)
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    return image


def board_photos(root, mode, rng):
    lines = [line.split() for line in (root / "test.txt").read_text(encoding="utf-8").splitlines() if line.split()]
    while True:
        image_ref, _ = rng.choice(lines)
        with Image.open(root / image_ref.replace(".jpg", "_test.jpg")) as source:
            image = distort(source.convert("RGB"), mode, rng)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        yield buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--drift", choices=["none", "dark", "blur", "invert", "phone", "camera"], default="none")
    parser.add_argument("--endpoint", choices=["detect", "analyze"], default="detect",
                        help="detect is faster; analyze runs all four modules like the UI")
    parser.add_argument("--bad", type=int, default=0, help="also send this many invalid uploads (4xx errors)")
    parser.add_argument("--root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from pathlib import Path

    rng = random.Random(args.seed)
    photos = board_photos(Path(args.root), args.drift, rng)
    url = f"{args.url.rstrip('/')}/api/{args.endpoint}"
    statuses = {}
    started = time.perf_counter()
    for number in range(1, args.requests + 1):
        t0 = time.perf_counter()
        status, body = _post(url, {"explain": "false"}, {"image": ("board.jpg", next(photos), "image/jpeg")})
        statuses[status] = statuses.get(status, 0) + 1
        found = body.get("detection_count") if isinstance(body, dict) and "detection_count" in body else \
            len(body["inspection"]["defects"]) if isinstance(body, dict) and "inspection" in body else "-"
        print(f"{number:>3}/{args.requests} {args.drift:<6} HTTP {status}  {time.perf_counter() - t0:5.1f}s  defects={found}",
              flush=True)
    for _ in range(args.bad):
        status, _ = _post(url, {}, {"image": ("notes.txt", b"not an image", "text/plain")})
        statuses[status] = statuses.get(status, 0) + 1
    with urllib.request.urlopen(f"{args.url.rstrip('/')}/api/monitoring/drift", timeout=30) as response:
        drift = json.loads(response.read())
    print(f"\n{sum(statuses.values())} requests in {time.perf_counter() - started:.0f}s, status codes {statuses}")
    print(f"drift window {drift['window_size']} (scores from {drift['min_window']}):")
    for row in drift["features"]:
        print(f"  {row['kind']:<10} {row['feature']:<18} PSI {row['psi']:>7.3f}  {row['status']}")


if __name__ == "__main__":
    main()

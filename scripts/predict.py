"""Send one image to a published Custom Vision model and print the results.

Set PREDICTION_URL and PREDICTION_KEY first, then run:
    python scripts/predict.py testimage.jpg
"""

import json
import os
import sys
import urllib.error
import urllib.request


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/predict.py testimage.jpg")

    url = os.environ.get("PREDICTION_URL")
    key = os.environ.get("PREDICTION_KEY")
    if not url or not key:
        sys.exit("Set PREDICTION_URL and PREDICTION_KEY first. See Step 9 of the README.")

    try:
        with open(sys.argv[1], "rb") as image:
            data = image.read()
    except OSError as error:
        sys.exit(f"Could not open the image: {error}")

    request = urllib.request.Request(
        url,
        data=data,
        headers={"Prediction-Key": key, "Content-Type": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")
        sys.exit(f"Azure returned error {error.code}: {message}")
    except urllib.error.URLError as error:
        sys.exit(f"Could not reach Azure: {error.reason}")

    for prediction in sorted(result["predictions"], key=lambda p: p["probability"], reverse=True):
        print(f"{prediction['tagName']}: {prediction['probability']:.1%}")


if __name__ == "__main__":
    main()

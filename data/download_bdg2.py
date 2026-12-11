import os
import urllib.request

BASE_URL = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master"

files = [
    "data/metadata/metadata.csv",
    "data/weather/weather.csv",
    "data/meters/cleaned/electricity_cleaned.csv",
    "data/meters/cleaned/chilledwater_cleaned.csv",
    "data/meters/cleaned/steam_cleaned.csv",
    "data/meters/cleaned/hotwater_cleaned.csv",
]

os.makedirs("bdg2_data", exist_ok=True)

for path in files:
    filename = os.path.basename(path)
    out_path = os.path.join("bdg2_data", filename)
    url = f"{BASE_URL}/{path}"
    print(f"Đang tải {filename}...")
    urllib.request.urlretrieve(url, out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  -> Xong! Dung lượng: {size_mb:.2f} MB")

"""
ONE-TIME step: unzip the NASA FIRMS download (archive + near-real-time CSVs)
into data/raw/firms/. Skips files that are already there.
"""
import zipfile

from data_pipeline import config as C


# Extract every CSV from the FIRMS zip (skip ones already on disk unless overwrite=True); return the CSV paths.
def unpack_firms(zip_path=C.FIRMS_ZIP, out_dir=C.FIRMS_DIR, overwrite=False):
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing FIRMS zip {zip_path}. Put the download there (see README).")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".csv"):
                continue
            target = out_dir / name.split("/")[-1]
            if overwrite or not target.exists():
                target.write_bytes(zf.read(name))
            paths.append(target)
    return paths


if __name__ == "__main__":
    for p in unpack_firms():
        print("ready:", p.name)

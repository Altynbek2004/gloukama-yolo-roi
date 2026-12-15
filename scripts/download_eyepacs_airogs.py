"""Download the balanced EyePACS-AIROGS-light-V2 dataset via kagglehub."""

from pathlib import Path
import shutil
import kagglehub

TARGET_DIR = Path(__file__).resolve().parent.parent / "data" / "eyepacs_airogs_v2"


def main():
    print("[*] Downloading deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2 via kagglehub...")
    download_path = Path(kagglehub.dataset_download("deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2"))
    print(f"[*] Downloaded cache path: {download_path}")

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[*] Copying files into {TARGET_DIR} ...")
    shutil.copytree(download_path, TARGET_DIR, dirs_exist_ok=True)
    print(f"[✓] Done! Installed at {TARGET_DIR}")


if __name__ == "__main__":
    main()

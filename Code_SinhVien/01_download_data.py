"""Download raw MRL Eye Dataset and NTHU-DDD (pre-cropped) from Kaggle.

IMPORTANT:
- Only downloads and extracts raw datasets into `data/raw/`.
- Does NOT rename, delete, or preprocess any image/file.
- Prints directory and file count statistics after extraction.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_MRL_SLUG = "akashshingha850/mrl-eye-dataset"
DEFAULT_NTHU_SLUG = "banudeep/nthuddd2"


def load_env_file(env_path: Path) -> None:
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass


def check_kaggle_credentials() -> tuple[bool, str]:
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    access_token = kaggle_dir / "access_token"

    if kaggle_json.is_file():
        return True, f"Tim thay {kaggle_json}"
    if access_token.is_file():
        return True, f"Tim thay {access_token}"
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True, "Tim thay KAGGLE_USERNAME va KAGGLE_KEY trong bien moi truong"
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True, "Tim thay KAGGLE_API_TOKEN trong bien moi truong"

    return False, (
        "Khong tim thay thong tin xac thuc Kaggle API.\n"
        f"  - Khong co gia tri hop le trong file: {ENV_FILE}\n"
        f"  - Khong co file: {kaggle_json}\n"
        f"  - Khong co file: {access_token}\n"
        "  - Khong co bien moi truong KAGGLE_USERNAME / KAGGLE_KEY hoac KAGGLE_API_TOKEN.\n\n"
        "Huong dan cau hinh:\n"
        "  1. Dang nhap https://www.kaggle.com/settings -> API -> Create New Token\n"
        f"  2. Mo file {ENV_FILE} va dan KAGGLE_API_TOKEN=... (hoac KAGGLE_USERNAME & KAGGLE_KEY)\n"
        f"     (Hoac dat file kaggle.json vao: {kaggle_json})\n"
        "  3. Chay lai: python Code_SinhVien/01_download_data.py"
    )


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def print_dir_stats(target_dir: Path, title: str) -> None:
    print(f"\n=== Thong ke: {title} ({target_dir}) ===")
    if not target_dir.exists():
        print("  Thu muc chua ton tai.")
        return

    dir_count = 0
    file_count = 0
    total_bytes = 0
    ext_counter: Counter[str] = Counter()
    top_level_dirs: list[str] = []
    top_level_files: list[str] = []

    for entry in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            top_level_dirs.append(entry.name)
        else:
            top_level_files.append(entry.name)

    for root, dirs, files in os.walk(target_dir):
        dir_count += len(dirs)
        file_count += len(files)
        root_path = Path(root)
        for name in files:
            fpath = root_path / name
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                pass
            ext = fpath.suffix.lower() or "(no ext)"
            ext_counter[ext] += 1

    print(f"  So thu muc con : {dir_count:,}")
    print(f"  Tong so file   : {file_count:,}")
    print(f"  Tong dung luong: {format_size(total_bytes)}")

    if ext_counter:
        top_exts = ", ".join(f"{ext}: {cnt:,}" for ext, cnt in ext_counter.most_common(10))
        print(f"  Dinh dang file : {top_exts}")

    if top_level_dirs:
        print(f"  Thu muc cap 1  : {', '.join(top_level_dirs[:15])}")
        if len(top_level_dirs) > 15:
            print(f"                   ... va {len(top_level_dirs) - 15} thu muc khac")
    if top_level_files:
        print(f"  File cap 1     : {', '.join(top_level_files[:15])}")
        if len(top_level_files) > 15:
            print(f"                   ... va {len(top_level_files) - 15} file khac")


def download_dataset(slug: str, dest_dir: Path, label: str) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[DOWNLOAD] {label} ({slug}) -> {dest_dir}")
    print("  Che do: giu nguyen 100% file goc (khong doi ten, khong xoa, khong tien xu ly).")

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        dataset=slug,
        path=str(dest_dir),
        unzip=True,
        quiet=False,
    )
    print(f"[DONE] Hoan tat tai va giai nen: {label}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tai bo du lieu tho MRL Eye Dataset va NTHU-DDD tu Kaggle ve data/raw/"
    )
    parser.add_argument(
        "--mrl-slug",
        default=DEFAULT_MRL_SLUG,
        help=f"Kaggle dataset slug cho MRL Eye Dataset (mac dinh: {DEFAULT_MRL_SLUG})",
    )
    parser.add_argument(
        "--nthu-slug",
        default=DEFAULT_NTHU_SLUG,
        help=f"Kaggle dataset slug cho NTHU-DDD (mac dinh: {DEFAULT_NTHU_SLUG})",
    )
    parser.add_argument("--skip-mrl", action="store_true", help="Bo qua MRL Eye Dataset")
    parser.add_argument("--skip-nthu", action="store_true", help="Bo qua NTHU-DDD")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Chi in thong ke thu muc data/raw/ hien co, khong tai them",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_stdout()
    load_env_file(ENV_FILE)
    args = parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    mrl_dir = RAW_DIR / "mrl_eye_dataset"
    nthu_dir = RAW_DIR / "nthu_ddd"

    if args.stats_only:
        print_dir_stats(mrl_dir, "MRL Eye Dataset")
        print_dir_stats(nthu_dir, "NTHU-DDD")
        print_dir_stats(RAW_DIR, "Tong cong data/raw")
        return 0

    ok, message = check_kaggle_credentials()
    if not ok:
        print(f"[ERROR] {message}", file=sys.stderr)
        return 2
    print(f"[OK] {message}")

    try:
        import kaggle  # noqa: F401
    except ImportError:
        print(
            "[ERROR] Chua cai thu vien 'kaggle'. Vui long chay: pip install kaggle",
            file=sys.stderr,
        )
        return 3

    if not args.skip_mrl:
        download_dataset(args.mrl_slug, mrl_dir, "MRL Eye Dataset")
    if not args.skip_nthu:
        download_dataset(args.nthu_slug, nthu_dir, "NTHU-DDD")

    print_dir_stats(mrl_dir, "MRL Eye Dataset")
    print_dir_stats(nthu_dir, "NTHU-DDD")
    print_dir_stats(RAW_DIR, "Tong cong data/raw")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

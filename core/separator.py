from pathlib import Path
import subprocess
import sys


STEM_NAMES = ("vocals", "drums", "bass", "other")


def separate_stems(
    input_wav: str | Path,
    output_dir: str | Path,
    model: str = "htdemucs",
    device: str = "cpu",
    skip_if_exists: bool = True,
) -> dict[str, Path]:
    """
    入力WAVをDemucsで4音源（vocals, drums, bass, other）に分離し、
    output_dir 直下に各WAVを配置してパス一覧を返す。
    """
    src = Path(input_wav)
    dst_dir = Path(output_dir)

    if not src.exists():
        raise FileNotFoundError(f"分離対象のWAVが見つかりません: {src}")

    stem_paths = {name: dst_dir / f"{name}.wav" for name in STEM_NAMES}

    if skip_if_exists and all(p.exists() for p in stem_paths.values()):
        return stem_paths

    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = dst_dir / "_demucs_tmp"

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        model,
        "-d",
        device,
        "-o",
        str(tmp_root),
        str(src),
    ]

    subprocess.run(cmd, check=True)

    separated_track_dir = tmp_root / model / src.stem
    for name, target_path in stem_paths.items():
        generated = separated_track_dir / f"{name}.wav"
        if not generated.exists():
            raise FileNotFoundError(f"分離結果が見つかりません: {generated}")
        generated.replace(target_path)

    return stem_paths
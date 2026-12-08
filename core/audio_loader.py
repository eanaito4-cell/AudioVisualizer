from pathlib import Path
import subprocess


def load_audio(input_path: str | Path, output_wav: str | Path, sample_rate: int = 44100) -> Path:
    """
    MP3 / MP4 / 各種音声・動画ファイルからFFmpegを使って
    音源分離・音響解析用のWAV（ステレオ・指定サンプルレート）を書き出す。
    """
    src = Path(input_path)
    dst = Path(output_wav)

    if not src.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(src),
        "-vn",
        "-ac", "2",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(dst),
    ]

    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst
from pathlib import Path
from core.analyzer import analyze_track
from core.audio_loader import load_audio
from core.separator import separate_stems


def run_pipeline(
    input_path: str | Path,
    cache_root: str | Path = "cache",
    sample_rate: int = 44100,
    model: str = "htdemucs",
    device: str = "cpu",
    skip_if_exists: bool = True,
) -> dict:
    """
    MP3 / MP4 を読み込み、4音源分離と音響解析を一括実行して結果を返す。
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {src}")

    track_dir = Path(cache_root) / src.stem
    input_wav = track_dir / "input.wav"
    stems_dir = track_dir / "stems"
    analysis_path = track_dir / "analysis.npz"

    if not (skip_if_exists and input_wav.exists()):
        load_audio(src, input_wav, sample_rate=sample_rate)

    stems = separate_stems(
        input_wav=input_wav,
        output_dir=stems_dir,
        model=model,
        device=device,
        skip_if_exists=skip_if_exists,
    )

    analysis = analyze_track(
        input_wav=input_wav,
        stems=stems,
        cache_path=analysis_path,
        skip_if_exists=skip_if_exists,
    )

    return {
        "track_dir": track_dir,
        "input_wav": input_wav,
        "stems": stems,
        "analysis": analysis,
    }
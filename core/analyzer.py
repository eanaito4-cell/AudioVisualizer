from pathlib import Path
import librosa
import numpy as np
import soundfile as sf


def analyze_track(
    input_wav: str | Path,
    stems: dict[str, str | Path],
    cache_path: str | Path,
    hop_length: int = 512,
    n_fft: int = 2048,
    skip_if_exists: bool = True,
) -> dict:
    """
    元音源と分離済み4音源から波形・スペクトラム・スペクトログラム・
    BPM/オンセット・ピッチ等の特徴量を抽出し、.npz にキャッシュして返す。
    """
    out_file = Path(cache_path)
    if skip_if_exists and out_file.exists():
        with np.load(out_file, allow_pickle=True) as data:
            return {k: data[k] for k in data.files}

    out_file.parent.mkdir(parents=True, exist_ok=True)

    # 元音源（ステレオ保持）
    stereo_y, sr = sf.read(str(input_wav), always_2d=True)
    stereo_y = stereo_y.T.astype(np.float32)  # shape: (2, samples)
    mono_y = np.mean(stereo_y, axis=0)

    # スペクトログラム（STFT振幅）と周波数軸
    stft_mag = np.abs(librosa.stft(mono_y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(
        np.arange(stft_mag.shape[1]), sr=sr, hop_length=hop_length
    )

    # BPM とオンセット強度（リズム系ビジュアライザー用）
    onset_env = librosa.onset.onset_strength(y=mono_y, sr=sr, hop_length=hop_length)
    tempo, _ = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length
    )
    tempo_val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) > 0 else 0.0

    result: dict[str, np.ndarray] = {
        "sr": np.array(sr, dtype=np.int32),
        "hop_length": np.array(hop_length, dtype=np.int32),
        "duration": np.array(len(mono_y) / sr, dtype=np.float32),
        "tempo": np.array(tempo_val, dtype=np.float32),
        "times": times.astype(np.float32),
        "freqs": freqs.astype(np.float32),
        "master_left": stereo_y[0].astype(np.float32),
        "master_right": stereo_y[1].astype(np.float32),
        "master_mono": mono_y.astype(np.float32),
        "master_spec": stft_mag.astype(np.float32),
        "onset_env": onset_env.astype(np.float32),
    }

    # 分離済み4音源ごとの波形・スペクトログラム
    for stem_name, stem_path in stems.items():
        y_stem, _ = librosa.load(str(stem_path), sr=sr, mono=True)
        spec_stem = np.abs(librosa.stft(y_stem, n_fft=n_fft, hop_length=hop_length))
        result[f"{stem_name}_mono"] = y_stem.astype(np.float32)
        result[f"{stem_name}_spec"] = spec_stem.astype(np.float32)

    np.savez_compressed(out_file, **result)
    return result
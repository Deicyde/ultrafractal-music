#!/usr/bin/env python3
"""
Quick exploratory audio analysis for fractal sync.
Prints tempo, beat count, beat timestamps, energy curve summary.
"""
import sys
from pathlib import Path
import numpy as np
import librosa


def analyze(path: Path) -> dict:
    print(f"Loading {path.name}...")
    y, sr = librosa.load(str(path))
    duration = len(y) / sr

    # Tempo + beat tracking
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # Onsets (every percussive transient — denser than beats)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames")
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)

    # RMS energy curve (perceived loudness over time)
    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Find big energy peaks (potential drops / breakdowns)
    rms_peaks_idx = librosa.util.peak_pick(rms, pre_max=20, post_max=20,
                                             pre_avg=40, post_avg=40,
                                             delta=rms.mean() * 0.5, wait=int(sr/hop_length))
    rms_peaks_times = rms_times[rms_peaks_idx] if len(rms_peaks_idx) else np.array([])

    # Spectral centroid (brightness/timbre)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]

    # 8-band spectrum analysis: each band's energy over time
    # Bands roughly correspond to standard EQ regions
    band_edges_hz = [40, 80, 200, 500, 1200, 3000, 6000, 12000, 20000]   # 9 edges = 8 bands
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr)
    band_energies = []
    for lo, hi in zip(band_edges_hz[:-1], band_edges_hz[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            band_e = S[mask, :].sum(axis=0)
        else:
            band_e = np.zeros(S.shape[1])
        band_energies.append(band_e)
    band_energies = np.array(band_energies)   # shape (8, n_frames)
    band_times = librosa.frames_to_time(np.arange(band_energies.shape[1]), sr=sr,
                                          hop_length=hop_length)

    return {
        "path": path,
        "sr": sr,
        "duration": duration,
        "tempo": float(tempo) if np.isscalar(tempo) else float(tempo[0]),
        "beat_count": len(beat_times),
        "beat_times": beat_times,
        "onset_count": len(onset_times),
        "onset_times": onset_times,
        "rms": rms,
        "rms_times": rms_times,
        "rms_peak_times": rms_peaks_times,
        "centroid_mean": float(centroid.mean()),
        "centroid_max": float(centroid.max()),
        "band_energies": band_energies,
        "band_times": band_times,
        "band_edges_hz": np.array(band_edges_hz),
    }


def report(d: dict) -> None:
    print(f"\n=== {d['path'].name} ===")
    print(f"Duration:           {d['duration']:.2f} s  ({d['duration']/60:.2f} min)")
    print(f"Sample rate:        {d['sr']} Hz")
    print(f"Tempo (BPM):        {d['tempo']:.1f}")
    print(f"Beats detected:     {d['beat_count']}")
    print(f"Onsets detected:    {d['onset_count']}  (every percussive hit)")
    print(f"Spectral centroid:  mean={d['centroid_mean']:.0f} Hz, max={d['centroid_max']:.0f} Hz")

    print(f"\nBeat density: {d['beat_count'] / d['duration']:.2f} beats/sec  "
          f"=> ~{60 * d['beat_count'] / d['duration']:.1f} BPM (computed from count)")

    print(f"\nFirst 8 beats:  {[f'{t:.2f}' for t in d['beat_times'][:8]]}")
    print(f"Last  8 beats:  {[f'{t:.2f}' for t in d['beat_times'][-8:]]}")

    if len(d['rms_peak_times']):
        print(f"\nEnergy peaks (potential drops/builds):")
        for t in d['rms_peak_times']:
            mins = int(t // 60)
            secs = t % 60
            print(f"  {mins:02d}:{secs:05.2f}")
    else:
        print("\nNo prominent energy peaks detected (uniform loudness).")

    print(f"\nRMS quartiles (loudness distribution):")
    q = np.percentile(d['rms'], [10, 25, 50, 75, 90])
    print(f"  10%={q[0]:.4f}   25%={q[1]:.4f}   50%={q[2]:.4f}   "
          f"75%={q[3]:.4f}   90%={q[4]:.4f}")

    # In-tick form (UF time ticks are 4800/sec)
    ticks_per_sec = 4800
    print(f"\nIn UF time ticks (4800/sec):")
    print(f"  Total animation length: {int(d['duration'] * ticks_per_sec)} ticks")
    print(f"  First 4 beats (ticks):  {[int(t * ticks_per_sec) for t in d['beat_times'][:4]]}")


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "song.wav").expanduser()
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    d = analyze(path)
    report(d)

    # Save analysis for downstream tools (avoid re-running librosa each time)
    out_path = path.with_suffix(".analysis.npz")
    np.savez(out_path,
             beat_times=d['beat_times'],
             onset_times=d['onset_times'],
             rms=d['rms'],
             rms_times=d['rms_times'],
             rms_peak_times=d['rms_peak_times'],
             tempo=d['tempo'],
             duration=d['duration'],
             band_energies=d['band_energies'],
             band_times=d['band_times'],
             band_edges_hz=d['band_edges_hz'])
    print(f"\nSaved analysis cache to {out_path}")
    print(f"  band_energies shape: {d['band_energies'].shape}")

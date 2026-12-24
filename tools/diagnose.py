"""Developer tool: explain what Quick Charter sees in one song.

    python tools\\diagnose.py "<audio file>" <cache_dir>
"""

import os
import sys
import tempfile

import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, notes, tempo  # noqa: E402
from qc import lead as leadmod  # noqa: E402
from qc.audio import SR  # noqa: E402
from qc.tempo import HOP  # noqa: E402
import quick_charter  # noqa: E402


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def main():
    path, cache = sys.argv[1], sys.argv[2]
    full = audio.load_audio(path)
    duration = full.shape[1] / audio.SR_FULL
    stems = audio.separate(full, cache_dir=cache, cache_key=audio.file_key(path))
    print("duration %.1fs" % duration)
    print("stem loudness (rms): " + "  ".join("%s %.4f" % (k, rms(v)) for k, v in stems.items()))
    ld = leadmod.build_lead(stems, os.environ.get("QC_FOLLOW", "auto"))
    segments = ld.segments
    print("charting:", leadmod.describe(segments))
    print("sections:", [(round(a), round(b), s) for a, b, s in segments])

    # activity per 5 s window for each stem, in dB below the mix
    win = 5 * SR
    print("\nper 5s: stem level relative to mix (dB); '.' = silent")
    names = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    print("  time  " + " ".join("%7s" % n for n in names))
    for start in range(0, len(stems["mix"]) - win // 2, win):
        m = rms(stems["mix"][start:start + win]) + 1e-9
        row = []
        for n in names:
            r = rms(stems[n][start:start + win]) / m
            row.append("%7s" % ("." if r < 0.03 else "%.0f" % (20 * np.log10(r))))
        print("%5.0fs  " % (start / SR) + " ".join(row))

    tm, info = tempo.build_tempo_map(stems, duration)
    print("\ntempo info:", info, " median bpm %.1f" % tm.median_bpm())
    changes = tm.tempo_changes()
    print("tempo changes:", len(changes), " range %.1f - %.1f" % (min(b for _, b in changes), max(b for _, b in changes)))
    for src_name in ("drums", "mix"):
        oenv = librosa.onset.onset_strength(y=stems[src_name], sr=SR, hop_length=HOP, aggregate=np.median)
        t_est = librosa.feature.tempo(onset_envelope=oenv, sr=SR, hop_length=HOP)[0]
        _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units="time", trim=False)
        ibi = np.diff(beats)
        print("%-6s global tempo estimate %.1f, beat_track median %.1f, IBI spread (std/median) %.3f" % (
            src_name, t_est, 60 / np.median(ibi), np.std(ibi) / np.median(ibi)))

    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "lead.wav")
        import soundfile as sf
        sf.write(wav, ld.pitch_audio, SR)
        tracks, sp, stats = notes.chart_lead(ld.audio, stems["mix"], wav, tm, source_at=ld.source_at, has_bass=ld.has_bass,
                                             steady=bool(info.get("steady")), parts=ld.parts, drums=stems["drums"],
                                             stems=stems)
    exp = tracks["Expert"]
    t = np.array([float(tm.pos_to_time(n[0])) for n in exp])
    print("\nexpert notes:", len(exp), stats)
    gaps = np.diff(np.concatenate([[0], t, [duration]]))
    print("gaps over 4s: " + ", ".join("%.0f-%.0fs" % (a, a + g) for a, g in zip(np.concatenate([[0], t]), gaps) if g > 4))
    hist, edges = np.histogram(t, bins=np.arange(0, duration + 10, 10))
    print("notes per 10s: " + " ".join(str(h) for h in hist))


if __name__ == "__main__":
    main()

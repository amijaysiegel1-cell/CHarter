"""Which instrument each note is played on, for songs whose chart mixes instruments.

A rap chart isn't one instrument: human charters put about a third of the notes on the drums, a fifth on the
rapper's flow, and the rest on the 808s and the beat's melody (measured on ~200 human hip-hop charts). The
lead picker (qc\\lead.py) follows one part at a time, so in a beat section every note used to get the 808's
pitch, and frets couldn't follow the flow or the hook. Here each note in a section without guitar gets the
pitch of the instrument that actually hits at that moment: the voice, the synths/keys, or the 808s. Drum
hits stay drum hits.
"""

import numpy as np

from .audio import SR
from . import tempo

PITCHED = ("vocals", "other", "piano", "bass")   # instruments whose notes a combined chart can follow
ALL = PITCHED + ("drums",)
AUDIBLE_DB = -20.0     # a stem this far below the mix doesn't count at that moment
RMS_HOP = 512
WIN = (-0.03, 0.05)    # seconds around a note where its instrument's attack is looked for


class Voices:
    def __init__(self, stems, pitch_notes):
        """stems: {name: audio}; pitch_notes(name, audio) -> pitch-tracker notes (start, end, midi, amp)."""
        import librosa
        mix_rms = librosa.feature.rms(y=stems["mix"], frame_length=2048, hop_length=RMS_HOP)[0] + 1e-6
        self.env, self.rel, self.notes = {}, {}, {}
        for name in ALL:
            y = stems.get(name)
            if y is None or not len(y) or float(np.sqrt(np.mean(np.square(y[::8], dtype=np.float64)))) < 1e-4:
                continue
            r = librosa.feature.rms(y=y, frame_length=2048, hop_length=RMS_HOP)[0]
            m = min(len(r), len(mix_rms))
            self.rel[name] = 20 * np.log10((r[:m] + 1e-6) / mix_rms[:m])
            self.env[name] = tempo.attack_envelope(y)
            if name in PITCHED:
                self.notes[name] = pitch_notes(name, y)

    def voice_at(self, t):
        """The instrument attacking hardest at time t among the ones loud enough to hear, or None."""
        best, best_v = None, 0.15
        a = max(0, int((t + WIN[0]) * SR / tempo.FINE_HOP))
        b = max(a + 1, int((t + WIN[1]) * SR / tempo.FINE_HOP))
        f = int(t * SR / RMS_HOP)
        for name, env in self.env.items():
            rel = self.rel[name]
            if not (0 <= f < len(rel)) or rel[f] < AUDIBLE_DB or a >= len(env):
                continue
            v = float(env[a:b].max())
            if v > best_v:
                best, best_v = name, v
        return best

    def apply(self, events, source_at):
        """Give each note outside guitar sections the pitch of the instrument it's played on.
        Returns how many notes changed instrument, per instrument."""
        from .notes import Event, _attach_pitch
        changed = {}
        for ev in events:
            if source_at is not None and source_at(ev.t) == "guitar":
                continue
            v = self.voice_at(ev.t)
            if v not in self.notes or not len(self.notes[v]):
                continue
            tmp = Event(ev.t, ev.s)
            _attach_pitch(tmp, self.notes[v], None)
            if tmp.pitch is None:
                continue
            ev.pitch, ev.pcs, ev.interval, ev.end = tmp.pitch, tmp.pcs, tmp.interval, tmp.end
            if ev.src == "drum":
                ev.src = "onset"
            changed[v] = changed.get(v, 0) + 1
        return changed

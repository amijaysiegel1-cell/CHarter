"""Note-onset network: listens to the separated instruments and predicts, frame by frame (86 per second),
how likely a human charter is to put an Expert guitar note there. Trained on human Clone Hero charts
(tools\\cnn.py); the note picker uses its output as extra evidence for each candidate."""

import numpy as np

from .audio import SR

CHANNELS = ("mix", "guitar", "bass", "drums", "other", "piano", "vocals")
HOP = 256                       # 22050 / 256 = 86.13 frames per second
FPS = SR / HOP
N_FFT = 1024
N_MELS = 64
Q_OFFSET, Q_SCALE = 9.3, 16.0   # log-mel <-> uint8 (keeps the training cache small)

_mel_fb = {}


def _torch():
    import torch
    return torch


def mel_frames(stems, device=None):
    """{name: mono float audio at SR} -> uint8 log-mel, shape (len(CHANNELS), N_MELS, frames)."""
    torch = _torch()
    import librosa
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in _mel_fb:
        fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=30, fmax=SR / 2)
        _mel_fb[device] = torch.tensor(fb, dtype=torch.float32, device=device)
    n = len(stems["mix"])
    out = []
    win = torch.hann_window(N_FFT, device=device)
    for name in CHANNELS:
        a = stems.get(name)
        x = torch.zeros(n, device=device) if a is None else torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)
        spec = torch.stft(x, N_FFT, HOP, window=win, center=True, return_complex=True).abs()
        mel = torch.log(_mel_fb[device] @ spec + 1e-4)
        out.append(torch.clamp((mel + Q_OFFSET) * Q_SCALE, 0, 255).to(torch.uint8).cpu().numpy())
    return np.stack(out)


def decode(q):
    return q.astype(np.float32) / Q_SCALE - Q_OFFSET


ARCHS = {
    # the original network (Dec 8): about 0.3 M weights
    "small": {"widths": [32, 32, 64, 64], "proj": 128, "gru": 96, "layers": 1, "dropout": 0.0},
    # Dec 9: wider convolutions and a two-layer recurrent part, for the much larger compact-harvest set
    "big": {"widths": [48, 48, 96, 96, 128], "proj": 192, "gru": 128, "layers": 2, "dropout": 0.2},
    # Dec 20: wider again, for the second harvest (about twice the songs)
    "huge": {"widths": [64, 64, 128, 128, 192], "proj": 256, "gru": 192, "layers": 2, "dropout": 0.25},
}


def build_net(arch="small"):
    torch = _torch()
    nn = torch.nn
    cfg = ARCHS[arch] if isinstance(arch, str) else dict(arch)

    class Net(nn.Module):
        def __init__(self, c=len(CHANNELS), m=N_MELS):
            super().__init__()
            self.bn0 = nn.BatchNorm2d(c)

            def block(i, o, pool):
                layers = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
                return layers + ([nn.MaxPool2d((2, 1))] if pool else [])
            w = cfg["widths"]
            layers, prev = [], c
            for j, o in enumerate(w):                       # pool frequency after every block but the first,
                layers += block(prev, o, 0 < j <= 3)        # three times in all (64 bands -> 8)
                prev = o
            self.conv = nn.Sequential(*layers)
            self.proj = nn.Linear(w[-1] * (m // 8), cfg["proj"])
            self.drop = nn.Dropout(cfg.get("dropout", 0.0))
            self.gru = nn.GRU(cfg["proj"], cfg["gru"], num_layers=cfg.get("layers", 1), batch_first=True,
                              bidirectional=True, dropout=cfg.get("dropout", 0.0) if cfg.get("layers", 1) > 1 else 0.0)
            self.out = nn.Linear(2 * cfg["gru"], 1)

        def forward(self, x):                       # x: (batch, channels, mels, frames)
            h = self.conv(self.bn0(x))
            b, c, m, t = h.shape
            h = self.drop(torch.relu(self.proj(h.permute(0, 3, 1, 2).reshape(b, t, c * m))))
            h, _ = self.gru(h)
            return self.out(h).squeeze(-1)          # (batch, frames) logits

    return Net()


def predict_q(nets, q, device=None):
    """Frame probabilities from uint8 log-mel (averaged over the given networks)."""
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(decode(q))[None].to(device)
    probs = []
    with torch.no_grad():
        for net in nets:
            net.to(device).eval()
            chunks = []
            step, pad = 4096, 128                  # long songs in overlapping pieces (memory)
            n = x.shape[-1]
            for a in range(0, n, step):
                lo, hi = max(0, a - pad), min(n, a + step + pad)
                p = torch.sigmoid(net(x[..., lo:hi]))[0].cpu().numpy()
                chunks.append(p[a - lo: a - lo + min(step, n - a)])
            probs.append(np.concatenate(chunks))
    return np.mean(probs, axis=0)


_nets = {}


def load_nets(states, device=None):
    torch = _torch()
    key = id(states)
    if key not in _nets:
        _nets[key] = [net_from_state(st) for st in states]
    return _nets[key]


def net_from_state(st):
    """A network from a saved state dict; the "_arch" entry (absent in Dec 8 networks) names its shape."""
    torch = _torch()
    import json
    st = dict(st)
    arch = st.pop("_arch", None)
    net = build_net(json.loads(arch) if isinstance(arch, str) else "small")
    net.load_state_dict({k: torch.as_tensor(v) for k, v in st.items()})
    return net


def state_with_arch(net, arch):
    import json
    st = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    st["_arch"] = json.dumps(ARCHS[arch] if isinstance(arch, str) else arch)
    return st


CNN_NAMES = ["cnn_at", "cnn_max2", "cnn_max5", "cnn_peak", "cnn_rel"]


def candidate_features(t, prob):
    """Per candidate: the network's score at its frame, the best score within +-2 and +-5 frames,
    whether a local peak sits within +-2 frames, and the score against the best in the surrounding second."""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros((len(t), len(CNN_NAMES)), dtype=np.float32)
    if not len(t) or not len(prob):
        return out
    n = len(prob)
    f = np.clip(np.round(t * FPS).astype(int), 0, n - 1)
    from scipy.ndimage import maximum_filter1d
    m2 = maximum_filter1d(prob, 5)
    m5 = maximum_filter1d(prob, 11)
    m1s = maximum_filter1d(prob, int(FPS) | 1)
    peak = (prob >= maximum_filter1d(prob, 3)) & (prob > 0.05)
    peak_near = maximum_filter1d(peak.astype(np.float32), 5)
    out[:, 0] = prob[f]
    out[:, 1] = m2[f]
    out[:, 2] = m5[f]
    out[:, 3] = peak_near[f]
    out[:, 4] = m2[f] / np.maximum(1e-3, m1s[f])
    return out

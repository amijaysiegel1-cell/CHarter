# Training CHarter's models

CHarter ships with trained models in `qc/`, so you only need this to improve them. Everything here runs from
the project folder with `.venv\Scripts\python.exe`. A graphics card with 8 GB is enough. Run one GPU job at a
time: two jobs on the same card slow each other down by far more than double.

## The rule: honest scores only
A new model replaces the installed one **only if it scores better on songs it never trained on**.
`tools/score_library.py` charts every human-charted song in your own Clone Hero library from its audio and
compares the result with the human chart. Every download tool skips those songs, so they stay unseen.

## Data
| folder | what | made by |
|---|---|---|
| `training/harvest` | network input only (log-mel spectrogram of the split instruments, ~8 MB a song) + chart | `tools/harvest.py` |
| `training/cache` | split instruments (FLAC) + chart, for the note picker and fret model | `tools/fetch_charts.py` + `tools/dataset.py` |
| `training/testcache` | your library's human-charted songs, split once for scoring | `tools/score_library.py` |

```
python tools\harvest.py training\harvest --max-gb 28 --max-songs 4000 --exclude-cache training\cache training\testcache
python tools\fetch_charts.py downloads --max-songs 450 --exclude-cache training\cache training\testcache
python tools\dataset.py training\cache downloads
python tools\compact_stems.py training\cache        (optional: halves the size of old .npz stem caches)
```

The harvest streams packages: it downloads one, splits it on the GPU, keeps the spectrogram and the chart, and
deletes the package. It runs at about 400 songs an hour. It skips songs it already has, so you can stop and
resume it. To pause it, put an empty file named `PAUSE` in the harvest folder; to stop it, a file named `STOP`.

## 1. The listening network (`qc/onsetnet.py`)
```
python tools\cnn.py prep training\cache
python tools\cnn.py timemajor training\cache training\harvest
python tools\cnn.py train training\cache --train-only training\harvest --arch big --aug --fold 0 --out f0.pt
python tools\cnn.py train training\cache --train-only training\harvest --arch big --aug --fold 1 --out f1.pt
python tools\cnn.py train training\cache --train-only training\harvest --arch big --aug --fold -1 --out full.pt
```
- `--arch big` is a wider CRNN (5 conv blocks, 2-layer GRU).
- `--aug` adds gain, per-instrument gain, instrument dropout, and time and frequency masks.
- `--train-only` adds songs that are used for training but never for scoring, such as the harvest.
- `timemajor` stores each spectrogram frames-first (`<key>_melT.npy`). Training reads random 6-second crops, and stored instrument-first a crop is about 450 scattered reads; frames-first it is one. On this PC that took the data loader from 274 s to 12 s per epoch. Batches are also built in background threads (`--workers`), so the graphics card doesn't wait for the disk. Run it again after harvesting more songs.

`f0.pt` and `f1.pt` each train on half the scored songs (plus the harvest) and are scored on the other half.
`full.pt` trains on everything; it is the one that ends up inside the note picker.

On 2026-12-09 the big network with the harvested songs scored note F1 0.784 / 0.783 on every held-out song of
each half, against 0.763 / 0.761 for the earlier small one. With the frames-first loader, an epoch of 500
batches took 33 s, with no time spent waiting for data.

## 2. The note picker (`qc/picker.py`)
```
python tools\cnn.py feats training\cache --nets f0.pt f1.pt --version v4m
python tools\learn.py extract training\cache --mix --cnn 0.10
python tools\cnn.py feats training\cache --nets f0.pt f1.pt --version v4mc10
python tools\learn.py train training\cache --version v4mc10 --cnn full.pt --save
```
- `feats` gives every song the listening network's scores from the fold network that never saw it, so its
  proposals are as imperfect while training as on a new song.
- `extract --mix --cnn 0.10` takes onsets in the split instruments and the full mix as candidate notes, plus
  the network's own peaks above 0.10.
- `train --cnn full.pt` stores the full network inside `picker_model.pkl`, which uses it when charting.

Training uses 5-fold cross-validation grouped by song, so no song is in both training and testing. The
installed picker scores mean F1 0.777 on held-out songs (638 songs) and 0.772 end to end on the 25 library
songs.

## 3. Frets and held notes (`qc/fretnet.py`)
```
python tools\frets.py extract training\cache
python tools\frets.py train training\cache --train-only training\harvest --folds 5 --only-fold 0 --attn 4 --crop 512 --seeds 2
python tools\frets.py train training\cache --train-only training\harvest --folds 1 --attn 4 --crop 512 --seeds 2 --w-move 2 --sus-bias -1 --save --save-path new_frets.pt
```
- The first `train` scores the design on songs it never saw; the second trains the model to ship, on every song.
- `--seeds 2` trains two networks and averages them.
- `--train-only training\harvest` adds the harvested songs that were kept with fret rows (`harvest.py --fret-features`).

## 4. Hard / Medium / Easy (`qc/reduce.py`)
```
python tools\reduce_train.py training\cache training\harvest --save
```
Training needs only the charts. It reports keep-F1, note count and exact frets against the human's own lower
difficulties, for the rules and for the model, and keeps the rules' frets for any difficulty where they score
higher.

## 5. Score end to end
```
python tools\score_library.py                                  the installed models and settings
python tools\score_library.py --model new_picker.pkl           a candidate picker
python tools\score_library.py --fret-model new_frets.pt        a candidate fret model
python tools\score_library.py --reduce-model new_reduce.pkl    a candidate Hard/Medium/Easy model
python tools\score_library.py --variant name:key=v,key=v       also score other settings (qc/notes.py SETTINGS)
python tools\score_library.py --set key=v --lower-all          settings for every run; lower difficulties for every run
```
Install a candidate (copy it over the file in `qc/`) only if it scores higher. Keep the old file as a backup.
Besides note F1, contour, chords and held notes, it reports **beat lines** (how well the chart's beat grid
matches the human's; half or double tempo scores low) and **hopoOK** (how often a note is a hammer-on in
both charts).

Hide the graphics card from a job with `set CUDA_VISIBLE_DEVICES=-1`. An empty value does not hide it on
Windows.

## 2026-12-20 results (25 library songs, end to end)
| change | note F1 | contour | installed? |
|---|---|---|---|
| notes = the listening network's own peaks (`net_pick`), not the picker's choice | 0.772 -> 0.775 | 0.607 -> 0.597 | yes |
| no forced riff patterns (`repeat_sim 0`, `repeat_rhythm 0`) | 0.775 -> **0.829** (better on 21, worse on 1) | 0.597 -> 0.627 | yes |
| fret model as an averaged pair (`frets.py --seeds 2`) | 0.776 | 0.597 | no: a wash end to end |
| learned half/double tempo (`qc/octave.py`, `tools/octave_train.py`) | same | same | no: fixed 3 songs' tempo, broke 3 |
| learned hammer-on flags (`qc/hopo.py`, `tools/hopo_train.py`) | same | same | no: never beat Clone Hero's own rule |

On fold 0 (344 songs) the network designs scored: big 0.784, big with 60 epochs 0.781, `huge` 0.773, 12-second
clips 0.761, and the average of two big networks 0.786. More data helps all models a little (about +0.5 F1
per doubling for the network, +1.4 contour for the fret model on held-out songs). `tools/harvest.py
--fret-features` also keeps the fret model's training rows (about 0.4 MB a song), so harvested songs can
train it too (`frets.py train ... --train-only training\harvest`).

## 2026-12-22 results (everything trained on all 1,850 harvested songs)
| change | result | installed? |
|---|---|---|
| fret model: an averaged pair, 657 songs + 324 harvested ones | contour 0.627 -> **0.646** on the 25 library songs (better on 15, worse on 7), note F1 the same; 0.556 on held-out songs (0.550 for the pair without the harvest, 0.531 for one network) | yes |
| listening network: average of two new ones | note F1 0.829 -> 0.826 | no |
| listening network: the installed one + the two new ones | 0.829 -> 0.830, contour 0.627 -> 0.620, 3x the work | no: a tie |
| Hard/Medium/Easy retrained on 747 songs instead of 397 | from CHarter's own Expert, 40 never-seen songs, old and new recipe: Hard 0.713 / 0.713, Medium 0.671 / 0.661, Easy 0.548 / 0.554 | no: a tie |

The same 40 songs settled whether the learned Hard/Medium/Easy is worth having on CHarter's own Expert, not only
on human ones: 0.713 / 0.661 / 0.554 against 0.705 / 0.643 / 0.554 for the rules. It stays on.

The note network has stopped gaining from more songs of the same kind. The fret model still gains, so if you
harvest more, use `--fret-features`.

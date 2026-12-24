# CHarter

**Clone Hero + charter.** CHarter turns songs on your PC (mp3, flac, ogg, opus, wav, m4a…) into playable
[Clone Hero](https://clonehero.net) charts, and comes with a studio to edit them, watch them played in 3D, and
customize how Clone Hero itself looks.

It makes automatic charts, not human ones: the rhythm should feel right, but expect some odd notes. The note,
fret and difficulty models were trained on community charts, and every model was installed only after it beat
the one before it on songs it had never seen.

> Windows only for now. An NVIDIA graphics card makes charting several times faster, but it also works without one.

![CHarter Studio playing an auto chart in 3D](docs/img/studio-3d.png)

---

## Install

1. Open the [latest release](https://github.com/amijaysiegel1-cell/CHarter/releases/latest), download
   **Source code (zip)** under *Assets* (that's the whole app), and **extract all of it** to a folder you'll keep, for example `C:\CHarter`.
2. Double-click **`setup.bat`** in that folder and answer its questions. It installs what's missing:
   - **Python 3.11**, if you don't have it (it asks first);
   - a private Python environment in `.venv`, with ffmpeg included, so nothing else on your PC changes;
   - the PyTorch build that fits your PC. With an NVIDIA card that's about 2.5 GB to download; without one it
     picks a much smaller, processor-only build.
3. When it says *CHarter is ready*, open **`CHarter Studio.bat`** or the desktop shortcut it offers to make.

Windows may say "Windows protected your PC", because CHarter's launchers aren't signed. Click *More info*, then
*Run anyway*. The launchers are short text files, so you can read them first (right-click > Edit).

**Something wrong?** Run **`Check setup.bat`**: it lists everything CHarter needs, what's missing and how to fix
it. The Studio shows the same list under *Tools > About CHarter and setup check*. Running `setup.bat` again is
always safe.

**Updating:** extract the new version over the old folder and run `setup.bat` again. Your charts and settings stay.
**Uninstalling:** delete the folder. Your charts are in Clone Hero's own Songs folder.

## Use

| | |
|---|---|
| **`CHarter.bat`** | Double-click and pick songs, or drag songs (or a whole folder) onto it. A song takes 30–60 s with an NVIDIA card, about 5 minutes without. |
| **`CHarter Studio.bat`** | Opens the Studio app window: library, editor, 3D view, Clone Hero customization. |

New charts go to `Documents\Clone Hero\Songs\Auto Charts`. In Clone Hero, scan your songs; they show
**CHarter (auto)** as the charter.

---

## Features

### Charting
- **Instrument splitting**: Demucs splits each song into guitar, bass, drums, vocals, piano and other.
- **Picks the part to chart**: guitar if there is one, else piano/keys or synths. "Chart this part" in the
  Studio lets you pick guitar, bass, keys, synths, vocals or "the beat" (808s + drums) instead.
- **Tempo map** from the beat, so notes line up with the song and Clone Hero's beat lines.
- **Learned note timing**: a neural network trained on thousands of human Clone Hero charts listens to the
  split instruments and marks where a human would put a note (`qc/onsetnet.py`). Its peaks become the notes,
  at its own times. Onset and pitch detection (Spotify's Basic Pitch) tell each note what it sounds like.
  The older note picker (`qc/picker.py`), which chooses among detected onsets, is still there as a setting
  (`--set net_pick=0`).
- **Learned frets and held notes**: a fret model (`qc/fretnet.py`) picks the frets and sustains a human
  charter would. Rules handle chords. (Forcing every repeat of a riff onto one fret pattern and rhythm is
  still available, `--set repeat_sim=0.9`, but it is off: with the network's notes it cost accuracy.)
- **Learned Hard/Medium/Easy** (`qc/reduce.py`): for every Expert note, a model trained on human charts
  decides whether a human keeps it on each lower difficulty and which frets it gets there. A song-level guard
  keeps the note count close to what humans use in songs that dense. If the model is missing it falls back to
  rules.
- **Star power** phrases, **practice sections**, a short lead-in so the first note isn't instant.
- **Repeatable**: the same song file always gives the same chart, so re-charting a song only changes what
  you changed.
- **Repetitive-part fills**: where a song loops and the chart would be one note per beat, adds 8th notes on a
  moving fret pattern (or a steady held pulse), the same on every repeat.
- **Drums, bass and keys (optional)**: with [OCTAVE](https://github.com/opria123/octave) installed, CHarter
  can also run STRUM, its open-source charter. It uses CHarter's own split instruments and beat grid, so all
  parts line up, and drums come out as pro drums.
- **Song details**: title, artist, album, year and genre come from the file's tags. What's missing is looked up
  online, and a title and artist that are the wrong way round in the file name are swapped back.
- **Album covers**: from the song file's own art, or looked up online by artist and title (Deezer, then
  Apple's iTunes Search; only the artist and title are sent).
- **Background video**: `video.webm` for each song that has a cover: the cover pulses on every beat over a
  drifting blurred copy, with the song's spectrum, in the cover's colors. (Without an NVIDIA card it's drawn
  smaller, at 15 frames a second, so it doesn't take long.)
- **Song highway**: `highway.png` for each song that has a cover, made from it (see Customize below).

### Studio
![The track editor: highway, waveform, minimap and the inspector](docs/img/studio-editor.png)

- **Library**: Auto Charts or every chart in your Songs folder. Search, sort (added, edited, title, artist,
  album, year, length), group by artist, album or genre, and switch between list and grid views.
- **Track editor**: the highway scrolls with the waveform. Use Expert/Hard/Medium/Easy tabs and
  Guitar/Bass/Keys/Drums buttons, with draw/select/erase tools and a piano-roll view (R). There are speed,
  volume, claps and metronome controls.
- **Older versions** (File menu): CHarter keeps the last 30 versions of every chart. Look at one and bring it back.
- **Charting queue**: add many songs at once, and cancel or retry any of them.
- **Song details** (Song tab): look up album, year and genre, or swap the title and artist.
- **Recycle Bin** (File menu): remove a chart without opening Explorer. You can restore it from Windows.
- **Settings**: lighter, normal or busier charts; graphics card or processor; background videos, song highways
  and online lookups on or off; how much disk space split songs may use.
- **Always up to date**: the version chip at the top right says when CHarter's files changed and restarts it for you.

  Keys in the editor:

  | key | action | key | action |
  |---|---|---|---|
  | click | add a note (Alt: open) | right-click | delete |
  | 1–5 / O | toggle a fret / open at the mouse | Delete | delete selected |
  | M T P [ ] | mirror, tap, star power, shorter/longer sustain | Ctrl+Z/Y | undo/redo |
  | Space | play | Ctrl+C/X/V | copy/cut/paste |
  | Ctrl+S | save | PgUp/PgDn | measures |

- **Re-chart** (Shift+R) has four modes:
  - *Remap frets*: new frets with the same timing.
  - *Re-chart notes*: the whole song, or only a selection.
  - *Fill repetitive parts*.
  - *Add drums, bass & keys*.
- **Update auto charts** (Tools menu): bring charts made with older versions up to the newest models, in the
  background. It can re-chart the guitar part, keeping the tempo map, sections, star power and
  drums/bass/keys, or only remake Hard/Medium/Easy. You pick the charts; ones you edited in the Studio start
  unticked. Every chart is backed up to `.qc_backups` first.
- **Edit with a prompt**: type a request, for example "make the chorus easier", "copy chorus 1 to chorus 3",
  "no open notes in the verse" or "add star power to the solo". Edits on Expert rebuild the lower
  difficulties. A built-in reader handles common requests. For any wording, paste your own Anthropic API key
  in Settings: it is stored only in `settings.json` on your PC, which is never committed.
- **3D view** (V): an autoplayer plays the chart on a 3D highway, with flames, sustains, score, multiplier and
  star power. The animated album cover is the background. F is full screen.
- **Watch it chart**: a live view of each step while a song charts: split instruments, the part it follows,
  the beat, the notes it hears, and the frets it picks. "How it was made" shows the same view afterwards.
- **Check** tab: a checklist before you share a chart. It covers:
  - missing song info, album cover, sections or star power;
  - empty difficulties;
  - sustains that end too close to the next note or are too short;
  - notes after the audio ends, and a first note that comes too early.

  It has one-click fixes where it can.
- **Publish to Bridge**: packs a chart as an `.sng` file for Chorus Encore.

### Customize Clone Hero (Studio menu: **Clone Hero**)
Everything is saved where Clone Hero looks for it (`Documents\Clone Hero\Custom`). Clone Hero doesn't let you
change the shape of notes and fret buttons, only their colors. CHarter never edits Clone Hero's own
`DefaultColors.ini`.

| Notes & buttons | Highway designer | Background |
|---|---|---|
| ![Color profile editor](docs/img/customize-colors.png) | ![Highway designer](docs/img/customize-highway.png) | ![Background designer](docs/img/customize-background.png) |

- **Notes & buttons**: color profiles for:
  - notes, held notes, fret buttons and their light, for each lane and open notes;
  - star power, hit flames and button rims.

  Presets include Neon, Pastel, Colorblind-safe, Fire & Ice, Monochrome and Gold & Black, or you can take
  colors from any album cover. Drums follow the guitar colors, and every color setting is editable under
  *advanced*. A live 3D preview plays notes with your colors. In Clone Hero, restart, press Start on your
  profile and pick **Color Profile**.
- **Highway / fretboard designer**: styles are wood fretboard, carbon fiber, neon grid, gradient, starfield,
  solid color, album art, or your own image. You can set tint, brightness, blur, lane lines, side rails and
  beat lines. Still highways are saved as 512×1024 PNG (Clone Hero's recommended size). Animated ones
  (pulsing glow, shimmer) are encoded as a VP8 video loop for *Video Highways*. Pick yours under your
  profile's **Highway**.
- **Song highways**: each auto chart gets its own highway made from its album cover, in one of four styles.
  Clone Hero uses it when *Song Highways* is on. You can make them for every auto chart, make one for a single
  song, or remove them all.
- **Background**: 1920×1080 pictures for behind the highway. Styles are a blurred album cover, an album wall
  made from your auto charts' covers, a gradient, a night sky, or your own picture, with brightness, blur and
  darker edges. They're saved to *Image Backgrounds*, and the preview shows the highway on top.
- **Song icon**: CHarter's logo as a song-list icon, so auto charts are easy to spot.

---

## Privacy and safety
CHarter runs on your PC. It goes online only to download its parts during setup, and to look up covers, song
details and new versions (only the artist and title are sent; you can turn this off in Settings). Prompts go to
Anthropic only if you add your own API key. The Studio is a local web page that only its own window can use:
requests from other websites and other computers are refused.

## Command line

```
.venv\Scripts\python.exe quick_charter.py "song.mp3" [--out FOLDER] [options]
  --cpu                 don't use the graphics card
  --debug               save qc_debug.json with details next to each chart
  --set KEY=VALUE       tuning override (see SETTINGS in qc/notes.py), e.g. --set learned_reduce=0
  --no-cover-lookup     don't look up album covers online
  --no-video            don't make the background video
  --no-highway          don't make the song highway
  --band                also chart drums, bass and keys with STRUM (needs OCTAVE)
  --follow PART         what to chart: auto, or one part (guitar, piano, other, bass, vocals, beat)

.venv\Scripts\python.exe -m qc.background [song folders] [--replace]    background videos for existing charts
.venv\Scripts\python.exe tools\score_library.py                         score CHarter against your human charts
```

`tools/score_library.py` charts every human-charted song in your library from its audio. It compares Expert
with the human chart using F1 (the share of notes within 60 ms of a human note), plus density, contour,
chords and sustains. It also compares Hard/Medium/Easy made by the rules and by the learned reducer.

## Training your own models
See [docs/TRAINING.md](docs/TRAINING.md). The tools download community charts from Chorus Encore, keep only
compact features (no audio), train the networks, and score every candidate model on held-out songs before it
replaces the installed one.

## Project layout
```
quick_charter.py     the charting pipeline (command line and CHarter.bat)
qc/                  audio, tempo, notes, picker, fret and difficulty models, covers, videos, customization
studio/              the Studio: server.py (local web server), web/ (the app), prompt.py, publish.py
tools/               training and scoring tools
```

## License
CHarter is released under the [MIT License](LICENSE).

## Credits
CHarter uses these open-source projects. Their licenses apply to them:

- [Demucs](https://github.com/facebookresearch/demucs) (MIT), for instrument separation.
- [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache-2.0), for pitch detection.
- [librosa](https://librosa.org) (ISC).
- [PyTorch](https://pytorch.org) (BSD).
- [scikit-learn](https://scikit-learn.org) (BSD).
- [mido](https://github.com/mido/mido) (MIT).
- [mutagen](https://github.com/quodlibet/mutagen) (GPL-2.0+), used to read song tags.
- [ffmpeg](https://ffmpeg.org).
- STRUM and OCTAVE by opria123 (MIT), as an optional add-on that isn't included here.

The models were trained on charts shared by the Clone Hero community on
[Chorus Encore](https://www.enchor.us). No charts or audio are included in this repository.

CHarter isn't affiliated with Clone Hero, Chorus Encore or OCTAVE.

# stemgrab

Give it a Spotify link and it saves four stems per track (vocals, drums, bass, other) as
tagged FLAC or Apple Lossless files in a folder you choose. Make that folder part of MEGA
and the stems reach your phone and iPad.

stemgrab lives in the Fableton repo, but it needs none of the rest of Fableton: no Node,
no browser app, no audio engine, no database.

```
~/Music/Stems/
└── Daft Punk/
    └── One More Time/
        ├── Daft Punk - One More Time (Vocals).flac
        ├── Daft Punk - One More Time (Drums).flac
        ├── Daft Punk - One More Time (Bass).flac
        └── Daft Punk - One More Time (Other).flac
```

Each stem is tagged so music apps file it properly: title "One More Time (Vocals)", the
original artists, album "One More Time [Stems]" with tracks 1 to 4, the original cover
art, and an estimated BPM and key.

## How it works

1. **spotdl** reads the track list from Spotify, finds each track on YouTube Music and
   downloads it with Spotify's tags and cover art. The audio comes from YouTube Music, not
   Spotify, so now and then a live version or a cover wins the search.
2. **Demucs** (`htdemucs_ft`) splits the track into four stems. It runs on the Apple
   Silicon GPU, an NVIDIA GPU, or the CPU (slow), whichever it finds.
3. **ffmpeg** encodes each stem and **mutagen** tags it. **librosa** estimates BPM and key.
4. Everything is built in a temporary folder. Only finished, tagged files are moved into
   the output folder. Running the same playlist again skips tracks that already have all
   four stems, so it only adds new ones.

## Requirements

- A Mac with Apple Silicon is what this is tested on. Linux or Windows with an NVIDIA GPU
  should work too. Without a GPU it still works, but each track takes several minutes.
- [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- ffmpeg: `brew install ffmpeg`
- spotdl: `uv tool install spotdl`
- Disk: about 2 GB for torch and the other Python packages, plus about 300 MB for the
  Demucs model, which downloads on the first run (cached in `~/.cache/huggingface`).
  Four FLAC stems take roughly 55 MB for a 4-minute track.

## Install

```bash
git clone https://github.com/fightmilk808/fableton.git
cd fableton/stemgrab
uv sync
```

## Use

```bash
uv run stemgrab "https://open.spotify.com/track/0DiWol3AO6WpXZgp0goxAV"
```

The argument can be a Spotify track, album or playlist link, search text
(`uv run stemgrab daft punk one more time`), or audio files and folders you already have.

| Option | What it does |
|---|---|
| `--out DIR` | Where stems go. Without it: `$STEMGRAB_OUT`, then `~/Music/Stems` |
| `--format alac` | Apple Lossless `.m4a` instead of FLAC |
| `--with-original` | Also save the full mix beside the stems |
| `--no-analysis` | Skip the BPM and key tags |
| `--device mps\|cuda\|cpu` | Force where Demucs runs (default: pick automatically) |
| `--timeout SECONDS` | Give up on a stuck spotdl call (default 300) |

On an M4 Mac a 4-minute track takes one to two minutes, longer on battery or while the Mac is
busy. BPM and key are estimates: tempo can come out at half or double the real value.

## Getting the stems onto your phone and iPad with MEGA

1. Install [MEGA Desktop](https://mega.io/desktop), sign in, and let it set up its sync
   folder (for example `~/MEGA`).
2. Make a folder inside it for stems, for example `~/MEGA/Stems`.
3. Point stemgrab at it, either each time:

   ```bash
   uv run stemgrab "<spotify link>" --out ~/MEGA/Stems
   ```

   or once for every run:

   ```bash
   echo 'export STEMGRAB_OUT="$HOME/MEGA/Stems"' >> ~/.zshrc
   ```

   (then open a new terminal window).
4. On your phone or iPad, open the MEGA app and go to Cloud drive, then Stems. Tap a file
   to play it, or download it or make it available offline to keep it on the device. If
   a player won't open FLAC, run stemgrab with `--format alac`: Apple Lossless plays on
   every Apple device.

Only finished audio files ever go into the sync folder. Downloads, Demucs's work files and
half-encoded files stay in your system's temporary folder. Each finished file is copied in
under a hidden `.name.part` name and renamed once it is complete, so MEGA never uploads
half a file. Keep the stemgrab folder itself (the code and its `.venv`) and the model
cache out of MEGA.

## When spotdl hangs

spotdl reads track details from Spotify through a login that every spotdl user shares, and
Spotify often rate-limits it. Spotify then answers "too many requests, come back in
24 hours" and spotdl waits without saying anything. stemgrab gives up after `--timeout`
seconds and tells you. To fix it for good, give spotdl your own free Spotify app:

1. Go to the [Spotify developer dashboard](https://developer.spotify.com/dashboard), sign
   in with your Spotify account and create an app. Any name works; for the redirect URI use
   `http://127.0.0.1:9900/`, and tick Web API.
2. Copy the app's Client ID and Client secret.
3. Run `spotdl --generate-config` once if `~/.spotdl/config.json` doesn't exist yet, then
   edit that file: set `"client_id"` and `"client_secret"` to your app's values and
   `"use_official_api"` to `true`.

## Tinkering

| File | What's in it |
|---|---|
| `src/stemgrab/cli.py` | The steps, in order, and the options |
| `src/stemgrab/fetch.py` | spotdl calls, and reading local files |
| `src/stemgrab/separate.py` | Demucs and the GPU choice |
| `src/stemgrab/tags.py` | Reading and writing tags (mutagen) |
| `src/stemgrab/output.py` | File names, the folder layout, encoding, the copy-then-rename |
| `src/stemgrab/analysis.py` | BPM and key (librosa) |

```bash
uv run pytest -q
```

The tests fake spotdl and Demucs, so they need ffmpeg but no network, GPU or model.

# Chesslapods

Chesslapods is a small Python project that turns chess games into audio and visuals. It includes tools to render WAVs, MP4s, and GIFs from PGN files.

## Quickstart

1) Create a virtual environment (optional but recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Audio (PGN -> sound)

Minimal command:

```bash
python sound_maker.py PGNs/your_game.pgn
```

Arguments:

- `pgn` (positional): PGN file path (relative to `PGNs/` is allowed)
- `--tempo`: seconds per move (default: `0.20`)
- `--out`: optional output audio path (default: `Outputs/<pgn_stem>.wav`)
- `--no-play`: do not play audio; only write file if `--out` is set
- `--no-write`: do not write audio; only play it unless `--no-play` is set

## GIF (PGN -> visual)

Minimal command:

```bash
python gif_maker.py PGNs/your_game.pgn
```

Arguments:

- `pgn` (positional): PGN file path (relative to `PGNs/` is allowed)
- `--tempo`: seconds per move (default: `0.20`)
- `--fps`: GIF playback fps (default: `30`)
- `--out-gif`: output GIF path (default: `Outputs/chesslapods.gif`)
- `--max-frames`: optional frame cap

## Video (PGN -> video)

Minimal command:

```bash
python video_maker.py PGNs/your_game.pgn
```

Arguments:

- `pgn` (positional): PGN file path
- `output` (positional, optional): output MP4 file path (default: `Outputs/<pgn_stem>.mp4`)
- `--tempo`: seconds per move (default: `0.30`)
- `--invert-pitches`: invert square-based pitch direction
- `--chiptune`: use a chiptune-style square wave and bitcrush
- `--fps`: video frames per second (default: `30`)
- `--preview`: show a live preview window
- `--no-premove-circles`: disable pre-move target circles

## Notes

- The scripts read PGNs from the `PGNs/` folder by default.
- Outputs are written to `Outputs/` by default.
- Video and MP3 output require `ffmpeg` installed on your system.
- Audio playback requires a working audio device/driver.

## Project layout

- `sound_maker.py` generates audio from PGN files.
- `gif_maker.py` renders a GIF visualization from a PGN.
- `video_maker.py` assembles visuals and audio into a video from a PGN.
- `PGNs/` contains a sample PGN file.
- `Outputs/` is where generated files go by default.
- `requirements.txt` lists Python dependencies.

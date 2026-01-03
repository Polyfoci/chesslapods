import argparse
import numpy as np
import sounddevice as sd
import chess.pgn
import soundfile as sf
import subprocess
from pathlib import Path

FS = 48000
PROJECT_ROOT = Path(__file__).resolve().parent
PGN_DIR = PROJECT_ROOT / "PGNs"
OUTPUT_DIR = PROJECT_ROOT / "Outputs"

PIECE_BASE = {  # piece families
    "P": 220.0,
    "N": 330.0,
    "B": 277.0,
    "R": 196.0,
    "Q": 165.0,
    "K": 110.0,
}

def hz(base, semis):
    return base * (2 ** (semis / 12.0))

def square_to_semitones(sq: int) -> int:
    # 0..63 -> 2 octaves
    return int((sq / 63) * 24)

def env_perc(n, fs, attack=0.003, release=0.06):
    a = int(fs * attack)
    r = int(fs * release)
    sustain = max(0, n - a - r)
    e = np.concatenate([
        np.linspace(0, 1, max(1, a), endpoint=False),
        np.ones(sustain),
        np.linspace(1, 0, max(1, r), endpoint=True),
    ])
    return e[:n]

def beep(freq, dur=0.10, amp=0.12, accent=1.0):
    n = int(FS * dur)
    t = np.arange(n) / FS
    x = np.sin(2 * np.pi * freq * t)
    x *= env_perc(n, FS)
    x *= (amp * accent)
    return x.astype(np.float32)

def resolve_pgn_path(pgn_arg):
    path = Path(pgn_arg)
    if path.is_file() or path.is_absolute():
        return path
    candidate = PGN_DIR / path
    if candidate.is_file():
        return candidate
    return path

def resolve_output_path(output_arg):
    path = Path(output_arg)
    if not path.is_absolute() and path.parent == Path("."):
        return OUTPUT_DIR / path
    return path

def write_audio(audio, out_path):
    out_path = Path(out_path)
    if out_path.suffix.lower() == ".mp3":
        tmp_wav = out_path.with_suffix(".wav")
        sf.write(tmp_wav, audio, FS, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), str(out_path)],
            check=True,
        )
        tmp_wav.unlink(missing_ok=True)
        return
    if out_path.suffix.lower() != ".wav":
        out_path = out_path.with_suffix(".wav")
    sf.write(out_path, audio, FS, subtype="PCM_16")


def play_pgn(path, tempo=0.20, out_path=None, play_audio=True, write_audio_file=True):
    pgn_path = resolve_pgn_path(path)
    if not pgn_path.is_file():
        raise FileNotFoundError(f"PGN not found: {pgn_path}")
    with open(pgn_path, "r", encoding="utf-8") as f:
        game = chess.pgn.read_game(f)

    board = game.board()
    chunks = []

    for mv in game.mainline_moves():
        piece = board.piece_at(mv.from_square)
        sym = piece.symbol().upper()
        capture = board.is_capture(mv)
        gives_check = board.gives_check(mv)

        board.push(mv)

        base = PIECE_BASE[sym]
        semis = square_to_semitones(mv.to_square)
        freq = hz(base, semis)

        accent = 1.7 if capture else 1.0
        dur = tempo * (0.7 if not gives_check else 0.9)

        chunks.append(beep(freq, dur=dur, amp=0.12, accent=accent))

    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

    if play_audio:
        sd.play(audio, FS)
        sd.wait()

    if write_audio_file and out_path:
        out_path = resolve_output_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_audio(audio, out_path)

def main():
    parser = argparse.ArgumentParser(description="Generate audio from a PGN file.")
    parser.add_argument("pgn", help="PGN file path (relative to PGNs/ is allowed)")
    parser.add_argument("--tempo", type=float, default=0.20, help="Seconds per move")
    parser.add_argument("--out", help="Optional output audio path")
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Do not play audio; only write file if --out is set",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write audio; only play it unless --no-play is set",
    )
    args = parser.parse_args()

    pgn_path = resolve_pgn_path(args.pgn)
    if not pgn_path.is_file():
        raise SystemExit(f"PGN not found: {pgn_path}")
    if args.out:
        out_path = args.out
    else:
        out_path = OUTPUT_DIR / f"{pgn_path.stem}.wav"

    play_pgn(
        pgn_path,
        tempo=args.tempo,
        out_path=out_path,
        play_audio=not args.no_play,
        write_audio_file=not args.no_write,
    )


if __name__ == "__main__":
    main()

import argparse
import os
from pathlib import Path
import random

import chess
import chess.pgn
import numpy as np
import pygame
import soundfile as sf
import subprocess

FS = 48000
PROJECT_ROOT = Path(__file__).resolve().parent
PGN_DIR = PROJECT_ROOT / "PGNs"
OUTPUT_DIR = PROJECT_ROOT / "Outputs"

# --- VISUAL CONFIGURATION ---
WIDTH, HEIGHT = 800, 800
CENTER_X = WIDTH // 2
SQUARE_SIZE = 60
HEAD_RADIUS = 15

BG_COLOR = (5, 5, 10)
BOARD_DOT_COLOR = (25, 25, 35)

WHITE_PALETTE = {
    chess.PAWN: (0, 100, 150),
    chess.KNIGHT: (0, 200, 100),
    chess.BISHOP: (0, 100, 255),
    chess.ROOK: (100, 50, 200),
    chess.QUEEN: (200, 255, 255),
    chess.KING: (0, 255, 200),
}

BLACK_PALETTE = {
    chess.PAWN: (150, 50, 50),
    chess.KNIGHT: (255, 140, 0),
    chess.BISHOP: (255, 200, 0),
    chess.ROOK: (200, 0, 100),
    chess.QUEEN: (255, 200, 200),
    chess.KING: (255, 50, 50),
}

PIECE_ORDER = ["P", "B", "N", "R", "Q", "K"]
PIECE_BASE_NORMAL = dict(
    zip(PIECE_ORDER, [110.0, 165.0, 196.0, 220.0, 277.0, 330.0])
)
PIECE_BASE_INVERTED = dict(
    zip(PIECE_ORDER, [330.0, 277.0, 220.0, 196.0, 165.0, 110.0])
)


def hz(base, semis):
    return base * (2 ** (semis / 12.0))


def square_to_semitones(sq: int) -> int:
    return int((sq / 63) * 24)


def volume_scale(freq, min_freq, max_freq):
    if max_freq <= min_freq:
        return 1.0
    norm = (freq - min_freq) / (max_freq - min_freq)
    norm = max(0.0, min(1.0, norm))
    return 1.0 - (0.75 * norm)


def env_perc(n, fs, attack=0.003, release=0.06):
    a = int(fs * attack)
    r = int(fs * release)
    sustain = max(0, n - a - r)
    e = np.concatenate(
        [
            np.linspace(0, 1, max(1, a), endpoint=False),
            np.ones(sustain),
            np.linspace(1, 0, max(1, r), endpoint=True),
        ]
    )
    return e[:n]


def _bitcrush(x, bits=8, rate=4):
    if bits is not None and bits > 0:
        levels = (2 ** bits) - 1
        x = np.round(x * levels) / levels
    if rate is not None and rate > 1:
        crushed = x[::rate]
        x = np.repeat(crushed, rate)[: x.size]
    return x


def beep(
    freq,
    dur=0.10,
    amp=0.12,
    accent=1.0,
    waveform="sine",
    attack=0.003,
    release=0.06,
    crush_bits=None,
    crush_rate=None,
):
    n = int(FS * dur)
    t = np.arange(n) / FS
    phase = 2 * np.pi * freq * t
    if waveform == "square":
        x = np.sign(np.sin(phase))
    elif waveform == "triangle":
        x = (2 / np.pi) * np.arcsin(np.sin(phase))
    else:
        x = np.sin(phase)
    x *= env_perc(n, FS, attack=attack, release=release)
    x *= (amp * accent)
    x = _bitcrush(x, bits=crush_bits, rate=crush_rate)
    return x.astype(np.float32)


def get_square_coords(square_index):
    file = chess.square_file(square_index)
    rank = chess.square_rank(square_index)
    offset_x = (WIDTH - (8 * SQUARE_SIZE)) // 2
    offset_y = (HEIGHT - (8 * SQUARE_SIZE)) // 2
    x = offset_x + (file * SQUARE_SIZE) + (SQUARE_SIZE // 2)
    y = offset_y + ((7 - rank) * SQUARE_SIZE) + (SQUARE_SIZE // 2)
    return (x, y)


def draw_tentacle(surface, start, end, color, t_offset, piece_type):
    points = []
    mid_x = (start[0] + end[0]) / 2
    mid_y = (start[1] + end[1]) / 2
    dist = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
    curve_amount = dist * 0.3
    breath = np.sin(t_offset) * 15
    direction = 1 if start[0] < end[0] else -1
    control_x = mid_x - (breath * direction) + (curve_amount * direction * 0.5)
    control_y = mid_y + breath
    steps = 20
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control_x + t**2 * end[0]
        y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control_y + t**2 * end[1]
        points.append((x, y))
    if len(points) > 1:
        thickness = 1 if piece_type == chess.PAWN else 3
        if piece_type == chess.QUEEN:
            thickness = 4
        pygame.draw.lines(surface, color, False, points, thickness)
        radius = 4 if piece_type == chess.PAWN else 7
        pygame.draw.circle(surface, color, (int(end[0]), int(end[1])), radius)


def draw_move_options(surface, board, move):
    from_sq = move.from_square
    legal_targets = [
        mv.to_square for mv in board.legal_moves if mv.from_square == from_sq
    ]
    if not legal_targets:
        return
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    mover = board.piece_at(from_sq)
    if mover is None:
        return
    ring_color = (110, 200, 255, 160) if mover.color == chess.WHITE else (255, 150, 110, 160)
    fx, fy = get_square_coords(from_sq)
    pygame.draw.circle(overlay, ring_color, (int(fx), int(fy)), 16, 2)
    for target in legal_targets:
        tx, ty = get_square_coords(target)
        pygame.draw.circle(overlay, ring_color, (int(tx), int(ty)), 10, 2)
    surface.blit(overlay, (0, 0))


class TentacleAnimator:
    def __init__(self):
        self.current_positions = {}

    def apply_move(self, board, move):
        from_sq = move.from_square
        to_sq = move.to_square

        if board.is_en_passant(move):
            capture_sq = to_sq - 8 if board.turn == chess.WHITE else to_sq + 8
            self.current_positions.pop(capture_sq, None)

        if board.is_castling(move):
            rank = chess.square_rank(from_sq)
            if chess.square_file(to_sq) == 6:
                rook_from = chess.square(7, rank)
                rook_to = chess.square(5, rank)
            else:
                rook_from = chess.square(0, rank)
                rook_to = chess.square(3, rank)
            rook_pos = self.current_positions.pop(
                rook_from, get_square_coords(rook_from)
            )
            self.current_positions[rook_to] = rook_pos

        moving_pos = self.current_positions.pop(from_sq, get_square_coords(from_sq))
        self.current_positions[to_sq] = moving_pos

    def sync_with_board(self, board):
        live_squares = set(board.piece_map().keys())
        for sq in list(self.current_positions.keys()):
            if sq >= 0 and sq not in live_squares:
                del self.current_positions[sq]

    def draw(
        self,
        surface,
        board,
        frame_count,
        skip_squares=None,
        hide_kings=None,
        piece_overrides=None,
    ):
        surface.fill(BG_COLOR)
        if skip_squares is None:
            skip_squares = set()
        if hide_kings is None:
            hide_kings = set()
        if piece_overrides is None:
            piece_overrides = {}

        for i in range(64):
            gx, gy = get_square_coords(i)
            pygame.draw.circle(surface, BOARD_DOT_COLOR, (int(gx), int(gy)), 2)

        king_white_sq = board.king(chess.WHITE) if chess.WHITE not in hide_kings else None
        king_black_sq = board.king(chess.BLACK) if chess.BLACK not in hide_kings else None

        kw_target = (
            get_square_coords(king_white_sq)
            if king_white_sq is not None
            else (CENTER_X, HEIGHT - 50)
        )
        kb_target = (
            get_square_coords(king_black_sq)
            if king_black_sq is not None
            else (CENTER_X, 50)
        )

        if chess.WHITE in hide_kings:
            self.current_positions.pop(-1, None)
        else:
            if -1 not in self.current_positions:
                self.current_positions[-1] = kw_target
        if chess.BLACK in hide_kings:
            self.current_positions.pop(-2, None)
        else:
            if -2 not in self.current_positions:
                self.current_positions[-2] = kb_target

        if chess.WHITE not in hide_kings:
            cur_kw = self.current_positions[-1]
            new_kw = (
                cur_kw[0] + (kw_target[0] - cur_kw[0]) * 0.1,
                cur_kw[1] + (kw_target[1] - cur_kw[1]) * 0.1,
            )
            self.current_positions[-1] = new_kw
            pygame.draw.circle(
                surface,
                WHITE_PALETTE[chess.KING],
                (int(new_kw[0]), int(new_kw[1])),
                HEAD_RADIUS,
            )

        if chess.BLACK not in hide_kings:
            cur_kb = self.current_positions[-2]
            new_kb = (
                cur_kb[0] + (kb_target[0] - cur_kb[0]) * 0.1,
                cur_kb[1] + (kb_target[1] - cur_kb[1]) * 0.1,
            )
            self.current_positions[-2] = new_kb
            pygame.draw.circle(
                surface,
                BLACK_PALETTE[chess.KING],
                (int(new_kb[0]), int(new_kb[1])),
                HEAD_RADIUS,
            )

        piece_map = board.piece_map()
        sorted_items = sorted(
            piece_map.items(),
            key=lambda item: piece_overrides.get(item[0], item[1].piece_type),
        )

        for square, piece in sorted_items:
            display_type = piece_overrides.get(square, piece.piece_type)
            if display_type == chess.KING:
                continue
            if square in skip_squares:
                continue
            target_pos = get_square_coords(square)
            if square not in self.current_positions:
                self.current_positions[square] = target_pos
            cur_x, cur_y = self.current_positions[square]
            nx = cur_x + (target_pos[0] - cur_x) * 0.15
            ny = cur_y + (target_pos[1] - cur_y) * 0.15
            self.current_positions[square] = (nx, ny)
            time_offset = (frame_count * 0.08) + square
            if piece.color == chess.WHITE:
                start_pos = new_kw
                palette = WHITE_PALETTE
            else:
                start_pos = new_kb
                palette = BLACK_PALETTE
            color = palette.get(display_type, (255, 255, 255))
            draw_tentacle(surface, start_pos, (nx, ny), color, time_offset, display_type)


def load_pgn(path):
    with open(path, "r", encoding="utf-8") as f:
        return chess.pgn.read_game(f)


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


def build_audio(game, tempo, end_hold=2.0, invert_pitches=False, chiptune=False):
    board = game.board()
    piece_base = PIECE_BASE_INVERTED if invert_pitches else PIECE_BASE_NORMAL
    min_base = min(piece_base.values())
    max_base = max(piece_base.values())
    min_freq = hz(min_base, 0)
    max_freq = hz(max_base, 24)
    if chiptune:
        waveform = "square"
        attack = 0.002
        release = 0.03
        crush_bits = 6
        crush_rate = 4
    else:
        waveform = "sine"
        attack = 0.003
        release = 0.06
        crush_bits = None
        crush_rate = None
    chunks = []
    for mv in game.mainline_moves():
        piece = board.piece_at(mv.from_square)
        if piece is None:
            board.push(mv)
            continue
        sym = piece.symbol().upper()
        capture = board.is_capture(mv)
        gives_check = board.gives_check(mv)
        board.push(mv)
        base = piece_base[sym]
        semis = square_to_semitones(mv.to_square)
        if invert_pitches:
            semis = 24 - semis
        freq = hz(base, semis)
        accent = 1.7 if capture else 1.0
        dur = tempo * (0.7 if not gives_check else 0.9)
        amp = 0.12 * volume_scale(freq, min_freq, max_freq)
        tone = beep(
            freq,
            dur=dur,
            amp=amp,
            accent=accent,
            waveform=waveform,
            attack=attack,
            release=release,
            crush_bits=crush_bits,
            crush_rate=crush_rate,
        )
        if dur < tempo:
            pad = np.zeros(int(FS * (tempo - dur)), dtype=np.float32)
            tone = np.concatenate([tone, pad])
        chunks.append(tone)
    if board.is_checkmate() and end_hold > 0:
        winner = chess.BLACK if board.turn == chess.WHITE else chess.WHITE
        base = 220.0 if winner == chess.WHITE else 146.83
        hit_a_freq = base * 2.0
        hit_a_amp = 0.2 * volume_scale(hit_a_freq, min_freq, max_freq)
        hit_a = beep(
            hit_a_freq,
            dur=min(0.55, end_hold * 0.6),
            amp=hit_a_amp,
            accent=1.4,
            waveform=waveform,
            attack=attack,
            release=release,
            crush_bits=crush_bits,
            crush_rate=crush_rate,
        )
        gap = np.zeros(int(FS * 0.1), dtype=np.float32)
        hit_b_freq = base * 1.5
        hit_b_amp = 0.16 * volume_scale(hit_b_freq, min_freq, max_freq)
        hit_b = beep(
            hit_b_freq,
            dur=min(0.45, end_hold * 0.4),
            amp=hit_b_amp,
            accent=1.2,
            waveform=waveform,
            attack=attack,
            release=release,
            crush_bits=crush_bits,
            crush_rate=crush_rate,
        )
        cue = np.concatenate([hit_a, gap, hit_b])
        target = int(FS * end_hold)
        if cue.size < target:
            pad = np.zeros(target - cue.size, dtype=np.float32)
            cue = np.concatenate([cue, pad])
        chunks.append(cue)
    if not chunks:
        return np.zeros(1, dtype=np.float32)
    return np.concatenate(chunks)


def render_video(
    game,
    out_mp4,
    tempo=0.20,
    fps=30,
    preview=False,
    end_hold=2.0,
    show_premove_circles=True,
):
    if not preview:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    if preview:
        pygame.display.set_caption("Chesslapods: PGN Render")
    surface = pygame.Surface((WIDTH, HEIGHT))

    def draw_background(target_surface):
        target_surface.fill(BG_COLOR)
        for i in range(64):
            gx, gy = get_square_coords(i)
            pygame.draw.circle(target_surface, BOARD_DOT_COLOR, (int(gx), int(gy)), 2)

    def queen_like_move(from_sq, to_sq):
        fx, fy = chess.square_file(from_sq), chess.square_rank(from_sq)
        tx, ty = chess.square_file(to_sq), chess.square_rank(to_sq)
        df = abs(tx - fx)
        dr = abs(ty - fy)
        return (df == dr and df != 0) or (df == 0 and dr != 0) or (dr == 0 and df != 0)

    def update_display_overrides(board_state, move, overrides, pending):
        capture_sq = move.to_square
        if board_state.is_en_passant(move):
            capture_sq = move.to_square - 8 if board_state.turn == chess.WHITE else move.to_square + 8
        overrides.pop(capture_sq, None)
        pending.pop(capture_sq, None)

        if move.from_square in overrides:
            overrides[move.to_square] = overrides.pop(move.from_square)

        if move.from_square in pending:
            pending_color = pending.pop(move.from_square)
            if queen_like_move(move.from_square, move.to_square):
                overrides[move.to_square] = chess.QUEEN
            else:
                pending[move.to_square] = pending_color

        piece = board_state.piece_at(move.from_square)
        if piece is not None and piece.piece_type == chess.PAWN:
            to_rank = chess.square_rank(move.to_square)
            if to_rank in (0, 7):
                if move.promotion:
                    overrides[move.to_square] = move.promotion
                else:
                    pending[move.to_square] = piece.color

    board = game.board()
    animator = TentacleAnimator()
    frames_per_move = max(1, int(round(tempo * fps)))
    display_overrides = {}
    pending_promotions = {}

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    frame_count = 0
    for mv in game.mainline_moves():
        pre_frames = max(1, int(round(frames_per_move * 0.3)))
        post_frames = max(1, frames_per_move - pre_frames)
        for _ in range(pre_frames):
            animator.sync_with_board(board)
            animator.draw(surface, board, frame_count, piece_overrides=display_overrides)
            if show_premove_circles:
                draw_move_options(surface, board, mv)
            frame_count += 1
            frame_data = pygame.surfarray.array3d(surface)
            frame_data = np.transpose(frame_data, (1, 0, 2))
            ffmpeg.stdin.write(frame_data.tobytes())
            if preview:
                screen.blit(surface, (0, 0))
                pygame.display.flip()

        animator.apply_move(board, mv)
        update_display_overrides(board, mv, display_overrides, pending_promotions)
        board.push(mv)
        for _ in range(post_frames):
            animator.sync_with_board(board)
            animator.draw(surface, board, frame_count, piece_overrides=display_overrides)
            frame_count += 1
            frame_data = pygame.surfarray.array3d(surface)
            frame_data = np.transpose(frame_data, (1, 0, 2))
            ffmpeg.stdin.write(frame_data.tobytes())
            if preview:
                screen.blit(surface, (0, 0))
                pygame.display.flip()

    if board.is_checkmate() and end_hold > 0:
        mated_color = board.turn
        winner_color = chess.BLACK if mated_color == chess.WHITE else chess.WHITE
        king_sq = board.king(mated_color)
        attackers = list(board.attackers(winner_color, king_sq)) if king_sq is not None else []
        if attackers:
            attacker_sq = random.choice(attackers)
            attacker_piece = board.piece_at(attacker_sq)
            attack_frames = max(1, int(round(fps * 0.6)))
            start_pos = get_square_coords(attacker_sq)
            end_pos = get_square_coords(king_sq)
            for i in range(attack_frames):
                t = (i + 1) / attack_frames
                ease = t * t * (3 - 2 * t)
                mx = start_pos[0] + (end_pos[0] - start_pos[0]) * ease
                my = start_pos[1] + (end_pos[1] - start_pos[1]) * ease
                animator.sync_with_board(board)
                animator.draw(
                    surface,
                    board,
                    frame_count,
                    skip_squares={attacker_sq},
                    piece_overrides=display_overrides,
                )
                king_key = -1 if winner_color == chess.WHITE else -2
                king_pos = animator.current_positions.get(king_key, get_square_coords(board.king(winner_color)))
                palette = WHITE_PALETTE if winner_color == chess.WHITE else BLACK_PALETTE
                display_type = display_overrides.get(attacker_sq, attacker_piece.piece_type)
                draw_tentacle(
                    surface,
                    king_pos,
                    (mx, my),
                    palette.get(display_type, (255, 255, 255)),
                    frame_count * 0.08,
                    display_type,
                )
                frame_count += 1
                frame_data = pygame.surfarray.array3d(surface)
                frame_data = np.transpose(frame_data, (1, 0, 2))
                ffmpeg.stdin.write(frame_data.tobytes())
                if preview:
                    screen.blit(surface, (0, 0))
                    pygame.display.flip()

            animator.apply_move(board, chess.Move(attacker_sq, king_sq))
            board_capture = board.copy(stack=False)
            piece = board_capture.remove_piece_at(attacker_sq)
            if piece is not None:
                board_capture.set_piece_at(king_sq, piece)
            for sq, piece in list(board_capture.piece_map().items()):
                if piece.color == mated_color and piece.piece_type != chess.KING:
                    board_capture.remove_piece_at(sq)
            extra_frames = int(round(end_hold * fps))
            for _ in range(extra_frames):
                animator.sync_with_board(board_capture)
                animator.draw(
                    surface,
                    board_capture,
                    frame_count,
                    hide_kings={mated_color},
                    piece_overrides=display_overrides,
                )
                frame_count += 1
                frame_data = pygame.surfarray.array3d(surface)
                frame_data = np.transpose(frame_data, (1, 0, 2))
                ffmpeg.stdin.write(frame_data.tobytes())
                if preview:
                    screen.blit(surface, (0, 0))
                    pygame.display.flip()

    if board.is_stalemate() and end_hold > 0:
        king_white_sq = board.king(chess.WHITE)
        king_black_sq = board.king(chess.BLACK)
        if king_white_sq is not None and king_black_sq is not None:
            kw_pos = get_square_coords(king_white_sq)
            kb_pos = get_square_coords(king_black_sq)
            pieces = [
                (sq, piece)
                for sq, piece in board.piece_map().items()
                if piece.piece_type != chess.KING
            ]
            suck_frames = max(1, int(round(fps * 1.0)))
            for i in range(suck_frames):
                t = (i + 1) / suck_frames
                ease = t * t * (3 - 2 * t)
                draw_background(surface)
                pygame.draw.circle(
                    surface,
                    WHITE_PALETTE[chess.KING],
                    (int(kw_pos[0]), int(kw_pos[1])),
                    HEAD_RADIUS,
                )
                pygame.draw.circle(
                    surface,
                    BLACK_PALETTE[chess.KING],
                    (int(kb_pos[0]), int(kb_pos[1])),
                    HEAD_RADIUS,
                )
                for sq, piece in pieces:
                    start = get_square_coords(sq)
                    king_pos = kw_pos if piece.color == chess.WHITE else kb_pos
                    cur = (
                        start[0] + (king_pos[0] - start[0]) * ease,
                        start[1] + (king_pos[1] - start[1]) * ease,
                    )
                    palette = WHITE_PALETTE if piece.color == chess.WHITE else BLACK_PALETTE
                    display_type = display_overrides.get(sq, piece.piece_type)
                    color = palette.get(display_type, (255, 255, 255))
                    draw_tentacle(surface, king_pos, cur, color, frame_count * 0.08 + sq, display_type)
                frame_count += 1
                frame_data = pygame.surfarray.array3d(surface)
                frame_data = np.transpose(frame_data, (1, 0, 2))
                ffmpeg.stdin.write(frame_data.tobytes())
                if preview:
                    screen.blit(surface, (0, 0))
                    pygame.display.flip()

            fade_frames = max(1, int(round(end_hold * fps)))
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            for i in range(fade_frames):
                alpha = 1.0
                if fade_frames > 1:
                    alpha = 1.0 - (i / (fade_frames - 1))
                draw_background(surface)
                overlay.fill((0, 0, 0, 0))
                pygame.draw.circle(
                    overlay,
                    (*WHITE_PALETTE[chess.KING], int(255 * alpha)),
                    (int(kw_pos[0]), int(kw_pos[1])),
                    HEAD_RADIUS,
                )
                pygame.draw.circle(
                    overlay,
                    (*BLACK_PALETTE[chess.KING], int(255 * alpha)),
                    (int(kb_pos[0]), int(kb_pos[1])),
                    HEAD_RADIUS,
                )
                surface.blit(overlay, (0, 0))
                frame_count += 1
                frame_data = pygame.surfarray.array3d(surface)
                frame_data = np.transpose(frame_data, (1, 0, 2))
                ffmpeg.stdin.write(frame_data.tobytes())
                if preview:
                    screen.blit(surface, (0, 0))
                    pygame.display.flip()

    result = game.headers.get("Result", "*")
    if not board.is_checkmate() and not board.is_stalemate() and end_hold > 0:
        resigning_color = None
        if result == "1-0":
            resigning_color = chess.BLACK
        elif result == "0-1":
            resigning_color = chess.WHITE
        if resigning_color is not None:
            king_resign_sq = board.king(resigning_color)
            king_other_sq = board.king(not resigning_color)
            if king_resign_sq is not None and king_other_sq is not None:
                kr_pos = get_square_coords(king_resign_sq)
                ko_pos = get_square_coords(king_other_sq)
                resigning_pieces = [
                    (sq, piece)
                    for sq, piece in board.piece_map().items()
                    if piece.color == resigning_color and piece.piece_type != chess.KING
                ]
                other_pieces = [
                    (sq, piece)
                    for sq, piece in board.piece_map().items()
                    if piece.color != resigning_color and piece.piece_type != chess.KING
                ]
                palette_resign = WHITE_PALETTE if resigning_color == chess.WHITE else BLACK_PALETTE
                palette_other = BLACK_PALETTE if resigning_color == chess.WHITE else WHITE_PALETTE
                suck_frames = max(1, int(round(fps * 1.0)))
                for i in range(suck_frames):
                    t = (i + 1) / suck_frames
                    ease = t * t * (3 - 2 * t)
                    draw_background(surface)
                    pygame.draw.circle(
                        surface,
                        palette_other[chess.KING],
                        (int(ko_pos[0]), int(ko_pos[1])),
                        HEAD_RADIUS,
                    )
                    pygame.draw.circle(
                        surface,
                        palette_resign[chess.KING],
                        (int(kr_pos[0]), int(kr_pos[1])),
                        HEAD_RADIUS,
                    )
                    for sq, piece in other_pieces:
                        start = get_square_coords(sq)
                        display_type = display_overrides.get(sq, piece.piece_type)
                        color = palette_other.get(display_type, (255, 255, 255))
                        draw_tentacle(surface, ko_pos, start, color, frame_count * 0.08 + sq, display_type)
                    for sq, piece in resigning_pieces:
                        start = get_square_coords(sq)
                        cur = (
                            start[0] + (kr_pos[0] - start[0]) * ease,
                            start[1] + (kr_pos[1] - start[1]) * ease,
                        )
                        display_type = display_overrides.get(sq, piece.piece_type)
                        color = palette_resign.get(display_type, (255, 255, 255))
                        draw_tentacle(surface, kr_pos, cur, color, frame_count * 0.08 + sq, display_type)
                    frame_count += 1
                    frame_data = pygame.surfarray.array3d(surface)
                    frame_data = np.transpose(frame_data, (1, 0, 2))
                    ffmpeg.stdin.write(frame_data.tobytes())
                    if preview:
                        screen.blit(surface, (0, 0))
                        pygame.display.flip()

                fade_frames = max(1, int(round(end_hold * fps)))
                overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                for i in range(fade_frames):
                    alpha = 1.0
                    if fade_frames > 1:
                        alpha = 1.0 - (i / (fade_frames - 1))
                    draw_background(surface)
                    pygame.draw.circle(
                        surface,
                        palette_other[chess.KING],
                        (int(ko_pos[0]), int(ko_pos[1])),
                        HEAD_RADIUS,
                    )
                    for sq, piece in other_pieces:
                        start = get_square_coords(sq)
                        display_type = display_overrides.get(sq, piece.piece_type)
                        color = palette_other.get(display_type, (255, 255, 255))
                        draw_tentacle(surface, ko_pos, start, color, frame_count * 0.08 + sq, display_type)
                    overlay.fill((0, 0, 0, 0))
                    pygame.draw.circle(
                        overlay,
                        (*palette_resign[chess.KING], int(255 * alpha)),
                        (int(kr_pos[0]), int(kr_pos[1])),
                        HEAD_RADIUS,
                    )
                    surface.blit(overlay, (0, 0))
                    frame_count += 1
                    frame_data = pygame.surfarray.array3d(surface)
                    frame_data = np.transpose(frame_data, (1, 0, 2))
                    ffmpeg.stdin.write(frame_data.tobytes())
                    if preview:
                        screen.blit(surface, (0, 0))
                        pygame.display.flip()

    ffmpeg.stdin.close()
    retcode = ffmpeg.wait()
    if retcode != 0:
        raise RuntimeError("ffmpeg failed while encoding video frames.")

    pygame.quit()


def mux_audio(video_path, audio_path, output_path):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(output_path),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Render a Chesslapods video from a PGN.")
    parser.add_argument("pgn", type=str, help="Path to PGN file")
    parser.add_argument("output", type=str, nargs="?", help="Output MP4 file path")
    parser.add_argument("--tempo", type=float, default=0.30, help="Seconds per move")
    parser.add_argument(
        "--invert-pitches",
        action="store_true",
        help="Invert square-based pitch direction",
    )
    parser.add_argument(
        "--chiptune",
        action="store_true",
        help="Use a chiptune-style square wave and bitcrush",
    )
    parser.add_argument("--fps", type=int, default=30, help="Video frames per second")
    parser.add_argument("--preview", action="store_true", help="Show a live preview window")
    parser.add_argument(
        "--no-premove-circles",
        action="store_false",
        dest="show_premove_circles",
        help="Disable pre-move target circles",
    )
    args = parser.parse_args()

    pgn_path = resolve_pgn_path(args.pgn)
    if not pgn_path.is_file():
        raise SystemExit(f"PGN not found: {pgn_path}")
    if args.output:
        out_path = resolve_output_path(args.output)
    else:
        out_path = OUTPUT_DIR / f"{pgn_path.stem}.mp4"
    if out_path.suffix.lower() != ".mp4":
        out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_video = out_path.with_suffix(".silent.mp4")
    temp_audio = out_path.with_suffix(".wav")

    game = load_pgn(pgn_path)
    if game is None:
        raise SystemExit("No game found in PGN.")

    render_video(
        game,
        temp_video,
        tempo=args.tempo,
        fps=args.fps,
        preview=args.preview,
        show_premove_circles=args.show_premove_circles,
    )

    audio = build_audio(
        game,
        tempo=args.tempo,
        invert_pitches=args.invert_pitches,
        chiptune=args.chiptune,
    )
    sf.write(temp_audio, audio, FS, subtype="PCM_16")

    mux_audio(temp_video, temp_audio, out_path)
    temp_video.unlink(missing_ok=True)
    temp_audio.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

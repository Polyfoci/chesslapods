import argparse
from pathlib import Path
import imageio
import numpy as np
import pygame
import chess
import chess.pgn
import math

# --- CONFIGURATION ---
WIDTH, HEIGHT = 800, 800
CENTER_X = WIDTH // 2

# Background
BG_COLOR = (5, 5, 10)     # Nearly black
BOARD_DOT_COLOR = (25, 25, 35)

# --- COLOR PALETTES (R, G, B) ---
WHITE_PALETTE = {
    chess.PAWN:   (0, 100, 150),   # Dim Blue
    chess.KNIGHT: (0, 200, 100),   # Seafoam Green
    chess.BISHOP: (0, 100, 255),   # Deep Blue
    chess.ROOK:   (100, 50, 200),  # Purple
    chess.QUEEN:  (200, 255, 255), # Bright Cyan/White
    chess.KING:   (0, 255, 200)    # The Core Color
}

BLACK_PALETTE = {
    chess.PAWN:   (150, 50, 50),   # Dim Red
    chess.KNIGHT: (255, 140, 0),   # Orange
    chess.BISHOP: (255, 200, 0),   # Yellow/Gold
    chess.ROOK:   (200, 0, 100),   # Dark Magenta
    chess.QUEEN:  (255, 200, 200), # Bright Pink/White
    chess.KING:   (255, 50, 50)    # The Core Color
}

HEAD_RADIUS = 15
SQUARE_SIZE = 60

PROJECT_ROOT = Path(__file__).resolve().parent
PGN_DIR = PROJECT_ROOT / "PGNs"
OUTPUT_DIR = PROJECT_ROOT / "Outputs"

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


def load_pgn(path):
    with open(path, "r", encoding="utf-8") as f:
        return chess.pgn.read_game(f)


def run_gif(pgn_path, tempo=0.20, fps=30, out_gif="chesslapods.gif", max_frames=None):
    game = load_pgn(pgn_path)
    if game is None:
        raise SystemExit("No game found in PGN.")
    moves = list(game.mainline_moves())

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Chesslapods: King Anchored")
    board = chess.Board()
    clock = pygame.time.Clock()
    frames = []
    current_positions = {}
    running = True
    frame_count = 0
    frames_per_move = max(1, int(fps * tempo))

    print("Recording started... please wait.")

    def capture_frame():
        nonlocal frame_count, running
        screen.fill(BG_COLOR)
        frame_count += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # --- DRAW GRID ---
        for i in range(64):
            gx, gy = get_square_coords(i)
            pygame.draw.circle(screen, BOARD_DOT_COLOR, (int(gx), int(gy)), 2)

        # --- UPDATE KINGS (HEADS) ---
        king_white_sq = board.king(chess.WHITE)
        king_black_sq = board.king(chess.BLACK)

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

        if -1 not in current_positions:
            current_positions[-1] = kw_target
        if -2 not in current_positions:
            current_positions[-2] = kb_target

        cur_kw = current_positions[-1]
        cur_kb = current_positions[-2]

        new_kw = (
            cur_kw[0] + (kw_target[0] - cur_kw[0]) * 0.1,
            cur_kw[1] + (kw_target[1] - cur_kw[1]) * 0.1,
        )
        new_kb = (
            cur_kb[0] + (kb_target[0] - cur_kb[0]) * 0.1,
            cur_kb[1] + (kb_target[1] - cur_kb[1]) * 0.1,
        )

        current_positions[-1] = new_kw
        current_positions[-2] = new_kb

        pygame.draw.circle(
            screen,
            WHITE_PALETTE[chess.KING],
            (int(new_kw[0]), int(new_kw[1])),
            HEAD_RADIUS,
        )
        pygame.draw.circle(
            screen,
            BLACK_PALETTE[chess.KING],
            (int(new_kb[0]), int(new_kb[1])),
            HEAD_RADIUS,
        )

        # --- DRAW TENTACLES ---
        piece_map = board.piece_map()
        sorted_items = sorted(piece_map.items(), key=lambda item: item[1].piece_type)

        for square, piece in sorted_items:
            if piece.piece_type == chess.KING:
                continue

            target_pos = get_square_coords(square)

            if piece.color == chess.WHITE:
                start_pos = new_kw
                palette = WHITE_PALETTE
            else:
                start_pos = new_kb
                palette = BLACK_PALETTE

            color = palette.get(piece.piece_type, (255, 255, 255))

            if square not in current_positions:
                current_positions[square] = target_pos

            cur_x, cur_y = current_positions[square]
            tar_x, tar_y = target_pos

            nx = cur_x + (tar_x - cur_x) * 0.15
            ny = cur_y + (tar_y - cur_y) * 0.15

            current_positions[square] = (nx, ny)

            time_offset = (frame_count * 0.08) + square
            draw_tentacle(screen, start_pos, (nx, ny), color, time_offset, piece.piece_type)

        # --- CAPTURE FRAME ---
        pygame.display.flip()

        # Convert Pygame surface to numpy array
        frame_data = pygame.surfarray.array3d(screen)
        # Pygame stores data as (Width, Height, Color), but ImageIO wants (Height, Width, Color)
        # So we must rotate/transpose it:
        frame_data = np.transpose(frame_data, (1, 0, 2))
        frames.append(frame_data)

        clock.tick(60)

        if max_frames is not None and len(frames) >= max_frames:
            running = False

    for _ in range(frames_per_move):
        if not running:
            break
        capture_frame()

    for move in moves:
        if not running:
            break
        board.push(move)
        for _ in range(frames_per_move):
            if not running:
                break
            capture_frame()
            if max_frames is not None and len(frames) >= max_frames:
                running = False
                break

    pygame.quit()

    # --- SAVE GIF ---
    # fps=30 ensures the GIF plays back at a reasonable speed
    imageio.mimsave(str(out_gif), frames, fps=fps, loop=0)
    print(f"Saved as {out_gif}!")

def get_square_coords(square_index):
    """Map square index to screen coordinates."""
    file = chess.square_file(square_index)
    rank = chess.square_rank(square_index)
    
    # Center the grid
    offset_x = (WIDTH - (8 * SQUARE_SIZE)) // 2
    offset_y = (HEIGHT - (8 * SQUARE_SIZE)) // 2
    
    x = offset_x + (file * SQUARE_SIZE) + (SQUARE_SIZE // 2)
    y = offset_y + ((7 - rank) * SQUARE_SIZE) + (SQUARE_SIZE // 2)
    
    return (x, y)

def draw_tentacle(surface, start, end, color, t_offset, piece_type):
    """
    Draws a curved arm. Thickness varies by piece type.
    """
    points = []
    
    mid_x = (start[0] + end[0]) / 2
    mid_y = (start[1] + end[1]) / 2
    
    # Calculate distance for curvature intensity
    dist = math.hypot(end[0] - start[0], end[1] - start[1])
    
    # Dynamic Curvature:
    # If the arm is long, curve more. If short (pawn near king), curve less.
    curve_amount = dist * 0.3
    
    # Breathing animation
    breath = math.sin(t_offset) * 15
    
    # Direction logic: Curve based on File difference for a "swirling" look.
    direction = 1 if start[0] < end[0] else -1
    
    control_x = mid_x - (breath * direction) + (curve_amount * direction * 0.5)
    control_y = mid_y + breath # Lift/lower the arch
    
    # Bezier Points
    steps = 20
    for i in range(steps + 1):
        t = i / steps
        x = (1-t)**2 * start[0] + 2*(1-t)*t * control_x + t**2 * end[0]
        y = (1-t)**2 * start[1] + 2*(1-t)*t * control_y + t**2 * end[1]
        points.append((x, y))
    
    if len(points) > 1:
        # Vary thickness: Queens/Rooks are thick, Pawns are thin
        thickness = 1 if piece_type == chess.PAWN else 3
        if piece_type == chess.QUEEN: thickness = 4
            
        pygame.draw.lines(surface, color, False, points, thickness)
        
        # Draw Tip
        radius = 4 if piece_type == chess.PAWN else 7
        pygame.draw.circle(surface, color, (int(end[0]), int(end[1])), radius)

def main():
    parser = argparse.ArgumentParser(description="Render a Chesslapods GIF from a PGN.")
    parser.add_argument("pgn", help="PGN file path (relative to PGNs/ is allowed)")
    parser.add_argument("--tempo", type=float, default=0.20, help="Seconds per move")
    parser.add_argument("--fps", type=int, default=30, help="GIF playback fps")
    parser.add_argument("--out-gif", default="chesslapods.gif", help="Output GIF path")
    parser.add_argument("--max-frames", type=int, help="Optional frame cap")
    args = parser.parse_args()

    pgn_path = resolve_pgn_path(args.pgn)
    if not pgn_path.is_file():
        raise SystemExit(f"PGN not found: {pgn_path}")
    out_gif = resolve_output_path(args.out_gif)
    if out_gif.suffix.lower() != ".gif":
        out_gif = out_gif.with_suffix(".gif")
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    run_gif(
        pgn_path=pgn_path,
        tempo=args.tempo,
        fps=args.fps,
        out_gif=out_gif,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()

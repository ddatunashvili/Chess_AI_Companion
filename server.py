import cv2
import numpy as np
import base64
import time
import threading
import os
import chess
import chess.engine
import mss
import tkinter as tk
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO
from flask_cors import CORS

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = r"engine\stockfish.exe"

app = Flask(__name__)
app.config["SECRET_KEY"] = "chess_secret"
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')


# ---------------------------------------------------------------------------
# Known board / piece colors  (BGR order for OpenCV)
# Lichess default theme:
#   dark square  #739552  → BGR (82, 149, 115)
#   light square #ebecd0  → BGR (208, 236, 235)
#   white piece  #f9f9f9  → BGR (249, 249, 249)
#   black piece  #5c5957  → BGR (87, 89, 92)
# ---------------------------------------------------------------------------
_PALETTE = np.array([
    [82,  149, 115],   # 0 – dark square
    [208, 236, 235],   # 1 – light square
    [249, 249, 249],   # 2 – white piece
    [87,   89,  92],   # 3 – black piece
], dtype=np.float32)

_IDX_DARK_SQ   = 0
_IDX_LIGHT_SQ  = 1
_IDX_WHITE_PCE = 2
_IDX_BLACK_PCE = 3


def classify_pixels(sq_img: np.ndarray):
    """
    Assign every pixel in sq_img to its nearest palette entry using L2 distance.

    Returns an integer array of shape (H, W) with values 0-3.
    Vectorised: no Python loops over pixels.
    """
    # sq_img: (H, W, 3)  float32 view
    px = sq_img.astype(np.float32).reshape(-1, 3)          # (N, 3)
    # Broadcast: (N,1,3) - (1,4,3) → (N,4,3) → (N,4)
    diff   = px[:, np.newaxis, :] - _PALETTE[np.newaxis, :, :]
    dist   = np.einsum('nkc,nkc->nk', diff, diff)          # squared L2, (N,4)
    labels = np.argmin(dist, axis=1)                        # (N,)
    return labels


def detect_square(sq_img: np.ndarray):
    """
    Stage 1: Is this square empty, white-piece, or black-piece?

    Returns: 'empty' | 'white' | 'black'

    Logic:
      - Classify every pixel in the *inner* 60 % of the square.
      - Count votes for each palette class.
      - If background votes (dark_sq + light_sq) account for ≥ 85 % → empty.
      - Otherwise the dominant piece-color class wins.
    """
    s = sq_img.shape[0]                       # always SQ_SIZE (80)
    m = s // 5                                # 16 px margin → inner 48×48
    inner = sq_img[m:s-m, m:s-m]

    labels = classify_pixels(inner)
    n      = labels.size

    bg_votes    = int(np.sum((labels == _IDX_DARK_SQ) | (labels == _IDX_LIGHT_SQ)))
    white_votes = int(np.sum(labels == _IDX_WHITE_PCE))
    black_votes = int(np.sum(labels == _IDX_BLACK_PCE))

    if bg_votes / n >= 0.85:
        return 'empty'

    return 'white' if white_votes >= black_votes else 'black'


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def screen_rc_to_square(r: int, f: int, is_white_bottom: bool):
    if is_white_bottom:
        return chess.square(f, 7 - r)
    else:
        return chess.square(7 - f, r)

def square_to_screen_rc(sq: chess.Square, is_white_bottom: bool):
    file = chess.square_file(sq)
    rank = chess.square_rank(sq)

    if is_white_bottom:
        return 7 - rank, file
    else:
        return rank, 7 - file


def sq_center(r: int, f: int, sq_size: int):
    return (f * sq_size + sq_size // 2, r * sq_size + sq_size // 2)


# ---------------------------------------------------------------------------
# Area selector
# ---------------------------------------------------------------------------
class AreaSelector:
    def __init__(self):
        self.selection = None
        self.root = tk.Tk()
        self.root.attributes('-alpha', 0.3)
        self.root.overrideredirect(True)
        self.root.geometry(
            f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")
        self.root.attributes("-topmost", True)
        self.root.config(cursor="cross")
        self.root.focus_force()
        self.canvas = tk.Canvas(self.root, cursor="cross", bg="grey")
        self.canvas.pack(fill="both", expand=True)
        self.start_x = self.start_y = self.rect = None
        self.canvas.bind("<ButtonPress-1>",   self.on_press)
        self.canvas.bind("<B1-Motion>",       self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.root.bind("<Escape>", lambda e: self.root.destroy())

    def on_press(self, event):
        self.start_x, self.start_y = event.x, event.y
        self.rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, 1, 1, outline='red', width=3)

    def on_drag(self, event):
        self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_release(self, event):
        x1 = min(self.start_x, event.x)
        y1 = min(self.start_y, event.y)
        w  = abs(self.start_x - event.x)
        h  = abs(self.start_y - event.y)
        if w > 10 and h > 10:
            self.selection = (x1, y1, w, h)
        self.root.destroy()

    def get_region(self):
        self.root.mainloop()
        return self.selection


# ---------------------------------------------------------------------------
# Chess AI
# ---------------------------------------------------------------------------
class ChessAI:
    IMG_SIZE = 640
    SQ_SIZE  = IMG_SIZE // 8    # 80 px
    MARGIN   = 5                # template inset (still used for piece-type matching)

    def __init__(self):
        self.board          = chess.Board()
        self.region         = None
        self.running        = False
        self.is_white_at_bottom = True
        self.calibrated     = False
        # Separate template banks per piece color so type matching only
        # compares same-color templates (halves the work, removes cross-color noise).
        self.templates_white = []   # list of {"label": str, "img": ndarray}  (uppercase symbols)
        self.templates_black = []   # list of {"label": str, "img": ndarray}  (lowercase symbols)
        self.player_color   = chess.WHITE
        self.engine         = None
        self.engine_failed  = False
        self._init_engine()

    # ------------------------------------------------------------------ engine
    def _init_engine(self):
        if not os.path.exists(ENGINE_PATH):
            print("CRITICAL: Engine missing at", ENGINE_PATH)
            self.engine_failed = True
            return
        try:
            import subprocess
            self.engine = chess.engine.SimpleEngine.popen_uci(
                ENGINE_PATH,
                creationflags=subprocess.CREATE_NO_WINDOW,
                stderr=subprocess.DEVNULL
            )                
            self.engine_failed = False
        except Exception as e:
            print(f"Engine start failed: {e}")
            self.engine_failed = True

    # ----------------------------------------------------------- screen capture
    def _capture(self) -> np.ndarray:
        with mss.mss() as sct:
            mon = {"top": self.region[1], "left": self.region[0],
                   "width": self.region[2], "height": self.region[3]}
            raw = np.array(sct.grab(mon))
        img = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return cv2.resize(img, (self.IMG_SIZE, self.IMG_SIZE))

    def _crop_sq(self, img: np.ndarray, r: int, f: int) -> np.ndarray:
        s = self.SQ_SIZE
        return img[r*s:(r+1)*s, f*s:(f+1)*s]

    def _make_template(self, sq_img: np.ndarray) -> np.ndarray:
        m, s = self.MARGIN, self.SQ_SIZE
        return sq_img[m:s-m, m:s-m]

    # ---------------------------------------------------------------- calibrate
    def calibrate(self, reference_board: chess.Board = None) -> tuple:
        """
        Capture current screen and build piece-type templates.

        reference_board: chess.Board matching what is currently on screen.
            None  → standard starting position.
            other → whatever is stored in self.board (mid-game recalibration).

        The color-based empty/white/black detection uses the hardcoded palette
        and never needs recalibration.  Only piece-TYPE templates are stored here.
        """
        if not self.region:
            return False, "No region selected."

        img = self._capture()
        ref = reference_board if reference_board is not None else chess.Board()
        piw = (self.player_color == chess.WHITE)

        self.templates_white = []
        self.templates_black = []

        for r in range(8):
            for f in range(8):
                sq    = screen_rc_to_square(r, f, piw)
                piece = ref.piece_at(sq)
                if piece is None:
                    continue                       # skip empty squares entirely

                label    = piece.symbol()          # 'K','Q'… or 'k','q'…
                sq_img   = self._crop_sq(img, r, f)
                template = self._make_template(sq_img)

                if piece.color == chess.WHITE:
                    self.templates_white.append({"label": label, "img": template})
                else:
                    self.templates_black.append({"label": label, "img": template})

        self.calibrated = True
        print(f"Calibration done — "
              f"{len(self.templates_white)} white templates, "
              f"{len(self.templates_black)} black templates, "
              f"player={'White' if piw else 'Black'}")
        return True, "ok"

    # ------------------------------------------------------- square classifier
    def classify_square(self, sq_img: np.ndarray) -> str:
        """
        Two-stage classification:

        Stage 1 (color palette voting) — fast, no templates needed:
            Determines whether the square is empty, has a white piece, or a black piece.

        Stage 2 (template matching) — only runs when stage 1 says occupied:
            Determines the piece TYPE by comparing against same-color templates only.
        """
        # ── Stage 1: empty / white / black ──────────────────────────
        occupancy = detect_square(sq_img)
        if occupancy == 'empty':
            return 'empty'

        # ── Stage 2: piece type ──────────────────────────────────────
        bank = self.templates_white if occupancy == 'white' else self.templates_black
        if not bank:
            # No templates for this color yet — fall back to a generic symbol
            return 'P' if occupancy == 'white' else 'p'

        m, s   = self.MARGIN, self.SQ_SIZE
        target = sq_img[m:s-m, m:s-m]

        best_score = -1.0
        best_label = bank[0]["label"]   # safe default

        for tmpl in bank:
            if tmpl["img"].shape != target.shape:
                continue
            res   = cv2.matchTemplate(target, tmpl["img"], cv2.TM_CCOEFF_NORMED)
            score = float(np.max(res))
            if score > best_score:
                best_score = score
                best_label = tmpl["label"]

        return best_label

    # ----------------------------------------------------------------- analyze
    def analyze(self) -> list:

        if not self.engine or self.engine_failed:
            self._init_engine()

            if not self.engine:
                return [{"move": "Engine Offline", "score": 0, "error": True}]
        if not self.engine:
            return [{"move": "Engine Offline", "score": 0, "error": True}]
        
        if not any(True for _ in self.board.legal_moves):
            return [{"move": "Game Over / No Moves", "score": 0, "error": True}]
        try:
            result = self.engine.analyse(
                self.board, chess.engine.Limit(depth=12, time=0.5))
            if "pv" not in result or not result["pv"]:
                return [{"move": "No PV returned", "score": 0, "error": True}]

            best_move  = result["pv"][0]
            pov_score  = result["score"].white()

            if pov_score.is_mate():
                mate_in       = pov_score.mate()
                score_val     = 10000 if (mate_in is not None and mate_in > 0) else -10000
                score_display = f"M{abs(mate_in)}" if mate_in is not None else "M?"
            else:
                cp            = pov_score.score()
                score_val     = cp if cp is not None else 0
                score_display = None

            return [{
                "move":          self.board.san(best_move),
                "from":          chess.square_name(best_move.from_square),
                "to":            chess.square_name(best_move.to_square),
                "score":         score_val,
                "score_display": score_display,
            }]
        except Exception as e:
            print(f"Analysis exception: {e}")

            # engine crashed -> restart
            try:
                if self.engine:
                    self.engine.quit()
            except:
                pass

            self.engine = None
            self.engine_failed = True

            return [{"move": "Engine Restarting", "score": 0, "error": True}]

    # ----------------------------------------------------------- turn detection
    def _detect_turn(self) -> chess.Color:
        def count(color):
            return sum(len(self.board.pieces(pt, color))
                    for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                                chess.ROOK, chess.QUEEN])

        w, b = count(chess.WHITE), count(chess.BLACK)
        if self.is_white_at_bottom:
            return chess.BLACK if b < w else chess.WHITE
        else:
            return chess.WHITE if b < w else chess.BLACK

    # ----------------------------------------------------------- draw helpers
    def _draw_coord_labels(self, img: np.ndarray):
        s    = self.SQ_SIZE
        piw  = (self.player_color == chess.WHITE)
        files = 'abcdefgh' if piw else 'hgfedcba'
        ranks = '87654321' if piw else '12345678'
        font  = cv2.FONT_HERSHEY_SIMPLEX
        clr   = (210, 210, 210)
        for i in range(8):
            cv2.putText(img, files[i],
                        (i*s + s//2 - 6, self.IMG_SIZE - 5),
                        font, 0.42, clr, 1, cv2.LINE_AA)
            cv2.putText(img, ranks[i],
                        (4, i*s + s//2 + 5),
                        font, 0.42, clr, 1, cv2.LINE_AA)

    def _draw_piece_labels(self, img: np.ndarray):
        piw  = (self.player_color == chess.WHITE)
        s    = self.SQ_SIZE
        font = cv2.FONT_HERSHEY_SIMPLEX
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if not piece:
                continue
            r, f  = square_to_screen_rc(sq, piw)
            label = piece.symbol()
            # Contrasting outline colors so labels pop on any square color
            color = (0, 210, 255) if piece.color == chess.WHITE else (60, 60, 255)
            cv2.putText(img, label, (f*s + 22, r*s + 58),
                        font, 1.4, color, 3, cv2.LINE_AA)

    def _draw_move_arrow(self, img: np.ndarray, from_sq: str, to_sq: str):
        piw    = (self.player_color == chess.WHITE)
        s      = self.SQ_SIZE
        r1, f1 = square_to_screen_rc(chess.parse_square(from_sq), piw)
        r2, f2 = square_to_screen_rc(chess.parse_square(to_sq),   piw)
        p1, p2 = sq_center(r1, f1, s), sq_center(r2, f2, s)
        cv2.arrowedLine(img, p1, p2, (0,   0,   0), 8, tipLength=0.28, line_type=cv2.LINE_AA)
        cv2.arrowedLine(img, p1, p2, (0, 255, 100), 5, tipLength=0.28, line_type=cv2.LINE_AA)

    def _highlight_squares(self, img: np.ndarray, from_sq: str, to_sq: str) -> np.ndarray:
        piw     = (self.player_color == chess.WHITE)
        s       = self.SQ_SIZE
        overlay = img.copy()
        for name, color in [(from_sq, (0, 140, 70)), (to_sq, (0, 230, 110))]:
            r, f = square_to_screen_rc(chess.parse_square(name), piw)
            cv2.rectangle(overlay, (f*s, r*s), (f*s+s, r*s+s), color, -1)
        return cv2.addWeighted(overlay, 0.22, img, 0.78, 0)

    # -------------------------------------------------------------- main loop
    def run(self):
        prev_fen = None
        current_fen = ""

        while self.running:
            current_fen = self.board.fen()
            turn_str = "White" if self.board.turn == chess.WHITE else "Black"
            if not self.region:
                time.sleep(1)
                continue
            try:
                img = self._capture()
                s   = self.SQ_SIZE
                piw = (self.player_color == chess.WHITE)

                # ── pre-calibration alignment view ───────────────────────
                if not self.calibrated:
                    overlay = img.copy()
                    for i in range(1, 8):
                        cv2.line(overlay, (i*s, 0),  (i*s, 640), (255, 140, 0), 2)
                        cv2.line(overlay, (0, i*s),  (640, i*s), (255, 140, 0), 2)
                    self._draw_coord_labels(overlay)
                    cv2.rectangle(overlay, (15, 275), (625, 365), (0, 0, 0), -1)
                    cv2.putText(overlay, "ALIGN GRID & CLICK CALIBRATE",
                                (38, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                                (0, 255, 255), 2, cv2.LINE_AA)

                    analysis = self.analyze()

                    # also calculate opponent move
                    self.board.turn = not self.board.turn
                    analysis_opponent = self.analyze()
                    self.board.turn = not self.board.turn

                    _, buf = cv2.imencode(".jpg", overlay)

                    socketio.emit("board_update", {
                        "image": base64.b64encode(buf).decode(),
                        "fen": current_fen,
                        "moves": analysis,
                        "opponent_moves": analysis_opponent,
                        "turn": turn_str
                    })
                    time.sleep(0.5)
                    continue

                # ── read board ───────────────────────────────────────────
                self.board.clear_board()

                for r in range(8):
                    for f in range(8):
                        sq    = screen_rc_to_square(r, f, piw)
                        label = self.classify_square(self._crop_sq(img, r, f))
                        if label != 'empty':
                            self.board.set_piece_at(sq, chess.Piece.from_symbol(label))

                self.board.turn = self._detect_turn()
                current_fen = self.board.fen()
                turn_str = "White" if self.board.turn == chess.WHITE else "Black"

                if current_fen == prev_fen:
                    time.sleep(0.3)
                    continue
                prev_fen = current_fen

                analysis = self.analyze()

                # ── overlays ─────────────────────────────────────────────
                if analysis and not analysis[0].get("error"):
                    best = analysis[0]
                    img  = self._highlight_squares(img, best["from"], best["to"])

                self._draw_piece_labels(img)
                self._draw_coord_labels(img)

                if analysis and not analysis[0].get("error"):
                    self._draw_move_arrow(img, best["from"], best["to"])

                _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                socketio.emit("board_update", {
                        "image": base64.b64encode(buf).decode(),
                    "moves":        analysis,
                    "fen":          current_fen,
                    "turn":         turn_str,
                    "player_color": "white" if piw else "black",
                })

            except Exception as e:
                print(f"Loop error: {e}")

            time.sleep(0.3)


# ---------------------------------------------------------------------------
ai = ChessAI()
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/select_area", methods=["POST"])
def select_area():
    def launch():
        try:
            selector = AreaSelector()
            region   = selector.get_region()
            if region:
                ai.region     = region
                ai.calibrated = False
                if not ai.running:
                    ai.running = True
                    threading.Thread(target=ai.run, daemon=True).start()
        except Exception as e:
            print(f"AreaSelector error: {e}")
    threading.Thread(target=launch, daemon=True).start()
    return jsonify({"status": "opened"})


@app.route("/set_color", methods=["POST"])
def set_color():
    data  = request.get_json(silent=True) or {}
    color = data.get("color", "white").lower()
    ai.player_color = chess.WHITE if color == "white" else chess.BLACK
    ai.calibrated   = False
    print(f"Player color → {color}")
    return jsonify({"status": "ok", "color": color})


@app.route("/calibrate", methods=["POST"])
def calibrate_board():
    """Initial calibration — board must be at starting position."""
    if not ai.region:
        return jsonify({"status": "error", "message": "No region selected yet"}), 400
    ok, msg = ai.calibrate(reference_board=None)
    if ok:
        return jsonify({"status": "calibrated"})
    return jsonify({"status": "error", "message": msg}), 400


@app.route("/recalibrate", methods=["POST"])
def recalibrate_board():
    """
    Recalibrate piece-type templates from the current mid-game position.
    The palette-based empty/color detection is not affected (hardcoded).
    """
    if not ai.region:
        return jsonify({"status": "error", "message": "No region selected yet"}), 400
    if ai.calibrated and ai.board.is_valid():
        ok, msg = ai.calibrate(reference_board=ai.board.copy())
    else:
        ok, msg = ai.calibrate(reference_board=None)
    if ok:
        return jsonify({"status": "recalibrated"})
    return jsonify({"status": "error", "message": msg}), 400

@app.route("/set_orientation", methods=["POST"])
def set_orientation():
    data = request.get_json(silent=True) or {}
    ai.is_white_at_bottom = data.get("isWhiteAtBottom", True)
    print(f"Orientation set to: {'White' if ai.is_white_at_bottom else 'Black'} at bottom")
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5050, debug=False, use_reloader=False)
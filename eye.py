"""
Image -> Turtle Drawing + Synced Song Lyrics (song suruvat pasunach chalto,
lyrics drawing chalu astanach update hotaat)
----------------------------------------------------------------------
  1) Drawing SURU vhaychya aadhich MP3 song play hoto.
  2) Song chya khali lyrics synced (time-matched) dakhwlya jaatat -
     drawing chalu asataanahi sync hot rahtat (.txt/.lrc file vaaparun).
  3) 'L' key dabalyaavar lyrics chi LANGUAGE change hote.
  4) 'F' key dabalyaavar lyrics cha FONT change hoto.

REQUIREMENTS:
    pip install opencv-python numpy pygame

Usage:
    python image_to_turtle_with_song.py path/to/image.jpg
"""

import sys
import re
from pathlib import Path

import cv2
import numpy as np
import turtle

try:
    import pygame
except ImportError:
    pygame = None

try:
    from mutagen.mp3 import MP3  # song chi actual duration auto-detect karnya sathi
except ImportError:
    MP3 = None


# ================= ORIGINAL DRAWING SETTINGS (jasachya tase) =================
IMAGE_PATH = "eyes.jpg"        # <-- tumchi image cha path ithe taka

CANVAS_SIZE = 650              # turtle window cha max size (pixels)

# --- Color quantization (posterize) ---
NUM_COLORS = 12                 # kiti veg-vegle colors vaparaycha
SMOOTH_BEFORE_QUANTIZE = 7      # noise kami karnya sathi blur (odd number, 0 = off)

# --- Region fill settings ---
MIN_FILL_AREA = 20              # ithlyapeksha chote regions skip (noise)
CLEAN_KERNEL = 3                # mask cleanup sathi morphology kernel size

# --- Detail outline (on top of fills) ---
ADD_DETAIL_LINES = True
DETAIL_CANNY_LOW = 60
DETAIL_CANNY_HIGH = 150
DETAIL_LINE_COLOR = "#1a1a1a"
DETAIL_MIN_CONTOUR_LEN = 6

DRAW_SPEED = 0
BG_COLOR = "white"
# ============================================================================


# ================= NAVEEN: SONG + LYRICS SETTINGS ================= 
SONG_PATH = "eyes.mp3"          # <-- tumcha mp3 file cha path

LYRICS_FILES = {
    "Marathi": "lyrics_mr.txt"
}
DEFAULT_LANGUAGE = "Marathi"

FONT_CYCLE = ["Nirmala UI", "Mangal", "Arial", "Georgia", "Courier New"]
DEFAULT_FONT_SIZE = 18
LYRICS_TEXT_COLOR = "#5E3D3D"

LYRICS_AREA_HEIGHT = 110
LYRICS_SYNC_INTERVAL_MS = 150

FALLBACK_SONG_DURATION_SEC = 180
# ============================================================================


def check_dependencies():
    try:
        import tkinter  # noqa: F401
    except ImportError:
        sys.exit(
            "Error: 'tkinter' sapadla nahi. turtle graphics sathi to lagto.\n"
            "  - Windows/Mac: normal python.org installer madhe already asta.\n"
            "  - Linux: 'sudo apt install python3-tk' chalva ani parat try kara."
        )
    if pygame is None:
        sys.exit(
            "Error: 'pygame' sapadla nahi. Song play karnya sathi lagto.\n"
            "  pip install pygame\n"
            "chalvun parat try kara."
        )


def resolve_image_path(cli_path):
    raw_path = cli_path if cli_path else IMAGE_PATH
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        script_dir = Path(__file__).resolve().parent
        if (script_dir / path).exists():
            path = script_dir / path
    if not path.exists():
        sys.exit(
            f"Error: image sapadli nahi -> '{raw_path}'\n"
            "Path barobar aahe ka check kara, kiva IMAGE_PATH variable madhe "
            "full path taka."
        )
    return path


def load_and_resize(path):
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Error: OpenCV la image vachta ali nahi -> '{path}'")
    h, w = img.shape[:2]
    scale = CANVAS_SIZE / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def quantize_colors(img):
    work = img
    if SMOOTH_BEFORE_QUANTIZE > 0:
        k = SMOOTH_BEFORE_QUANTIZE | 1
        work = cv2.medianBlur(img, k)

    data = work.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(
        data, NUM_COLORS, None, criteria, 4, cv2.KMEANS_PP_CENTERS
    )
    centers = np.uint8(centers)
    labels = labels.reshape(img.shape[:2])
    return labels, centers


def bgr_to_hex(bgr):
    b, g, r = [int(c) for c in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def build_fill_regions(labels, centers):
    h, w = labels.shape
    kernel = np.ones((CLEAN_KERNEL, CLEAN_KERNEL), np.uint8)

    cluster_info = []
    for idx in range(len(centers)):
        mask = np.uint8(labels == idx) * 255
        count = int(mask.sum() // 255)
        if count == 0:
            continue
        cluster_info.append((idx, count))

    cluster_info.sort(key=lambda t: t[1], reverse=True)

    regions = []
    for idx, _count in cluster_info:
        mask = np.uint8(labels == idx) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        color_hex = bgr_to_hex(centers[idx])
        for c in contours:
            if cv2.contourArea(c) >= MIN_FILL_AREA:
                regions.append((c, color_hex))

    return regions


def build_detail_lines(img):
    if not ADD_DETAIL_LINES:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, DETAIL_CANNY_LOW, DETAIL_CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if len(c) >= DETAIL_MIN_CONTOUR_LEN]


def to_turtle_coords(x, y, img_w, img_h):
    return x - img_w / 2, (img_h / 2) - y


# ======================= NAVEEN: LYRICS HELPERS =======================
_TIME_RE = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")


def resolve_asset_path(raw_path):
    path = Path(raw_path).expanduser()
    if path.exists():
        return path
    if not path.is_absolute():
        script_dir = Path(__file__).resolve().parent
        alt = script_dir / path
        if alt.exists():
            return alt
    return path


def parse_lrc(path):
    p = resolve_asset_path(path)
    if not p.exists():
        return []
    entries = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            matches = _TIME_RE.findall(line)
            if not matches:
                continue
            text = _TIME_RE.sub("", line).strip()
            for minutes_str, seconds_str in matches:
                t = int(minutes_str) * 60 + float(seconds_str)
                entries.append((t, text))
    entries.sort(key=lambda e: e[0])
    return entries


def parse_plain_lyrics(path):
    p = resolve_asset_path(path)
    if not p.exists():
        return []
    lines = []
    with open(p, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                continue
            lines.append(line)
    return lines


def detect_song_duration_sec():
    song_p = resolve_asset_path(SONG_PATH)
    if MP3 is not None and song_p.exists():
        try:
            return MP3(str(song_p)).info.length
        except Exception:
            pass
    return FALLBACK_SONG_DURATION_SEC


def spread_lines_over_duration(lines, duration_sec):
    if not lines:
        return []
    per_line = duration_sec / len(lines)
    return [(i * per_line, text) for i, text in enumerate(lines)]


def load_all_lyrics():
    loaded = {}
    duration_sec = None
    for lang, path in LYRICS_FILES.items():
        suffix = Path(path).suffix.lower()
        if suffix == ".lrc":
            entries = parse_lrc(path)
            if entries:
                loaded[lang] = entries
                continue
        else:
            plain_lines = parse_plain_lyrics(path)
            if plain_lines:
                if duration_sec is None:
                    duration_sec = detect_song_duration_sec()
                loaded[lang] = spread_lines_over_duration(plain_lines, duration_sec)
                print(f"({lang}: {len(plain_lines)} lyric lines load zalya, duration ~{duration_sec:.0f}s madhe spread kelya)")
                continue
        print(f"(Suchana: '{lang}' sathi lyrics file sapadli nahi/rikami ahe -> {path})")
    return loaded


def current_lyric_line(entries, elapsed_sec):
    current = ""
    for t, text in entries:
        if elapsed_sec >= t:
            current = text
        else:
            break
    return current
# ========================================================================


def draw_all(regions, detail_lines, img_w, img_h):
    screen = turtle.Screen()
    total_height = img_h + 60 + LYRICS_AREA_HEIGHT
    screen.setup(width=img_w + 60, height=total_height)
    turtle.colormode(255)
    screen.bgcolor(BG_COLOR)
    screen.title("Drawing in progress...")
    screen.tracer(0, 0)

    pen = turtle.Turtle(visible=False)
    pen.speed(0)
    pen.penup()

    # NAVEEN: song+lyrics drawing suru honyachya aadhich suru karto
    update_lyrics_once, start_continuous_sync = start_song_and_lyrics(
        screen, img_w, total_height
    )

    total = len(regions) + len(detail_lines)
    done = 0
    last_percent = -1

    def tick():
        nonlocal done, last_percent
        done += 1
        if done % 5 == 0:
            screen.update()
            update_lyrics_once()   # NAVEEN: drawing chalu astaanach lyrics update
        percent = int((done / max(total, 1)) * 100)
        if percent != last_percent and percent % 10 == 0:
            print(f"  drawing... {percent}%")
            last_percent = percent

    try:
        for contour, color_hex in regions:
            pen.fillcolor(color_hex)
            pen.pencolor(color_hex)
            points = contour.reshape(-1, 2)
            fx, fy = to_turtle_coords(points[0][0], points[0][1], img_w, img_h)
            pen.goto(fx, fy)
            pen.pendown()
            pen.begin_fill()
            for (x, y) in points[1:]:
                tx, ty = to_turtle_coords(x, y, img_w, img_h)
                pen.goto(tx, ty)
            pen.goto(fx, fy)
            pen.end_fill()
            pen.penup()
            tick()

        pen.pencolor(DETAIL_LINE_COLOR)
        pen.pensize(1)
        for contour in detail_lines:
            points = contour.reshape(-1, 2)
            fx, fy = to_turtle_coords(points[0][0], points[0][1], img_w, img_h)
            pen.goto(fx, fy)
            pen.pendown()
            for (x, y) in points[1:]:
                tx, ty = to_turtle_coords(x, y, img_w, img_h)
                pen.goto(tx, ty)
            pen.penup()
            tick()

        screen.update()
        print(f"Zala! {len(regions)} filled regions + {len(detail_lines)} detail lines.")

        # NAVEEN: drawing sanplyavar continuous sync suru karto
        start_continuous_sync()

        screen.mainloop()
    except turtle.Terminator:
        print("\nTurtle window band kela.")


def start_song_and_lyrics(screen, img_w, total_height):
    import tkinter as tk

    all_lyrics = load_all_lyrics()

    root = screen.getcanvas().winfo_toplevel()
    canvas_width = img_w + 60

    lyrics_frame = tk.Frame(root, bg="#f4f4f4", height=LYRICS_AREA_HEIGHT)
    lyrics_frame.pack(side="bottom", fill="x")
    lyrics_frame.pack_propagate(False)

    state = {
        "lang_list": list(all_lyrics.keys()) if all_lyrics else [],
        "lang_idx": 0,
        "font_idx": 0,
        "font_size": DEFAULT_FONT_SIZE,
    }
    if DEFAULT_LANGUAGE in state["lang_list"]:
        state["lang_idx"] = state["lang_list"].index(DEFAULT_LANGUAGE)

    header_label = tk.Label(
        lyrics_frame, text="", bg="#f4f4f4", fg="#666666",
        font=(FONT_CYCLE[0], 10, "italic"),
    )
    header_label.pack(pady=(8, 2))

    lyric_label = tk.Label(
        lyrics_frame, text="", bg="#f4f4f4", fg=LYRICS_TEXT_COLOR,
        font=(FONT_CYCLE[0], DEFAULT_FONT_SIZE, "bold"),
        wraplength=canvas_width - 40, justify="center",
    )
    lyric_label.pack(expand=True)

    def current_font():
        return FONT_CYCLE[state["font_idx"] % len(FONT_CYCLE)]

    def current_lang():
        if not state["lang_list"]:
            return None
        return state["lang_list"][state["lang_idx"] % len(state["lang_list"])]

    def refresh_header():
        lang = current_lang()
        header = f"Language: {lang}   |   Font: {current_font()}   (L = change language, F = change font)" \
            if lang else "Lyrics file sapadli nahi (LYRICS_FILES path check kara)"
        header_label.config(text=header)

    def cycle_language(event=None):
        if not state["lang_list"]:
            return
        state["lang_idx"] = (state["lang_idx"] + 1) % len(state["lang_list"])
        refresh_header()

    def cycle_font(event=None):
        state["font_idx"] = (state["font_idx"] + 1) % len(FONT_CYCLE)
        lyric_label.config(font=(current_font(), state["font_size"], "bold"))
        refresh_header()

    refresh_header()
    lyric_label.config(text="(Lyrics ithe yetil - song suru hot ahe...)")

    screen.listen()
    screen.onkey(cycle_language, "l")
    screen.onkey(cycle_font, "f")

    song_ready = resolve_asset_path(SONG_PATH).exists()
    if not song_ready:
        lyric_label.config(text=f"(Song file sapadli nahi: {SONG_PATH})")
    else:
        pygame.mixer.init()
        pygame.mixer.music.load(str(resolve_asset_path(SONG_PATH)))
        pygame.mixer.music.play()   # NAVEEN: ithech suruwaat hote

    def update_lyrics_once():
        if not song_ready:
            return
        lang = current_lang()
        if lang and pygame.mixer.music.get_busy():
            elapsed_sec = pygame.mixer.music.get_pos() / 1000.0
            text = current_lyric_line(all_lyrics[lang], elapsed_sec)
            if text:
                lyric_label.config(text="\n".join(map(str.strip, text.splitlines())))

    def start_continuous_sync():
        def _loop():
            update_lyrics_once()
            screen.ontimer(_loop, LYRICS_SYNC_INTERVAL_MS)
        _loop()

    return update_lyrics_once, start_continuous_sync


def main():
    check_dependencies()
    cli_path = sys.argv[1] if len(sys.argv) > 1 else None
    image_path = resolve_image_path(cli_path)

    print(f"Image load karat ahe: {image_path}")
    img = load_and_resize(image_path)
    h, w = img.shape[:2]

    print("Colors quantize karat ahe (K-means)...")
    labels, centers = quantize_colors(img)

    print("Fill regions taiyar karat ahe...")
    regions = build_fill_regions(labels, centers)
    print(f"-> {len(regions)} color regions sapadle.")

    detail_lines = build_detail_lines(img)
    if ADD_DETAIL_LINES:
        print(f"-> {len(detail_lines)} detail lines sapadle.")

    draw_all(regions, detail_lines, w, h)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBand kela (Ctrl+C).")
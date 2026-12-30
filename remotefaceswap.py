import glob
import json
import os
import re
import subprocess
import time
import tkinter as tk
import tkinter.font as tkfont
import urllib.parse
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageEnhance, ImageGrab, ImageOps, ImageTk

try:  # real OS drag-and-drop (pip install tkinterdnd2)
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # noqa: BLE001 - app still works via Choose Pic / Image
    DND_FILES = None
    TkinterDnD = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "swap_config.json")
CROP_SIZE = 512

# Settings tab sliders.  Keys and defaults must match DEFAULTS in
# obs_face_swap.py; the worker hot-reloads swap_config.json about every 0.15 s,
# so "Apply Settings" changes the live face immediately without a restart.
# (key, slider label, min, max, step, default, one-line hint)
SETTINGS_GROUPS: List[Tuple[str, List[Tuple[str, str, float, float, float, float, str]]]] = [
    ("Face look", [
        ("relight_strength", "Lighting match", 0.0, 1.0, 0.05, 0.35,
         "Copies the room's lighting and shadows onto the swapped face"),
        ("color_strength", "Colour match", 0.0, 1.0, 0.05, 0.25,
         "Matches the swapped face colour to the webcam image"),
        ("sharpness", "Face sharpness", 0.0, 1.5, 0.05, 1.0,
         "Restores crisp detail on the swapped face (0 = soft, higher = sharper)"),
        ("edge_feather", "Edge softness", 0.8, 8.0, 0.1, 1.5,
         "Softens the border where the swapped face meets your head (lower = crisper edge)"),
    ]),
    ("Protection (keeps the real you in front)", [
        ("hair_occlusion", "Hair in front", 0.0, 1.0, 0.05, 1.0,
         "Keeps your real hair and fringe in front of the swapped face"),
        ("occlusion", "Hands in front", 0.0, 1.0, 0.05, 1.0,
         "Keeps hands and fingers in front of the swapped face"),
        ("eye_lock", "Blink / eye lock", 0.0, 1.0, 0.05, 0.92,
         "Keeps your real closed eyes when you blink"),
        ("mouth_lock", "Open mouth lock", 0.0, 1.0, 0.05, 0.82,
         "Keeps your real open mouth and teeth when you talk"),
    ]),
    ("Switching & smoothness", [
        ("fade_seconds", "Switch fade (sec)", 0.0, 3.0, 0.05, 0.45,
         "How long the smooth change between faces / Normal Face takes"),
        ("min_smooth", "Moving steadiness", 0.0, 0.9, 0.02, 0.10,
         "Steadiness allowed while you move (higher = smoother, slightly more lag)"),
        ("max_smooth", "Still steadiness", 0.0, 0.95, 0.02, 0.42,
         "Steadiness when you hold still (higher = calmer face, a touch slower to react)"),
    ]),
]
SETTINGS_SPECS = {spec[0]: spec for _, group in SETTINGS_GROUPS for spec in group}

# Camera controls at the top of the Settings tab.  The worker reopens the
# webcam live when these change in swap_config.json (no restart needed).
RESOLUTION_CHOICES = [
    "640 x 360", "640 x 480", "800 x 600", "960 x 540",
    "1280 x 720", "1280 x 960", "1600 x 900", "1920 x 1080", "2560 x 1440",
]
FPS_CHOICES = ["15", "24", "30", "60"]
CAMERA_CHOICES = ["0", "1", "2", "3"]
CAMERA_DEFAULTS = {"width": 1280, "height": 720, "fps": 30, "camera_index": 0}


def _list_pnp_cameras() -> List[str]:
    """Windows cameras (Camera / Image class) in the order OpenCV's MSMF
    backend opens them, e.g. ['Trust Webcam']."""
    if os.name != "nt":
        return []
    script = (
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
        "Get-PnpDevice -Class Camera,Image -Status OK -ErrorAction SilentlyContinue "
        "| Select-Object -ExpandProperty FriendlyName"
    )
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True, timeout=7, creationflags=flags,
        )
        out = proc.stdout.decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return []
    names: List[str] = []
    for line in out.splitlines():
        name = line.strip()
        if name and name not in names:
            names.append(name)
    return names


def _list_directshow_cameras() -> List[str]:
    """DirectShow capture filters in OpenCV's DirectShow index order
    (64-bit registry view first, then the 32-bit view).  This is what finds
    virtual cameras such as OBS Virtual Camera."""
    if os.name != "nt":
        return []
    try:
        import winreg
    except Exception:  # noqa: BLE001
        return []
    key_path = r"SOFTWARE\Classes\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance"
    names: List[str] = []
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path, 0, winreg.KEY_READ | view)
        except OSError:
            continue
        index = 0
        while True:
            try:
                sub = winreg.EnumKey(root, index)
            except OSError:
                break
            index += 1
            try:
                with winreg.OpenKey(root, sub, 0, winreg.KEY_READ | view) as key:
                    try:
                        name = str(winreg.QueryValueEx(key, "FriendlyName")[0]).strip()
                    except FileNotFoundError:
                        name = ""
            except OSError:
                continue
            names.append(name or "Camera")
        try:
            winreg.CloseKey(root)
        except OSError:
            pass
    return names


def list_camera_devices() -> List[Tuple[int, str]]:
    """[(camera_index, name)] for the Settings 'Camera device' picker."""
    pnp = _list_pnp_cameras()
    ds = _list_directshow_cameras()
    devices: List[Tuple[int, str]] = []
    used = set()
    for i, name in enumerate(pnp):
        if i > 9:
            break
        devices.append((i, name))
        used.add(i)
    for i, name in enumerate(ds):
        if i > 9:
            break
        if i in used:
            continue
        devices.append((i, name))
        used.add(i)
    if not devices:
        devices = [(i, f"Camera {i}") for i in range(4)]
    return devices


def stop_worker_processes() -> None:
    """Stop the Face Swap webcam worker (obs_face_swap.py), which closes the
    preview window and releases the camera."""
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' "
        "-and $_.CommandLine -match 'obs_face_swap\\.py' } | ForEach-Object { "
        "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return
    except Exception:  # noqa: BLE001
        pass
    # Fallback: the pid the worker wrote into this folder at startup.
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(os.path.join(BASE_DIR, "worker.pid"), "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        info = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, timeout=8, creationflags=flags,
        ).stdout.decode("utf-8", "ignore").lower()
        if "python" in info:
            subprocess.run(
                ["taskkill", "/F", "/PID", str(pid)],
                capture_output=True, timeout=8, creationflags=flags,
            )
    except Exception:  # noqa: BLE001
        pass


def load_image_file(path: str) -> Optional[np.ndarray]:
    """
    Robustly load jpg / png / webp / bmp / gif / tiff ... from any path,
    including non-ASCII Windows paths that plain cv2.imread() rejects.
    Falls back to Pillow (first frame, EXIF rotation, transparent -> white).
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None and img.size:
                return img
    except Exception:  # noqa: BLE001
        pass
    try:
        with Image.open(path) as im:
            try:
                im.seek(0)  # animated gif / webp / apng -> first frame
            except Exception:  # noqa: BLE001
                pass
            try:
                im = ImageOps.exif_transpose(im)
            except Exception:  # noqa: BLE001
                pass
            if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = np.asarray(bg, dtype=np.uint8)
            else:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if rgb.size == 0:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001
        return None


def parse_drop_paths(data) -> List[str]:
    """Extract file paths from a tkdnd drop payload ({path with spaces} "quoted path" path2)."""
    paths: List[str] = []
    raw = str(data or "")
    for m in re.finditer(r"\{([^}]*)\}|\"([^\"]*)\"|(\S+)", raw):
        p = (m.group(1) or m.group(2) or m.group(3) or "").strip().strip('"')
        if not p:
            continue
        if p.lower().startswith("file:"):
            try:
                parsed = urllib.parse.urlparse(p)
                p = urllib.parse.unquote(parsed.path)
                if os.name == "nt" and re.match(r"^/[A-Za-z]:", p):
                    p = p[1:]
                p = p.replace("/", os.sep)
            except Exception:  # noqa: BLE001
                pass
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- #
# Plain black look & feel (neutral grays, one green action, small radii)
# --------------------------------------------------------------------------- #
BG = "#0a0a0a"          # window
FIELD = "#161616"       # inputs
BORDER = "#262626"
BORDER_SOFT = "#1e1e1e"
TEXT = "#ededed"
MUTED = "#9a9a9a"
DIM = "#6b6b6b"
GREEN = "#37b24d"
GREEN_HOVER = "#40c057"
GREEN_PRESS = "#2f9e44"
OFF_DOT = "#8a8a8a"
FONT = "Segoe UI"


def _round_rect_points(x0, y0, x1, y1, r):
    r = max(0.0, min(float(r), (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    return [
        x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r,
        x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1,
        x0, y1, x0, y1 - r, x0, y0 + r, x0, y0,
    ]


class FlatButton(tk.Canvas):
    """Rectangular button with slightly rounded corners and hover feedback."""

    STYLES = {
        "primary": dict(bg=GREEN, hover=GREEN_HOVER, press=GREEN_PRESS, fg="#ffffff", border=""),
        "secondary": dict(bg="#191919", hover="#222222", press="#141414", fg=TEXT, border="#2a2a2a"),
    }

    def __init__(self, parent, text, command=None, *, style="secondary", height=34,
                 font=None, padx=16, canvas_bg=None):
        super().__init__(parent, height=height, bg=canvas_bg or BG,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.text = text
        self.command = command
        self.style = style
        self.font = font or (FONT, 9)
        self.padx = padx
        self._hover = False
        self._press = False
        f = tkfont.Font(font=self.font)
        self.configure(width=f.measure(text) + 2 * padx)
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    def _draw(self):
        self.delete("all")
        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        pal = self.STYLES[self.style]
        fill = pal["press"] if self._press else (pal["hover"] if self._hover else pal["bg"])
        pts = _round_rect_points(1, 1, w - 1, h - 1, 6)
        self.create_polygon(
            pts, smooth=True, splinesteps=16, fill=fill,
            outline=pal["border"] or "", width=1,
        )
        self.create_text(w / 2.0, h / 2.0, text=self.text, fill=pal["fg"], font=self.font)

    def _on_enter(self, _e):
        self._hover = True
        self._draw()

    def _on_leave(self, _e):
        self._hover = False
        self._press = False
        self._draw()

    def _on_press(self, _e):
        self._press = True
        self._draw()

    def _on_release(self, e):
        was = self._press
        self._press = False
        self._draw()
        if (was and self.command is not None
                and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height()):
            self.command()


class ModernSlider(tk.Canvas):
    """Thin neutral slider: gray track, light fill, round thumb."""

    def __init__(self, parent, lo, hi, variable, command=None, *,
                 step=0.0, height=24, canvas_bg=None):
        super().__init__(parent, height=height, bg=canvas_bg or BG,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.lo, self.hi = float(lo), float(hi)
        self.var = variable
        self.command = command
        self.step = float(step or 0.0)
        self._hover = False
        self._drag = False
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<MouseWheel>", self._on_wheel)
        try:
            self.var.trace_add("write", lambda *_: self._draw())
        except Exception:  # noqa: BLE001
            pass

    def _set_hover(self, on):
        self._hover = on
        self._draw()

    def _value(self):
        try:
            return float(self.var.get())
        except Exception:  # noqa: BLE001
            return self.lo

    def _from_x(self, x):
        w = max(1, self.winfo_width())
        left, right = 8.0, w - 8.0
        t = (min(max(float(x), left), right) - left) / max(1.0, right - left)
        val = self.lo + t * (self.hi - self.lo)
        if self.step > 0:
            val = self.lo + round((val - self.lo) / self.step) * self.step
        val = round(min(self.hi, max(self.lo, val)), 4)
        self.var.set(val)
        self._draw()
        if self.command is not None:
            self.command(val)

    def _on_press(self, e):
        self._drag = True
        self._from_x(e.x)

    def _on_drag(self, e):
        if self._drag:
            self._from_x(e.x)

    def _on_release(self, _e):
        self._drag = False
        self._draw()

    def _on_wheel(self, e):
        delta = (self.hi - self.lo) * (0.05 if e.delta > 0 else -0.05)
        val = min(self.hi, max(self.lo, self._value() + delta))
        if self.step > 0:
            val = self.lo + round((val - self.lo) / self.step) * self.step
        val = round(val, 4)
        self.set(val)
        self._draw()
        if self.command is not None:
            self.command(val)

    def get(self):
        return self._value()

    def set(self, value):
        try:
            self.var.set(min(self.hi, max(self.lo, float(value))))
        except Exception:  # noqa: BLE001
            pass

    def _draw(self):
        self.delete("all")
        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        cy = h / 2.0
        left, right = 8.0, w - 8.0
        if right <= left:
            return
        val = self._value()
        t = min(1.0, max(0.0, (val - self.lo) / max(1e-9, self.hi - self.lo)))
        tx = left + t * (right - left)
        self.create_line(left, cy, right, cy, width=3, capstyle=tk.ROUND, fill="#2e2e2e")
        if tx > left + 0.5:
            self.create_line(left, cy, tx, cy, width=3, capstyle=tk.ROUND, fill="#c8c8c8")
        r = 6 if (self._hover or self._drag) else 5
        self.create_oval(tx - r, cy - r, tx + r, cy + r, fill="#f2f2f2", outline="")


class TabButton(tk.Canvas):
    """Plain text tab with an underline on the active one."""

    def __init__(self, parent, text, command, *, bg=BG):
        self.font = tkfont.Font(font=(FONT, 10))
        self.font_bold = tkfont.Font(font=(FONT, 10, "bold"))
        width = max(self.font.measure(text), self.font_bold.measure(text)) + 30
        super().__init__(parent, width=width, height=34, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.text = text
        self.command = command
        self.active = False
        self._hover = False
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<ButtonRelease-1>", self._on_click)

    def _set_hover(self, on):
        self._hover = on
        self._draw()

    def _on_click(self, e):
        if 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self.command()

    def set_active(self, on):
        if on != self.active:
            self.active = on
            self._draw()

    def _draw(self):
        self.delete("all")
        w = max(self.winfo_width(), int(float(self.cget("width"))))
        h = self.winfo_height() or 34
        fg = TEXT if (self.active or self._hover) else MUTED
        font = self.font_bold if self.active else self.font
        self.create_text(15, h / 2.0 - 1, text=self.text, anchor="w", fill=fg, font=font)
        if self.active:
            self.create_line(15, h - 1, 15 + font.measure(self.text), h - 1, fill=TEXT, width=2)


class TabBar(tk.Frame):
    """Text tab strip with a ttk.Notebook-compatible subset of API."""

    def __init__(self, parent, *, bg=BG):
        super().__init__(parent, bg=bg)
        self._panes = []
        self._tabs = []
        self._active = -1
        self._row = tk.Frame(self, bg=bg)
        self._row.pack(fill=tk.X)
        tk.Frame(self, bg=BORDER_SOFT, height=1).pack(fill=tk.X)

    def add(self, widget, text=""):
        self._panes.append((str(text), widget))
        idx = len(self._panes) - 1
        tab = TabButton(self._row, str(text), lambda i=idx: self.select(i), bg=BG)
        tab.pack(side=tk.LEFT, padx=(0, 4))
        self._tabs.append(tab)
        if self._active < 0:
            self.select(0)

    def tab(self, index, option="text"):
        if option == "text":
            return self._panes[int(index)][0]
        return ""

    def index(self, what):
        if what == "end":
            return len(self._panes)
        raise tk.TclError(f"bad tab index {what!r}")

    def select(self, which):
        if isinstance(which, str) and not which.lstrip("-").isdigit():
            for i, (_t, w) in enumerate(self._panes):
                if str(w) == which:
                    which = i
                    break
        idx = int(which)
        if not (0 <= idx < len(self._panes)):
            return
        self._active = idx
        for i, tab in enumerate(self._tabs):
            tab.set_active(i == idx)
        self._panes[idx][1].tkraise()

    def current(self):
        return self._active


class RemoteFaceSwapUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Face Swap")
        self.root.geometry("640x778")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)
        self._apply_theme()

        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.45,
        )

        self.src_bgr = None
        self.display_img = None
        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.drag_start = None
        self.last_box = None  # (x, y, w, h) in canvas coords

        # ------------------------------- Header ------------------------------- #
        header = tk.Frame(root, bg=BG)
        header.pack(fill=tk.X, padx=20, pady=(12, 4))
        tk.Label(
            header, text="Face Swap", font=(FONT, 15, "bold"), fg=TEXT, bg=BG, anchor="w",
        ).pack(side=tk.LEFT)
        self.state_text = tk.StringVar(value="Off")
        self.close_button = FlatButton(
            header, "Close App", self.close_app, style="secondary",
            height=26, font=(FONT, 8), padx=10, canvas_bg=BG,
        )
        self.close_button.pack(side=tk.RIGHT, padx=(0, 12), pady=(2, 0))
        self.state_label = tk.Label(
            header, textvariable=self.state_text, font=(FONT, 9), fg=MUTED, bg=BG, anchor="e",
        )
        self.state_label.pack(side=tk.RIGHT, padx=(0, 12), pady=(4, 0))

        # ------------------------------- Tabs --------------------------------- #
        self.notebook = TabBar(root, bg=BG)
        self.notebook.pack(fill=tk.X, padx=20, pady=(2, 0))

        self.content = tk.Frame(root, bg=BG)
        self.content.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 0))
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)
        self.face_tab = tk.Frame(self.content, bg=BG)
        self.settings_tab = tk.Frame(self.content, bg=BG)
        self.face_tab.grid(row=0, column=0, sticky="nsew")
        self.settings_tab.grid(row=0, column=0, sticky="nsew")

        # ---------------------------- Status bar ------------------------------ #
        status_bar = tk.Frame(root, bg=BG)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(status_bar, bg=BORDER_SOFT, height=1).pack(fill=tk.X, side=tk.TOP)
        status_inner = tk.Frame(status_bar, bg=BG)
        status_inner.pack(fill=tk.X)
        self.status_var = tk.StringVar(
            value="Pick a face picture, then press Apply Face — Go Live."
        )
        self._status_dot = tk.Canvas(status_inner, width=16, height=16, bg=BG, highlightthickness=0, bd=0)
        self._dot_id = self._status_dot.create_oval(5, 5, 11, 11, fill=GREEN, outline="")
        self._status_dot.pack(side=tk.LEFT, padx=(14, 0), pady=9)
        tk.Label(
            status_inner, textvariable=self.status_var, fg=MUTED, bg=BG,
            font=(FONT, 9), anchor="w", justify="left", padx=6, pady=10,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ------------------------------ Face tab ------------------------------ #
        self.notebook.add(self.face_tab, text="Face")
        self.notebook.add(self.settings_tab, text="Settings")

        preview_card = tk.Frame(
            self.face_tab, bg=BG, highlightthickness=1, highlightbackground=BORDER_SOFT,
        )
        preview_card.pack(pady=(12, 0))
        self.canvas_size = 470
        self.canvas = tk.Canvas(
            preview_card, width=self.canvas_size, height=self.canvas_size,
            bg=BG, highlightthickness=0, bd=0, cursor="fleur",
        )
        self.canvas.pack(padx=8, pady=8)

        self.canvas.bind("<ButtonPress-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_drag_move)
        self.canvas.bind("<MouseWheel>", self.on_zoom)
        # You can also drop an image file straight onto the big preview box.
        self._register_drop(self.canvas, self._on_canvas_drop)

        zoom_frame = tk.Frame(self.face_tab, bg=BG)
        zoom_frame.pack(fill=tk.X, padx=8, pady=(8, 0))
        tk.Label(
            zoom_frame, text="Zoom", font=(FONT, 9), fg=MUTED, bg=BG,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.zoom_var = tk.DoubleVar(value=1.0)
        self.zoom_slider = ModernSlider(
            zoom_frame, 0.2, 3.0, self.zoom_var, command=self.on_slider_zoom,
            step=0.05, height=24, canvas_bg=BG,
        )
        self.zoom_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        self.zoom_readout = tk.StringVar(value="100%")
        tk.Label(
            zoom_frame, textvariable=self.zoom_readout, width=5, anchor="e",
            font=(FONT, 9), fg=TEXT, bg=BG,
        ).pack(side=tk.RIGHT)

        actions = tk.Frame(self.face_tab, bg=BG)
        actions.pack(fill=tk.X, padx=8, pady=(10, 4))
        for col in range(6):
            actions.grid_columnconfigure(col, weight=1, uniform="actions")
        FlatButton(actions, "Choose Image", self.choose_image, style="secondary", height=34,
                   font=(FONT, 9), canvas_bg=BG).grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=(0, 4))
        FlatButton(actions, "Auto-Center", self.auto_center_face, style="secondary", height=34,
                   font=(FONT, 9), canvas_bg=BG).grid(
            row=0, column=2, columnspan=2, sticky="ew", padx=4)
        self.drag_btn = FlatButton(actions, "Drag Copy", self.start_screen_snip, style="secondary",
                                   height=34, font=(FONT, 9), canvas_bg=BG)
        self.drag_btn.grid(row=0, column=4, columnspan=2, sticky="ew", padx=(4, 0))
        self.apply_btn = FlatButton(actions, "Apply Face — Go Live", self.scan_and_send,
                                    style="primary", height=40, font=(FONT, 10, "bold"), canvas_bg=BG)
        self.apply_btn.grid(row=1, column=0, columnspan=4, sticky="ew", padx=(0, 4), pady=(8, 0))
        self.normal_btn = FlatButton(actions, "Normal Face", self.normal_face, style="secondary",
                                     height=40, font=(FONT, 10), canvas_bg=BG)
        self.normal_btn.grid(row=1, column=4, columnspan=2, sticky="ew", padx=(4, 0), pady=(8, 0))

        self._build_settings_tab()
        self.redraw()
        self._show_startup_status()

    # ------------------------------- theming -------------------------------- #

    def _apply_theme(self) -> None:
        self.root.option_add("*TCombobox*Listbox.background", FIELD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#2a2a2a")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.borderWidth", "0")
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TCombobox", fieldbackground=FIELD, background=FIELD, foreground=TEXT,
            arrowcolor="#bdbdbd", bordercolor="#2c2c2c", lightcolor=FIELD,
            darkcolor=FIELD, padding=(8, 4), selectbackground=FIELD,
            selectforeground=TEXT, insertcolor=TEXT,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD)],
            foreground=[("readonly", TEXT)],
            background=[("active", "#1e1e1e"), ("readonly", FIELD)],
            bordercolor=[("focus", "#3a3a3a"), ("hover", "#343434"), ("!focus", "#2c2c2c")],
            lightcolor=[("readonly", FIELD)], darkcolor=[("readonly", FIELD)],
        )

    def _set_state_badge(self, on: bool) -> None:
        self.state_text.set("Swap on" if on else "Swap off")
        self.state_label.configure(fg=GREEN if on else MUTED)

    def _set_status_dot(self, color: str) -> None:
        try:
            self._status_dot.itemconfigure(self._dot_id, fill=color)
        except Exception:  # noqa: BLE001
            pass

    def close_app(self) -> None:
        """Close both apps: stop the webcam worker (preview window, camera)
        and then this remote window."""
        try:
            self.status_var.set("Closing Face Swap…")
            self.root.update_idletasks()
        except Exception:  # noqa: BLE001
            pass
        stop_worker_processes()
        try:
            os.remove(os.path.join(BASE_DIR, "worker.pid"))
        except OSError:
            pass
        try:
            self.root.destroy()
        except Exception:  # noqa: BLE001
            pass

    def _show_startup_status(self) -> None:
        cfg = self._read_config()
        on = bool(cfg.get("enabled") and cfg.get("source_image"))
        self._set_state_badge(on)
        self._set_status_dot(GREEN if on else OFF_DOT)
        if on:
            self.status_var.set(
                "Swap is on — your selected face is live. Press Normal Face to turn it off."
            )
        else:
            self.status_var.set(
                "Swap is off — choose a face picture, then press Apply Face — Go Live."
            )

    # ------------------------------ Settings tab ---------------------------- #

    def _heading(self, parent, text: str) -> tk.Label:
        return tk.Label(
            parent, text=text, font=(FONT, 9, "bold"), fg=TEXT, bg=BG, anchor="w",
        )

    def _build_settings_tab(self) -> None:
        self.setting_vars = {}
        self.readout_vars = {}
        self.hint_var = tk.StringVar(value="Move a slider, then press Apply Settings. Changes go live on the webcam right away.")
        wrap = 560

        body = tk.Frame(self.settings_tab, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=4, pady=(12, 2))
        body.grid_columnconfigure(0, weight=1)

        row = 0
        self.camera_vars = {}
        self._heading(body, "Camera").grid(row=row, column=0, sticky="w", pady=(0, 5))
        row += 1
        cam_row = tk.Frame(body, bg=BG)
        cam_row.grid(row=row, column=0, sticky="ew", pady=(0, 2))
        row += 1
        for i, (key, label, values, combo_width) in enumerate((
            ("resolution", "Resolution", RESOLUTION_CHOICES, 13),
            ("fps", "Frame rate", FPS_CHOICES, 5),
        )):
            cell = tk.Frame(cam_row, bg=BG)
            cell.grid(row=0, column=i, sticky="w", padx=(0 if i == 0 else 18, 0))
            tk.Label(
                cell, text=label, font=(FONT, 8), fg=MUTED, bg=BG, anchor="w",
            ).pack(anchor="w", pady=(0, 3))
            var = tk.StringVar(value="")
            self.camera_vars[key] = var
            combo = ttk.Combobox(
                cell, textvariable=var, values=values, state="readonly",
                width=combo_width, font=(FONT, 9),
            )
            combo.pack(anchor="w")
            combo.bind("<<ComboboxSelected>>", lambda _e, k=key: self._on_camera_change(k))

        # Camera device picker: named cameras (real webcam + virtual cameras
        # like OBS Virtual Camera).  Picking one switches the webcam live.
        self.camera_vars["camera_index"] = tk.StringVar(value=str(CAMERA_DEFAULTS["camera_index"]))
        self._camera_devices: List[Tuple[int, str]] = []
        self.camera_device_var = tk.StringVar(value="")
        dev_cell = tk.Frame(cam_row, bg=BG)
        dev_cell.grid(row=0, column=2, sticky="w", padx=(18, 0))
        tk.Label(
            dev_cell, text="Camera device", font=(FONT, 8), fg=MUTED, bg=BG, anchor="w",
        ).pack(anchor="w", pady=(0, 3))
        dev_line = tk.Frame(dev_cell, bg=BG)
        dev_line.pack(anchor="w")
        self.camera_device_combo = ttk.Combobox(
            dev_line, textvariable=self.camera_device_var, values=[], state="readonly",
            width=25, font=(FONT, 9),
        )
        self.camera_device_combo.pack(side=tk.LEFT)
        self.camera_device_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_camera_device_pick()
        )
        FlatButton(
            dev_line, "Rescan", self.refresh_camera_devices, style="secondary",
            height=27, font=(FONT, 8), padx=9, canvas_bg=BG,
        ).pack(side=tk.LEFT, padx=(6, 0))
        self._load_camera_devices()

        for group_name, specs in SETTINGS_GROUPS:
            tk.Frame(body, bg=BORDER_SOFT, height=1).grid(row=row, column=0, sticky="ew", pady=(8, 8))
            row += 1
            self._heading(body, group_name).grid(row=row, column=0, sticky="w", pady=(0, 3))
            row += 1
            grid = tk.Frame(body, bg=BG)
            grid.grid(row=row, column=0, sticky="ew")
            grid.grid_columnconfigure(1, weight=1)
            row += 1
            for r, (key, label, lo, hi, res, default, _hint) in enumerate(specs):
                var = tk.DoubleVar(value=float(default))
                self.setting_vars[key] = var
                read_var = tk.StringVar(value=self._fmt_setting(key, float(default)))
                self.readout_vars[key] = read_var
                tk.Label(
                    grid, text=label, font=(FONT, 9), fg="#cfcfcf", bg=BG,
                    anchor="w", width=17,
                ).grid(row=r, column=0, sticky="w", pady=1)
                ModernSlider(
                    grid, lo, hi, var, command=lambda val, k=key: self._on_setting_change(k, val),
                    step=res, height=24, canvas_bg=BG,
                ).grid(row=r, column=1, sticky="ew", padx=(6, 10), pady=1)
                tk.Label(
                    grid, textvariable=read_var, width=5, anchor="e",
                    font=(FONT, 9), fg=TEXT, bg=BG,
                ).grid(row=r, column=2, sticky="e", pady=1)

        tk.Frame(body, bg=BORDER_SOFT, height=1).grid(row=row, column=0, sticky="ew", pady=(8, 6))
        row += 1
        tk.Label(
            body, textvariable=self.hint_var, wraplength=wrap, justify="left",
            fg=MUTED, bg=BG, font=(FONT, 9), anchor="w",
        ).grid(row=row, column=0, sticky="w", pady=(0, 8), padx=1)
        row += 1

        btn_row = tk.Frame(body, bg=BG)
        btn_row.grid(row=row, column=0, sticky="ew")
        btn_row.grid_columnconfigure(0, weight=2)
        btn_row.grid_columnconfigure(1, weight=1)
        btn_row.grid_columnconfigure(2, weight=1)
        FlatButton(
            btn_row, "Apply Settings", self.apply_settings, style="primary",
            height=36, font=(FONT, 10, "bold"), canvas_bg=BG,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        FlatButton(
            btn_row, "Reset Defaults", self.reset_settings, style="secondary",
            height=36, font=(FONT, 9), canvas_bg=BG,
        ).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        FlatButton(
            btn_row, "Reload From File", self.reload_settings, style="secondary",
            height=36, font=(FONT, 9), canvas_bg=BG,
        ).grid(row=0, column=2, sticky="ew")

        self._load_settings_from_config()

    @staticmethod
    def _fmt_setting(key: str, value: float) -> str:
        return f"{value:.1f}" if key == "edge_feather" else f"{value:.2f}"

    def _set_setting_values(self, values: dict) -> None:
        for key, val in values.items():
            spec = SETTINGS_SPECS.get(key)
            if spec is None:
                continue
            lo, hi = float(spec[2]), float(spec[3])
            try:
                fval = max(lo, min(hi, float(val)))
            except (TypeError, ValueError):
                fval = float(spec[5])
            self.setting_vars[key].set(fval)
            self.readout_vars[key].set(self._fmt_setting(key, fval))

    def _on_setting_change(self, key: str, val) -> None:
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return
        self.readout_vars[key].set(self._fmt_setting(key, fval))
        spec = SETTINGS_SPECS.get(key)
        if spec is not None:
            self.hint_var.set(f"{spec[1]}: {spec[6]}")

    def _settings_defaults(self) -> dict:
        return {key: float(spec[5]) for key, spec in SETTINGS_SPECS.items()}

    @staticmethod
    def _fmt_resolution(width: int, height: int) -> str:
        return f"{int(width)} x {int(height)}"

    def _on_camera_change(self, key: str) -> None:
        if key == "camera_index":
            self.hint_var.set(
                "Camera number: which webcam the worker opens "
                "(use 1 if the preview shows the wrong camera)."
            )
        else:
            self.hint_var.set(
                "Resolution / frame rate: the preview reopens the webcam live and resizes "
                "itself (a brief black flash is normal). Pick a size your webcam supports."
            )

    def _load_camera_devices(self) -> None:
        self._camera_devices = list_camera_devices()
        self.camera_device_combo.configure(values=self._camera_device_labels())
        self._sync_camera_device()

    def refresh_camera_devices(self) -> None:
        self._load_camera_devices()
        names = ", ".join(name for _i, name in self._camera_devices)
        self.hint_var.set(f"Found {len(self._camera_devices)} camera device(s): {names}.")
        self.status_var.set("Camera list refreshed")

    def _camera_device_labels(self) -> List[str]:
        return [f"{idx} — {name}" for idx, name in self._camera_devices]

    def _sync_camera_device(self) -> None:
        try:
            idx = int(float(self.camera_vars["camera_index"].get()))
        except (TypeError, ValueError):
            idx = int(CAMERA_DEFAULTS["camera_index"])
        for dev_idx, name in self._camera_devices:
            if dev_idx == idx:
                label = f"{dev_idx} — {name}"
                break
        else:
            label = f"{idx} — Camera {idx}"
            self._camera_devices.append((idx, f"Camera {idx}"))
            self._camera_devices.sort(key=lambda d: d[0])
            self.camera_device_combo.configure(values=self._camera_device_labels())
        self.camera_device_var.set(label)

    def _on_camera_device_pick(self) -> None:
        m = re.match(r"^\s*(\d+)\s*[—\-]", self.camera_device_var.get())
        if not m:
            return
        idx = max(0, min(9, int(m.group(1))))
        self.camera_vars["camera_index"].set(str(idx))
        name = next((n for i, n in self._camera_devices if i == idx), f"Camera {idx}")
        cfg = self._read_config()
        cfg["camera_index"] = idx
        cfg.setdefault("width", CAMERA_DEFAULTS["width"])
        cfg.setdefault("height", CAMERA_DEFAULTS["height"])
        cfg.setdefault("fps", CAMERA_DEFAULTS["fps"])
        try:
            self._write_config(cfg)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not write config: {exc}")
            return
        self._sync_camera_device()
        self.hint_var.set(
            f"Camera device switched to {name} (camera {idx}). The preview reopens the webcam "
            "live; if it stays on the old camera, that device could not be opened."
        )
        self.status_var.set(f"Camera device: {name} — switching webcam now")

    def _set_camera_values(self, width: int, height: int, fps: int, camera_index: int) -> None:
        self.camera_vars["resolution"].set(self._fmt_resolution(width, height))
        self.camera_vars["fps"].set(str(int(fps)))
        self.camera_vars["camera_index"].set(str(int(camera_index)))
        if hasattr(self, "camera_device_combo"):
            self._sync_camera_device()

    @staticmethod
    def _parse_resolution(text: str) -> Optional[Tuple[int, int]]:
        m = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$", str(text or ""))
        if not m:
            return None
        return int(m.group(1)), int(m.group(2))

    def _gather_camera(self) -> dict:
        res = self._parse_resolution(self.camera_vars["resolution"].get())
        if res is None:
            res = (CAMERA_DEFAULTS["width"], CAMERA_DEFAULTS["height"])
        width = max(160, min(3840, res[0]))
        height = max(120, min(2160, res[1]))
        width -= width % 2
        height -= height % 2
        try:
            fps = int(float(self.camera_vars["fps"].get()))
        except (TypeError, ValueError):
            fps = CAMERA_DEFAULTS["fps"]
        fps = max(5, min(120, fps))
        try:
            cam = int(float(self.camera_vars["camera_index"].get()))
        except (TypeError, ValueError):
            cam = CAMERA_DEFAULTS["camera_index"]
        cam = max(0, min(9, cam))
        return {"width": width, "height": height, "fps": fps, "camera_index": cam}

    def _load_settings_from_config(self) -> None:
        cfg = self._read_config()
        defaults = self._settings_defaults()
        values = {}
        for key, default in defaults.items():
            try:
                values[key] = float(cfg.get(key, default))
            except (TypeError, ValueError):
                values[key] = default
        self._set_setting_values(values)

        def cam_int(key: str) -> int:
            try:
                return int(float(cfg.get(key, CAMERA_DEFAULTS[key])))
            except (TypeError, ValueError):
                return int(CAMERA_DEFAULTS[key])

        self._set_camera_values(
            max(160, min(3840, cam_int("width"))),
            max(120, min(2160, cam_int("height"))),
            max(5, min(120, cam_int("fps"))),
            max(0, min(9, cam_int("camera_index"))),
        )

    def _gather_settings(self) -> dict:
        vals = {}
        for key, spec in SETTINGS_SPECS.items():
            try:
                fval = float(self.setting_vars[key].get())
            except (TypeError, ValueError):
                fval = float(spec[5])
            lo, hi = float(spec[2]), float(spec[3])
            vals[key] = round(max(lo, min(hi, fval)), 4)
        # "Moving steadiness" can never exceed "Still steadiness".
        if vals.get("min_smooth", 0.0) > vals.get("max_smooth", 0.0):
            vals["max_smooth"] = vals["min_smooth"]
        vals.update(self._gather_camera())
        return vals

    def _save_settings(self, vals: dict) -> bool:
        cfg = self._read_config()
        cfg.update(vals)
        cfg.setdefault("camera_index", 0)
        cfg.setdefault("width", 1280)
        cfg.setdefault("height", 720)
        cfg.setdefault("fps", 30)
        try:
            self._write_config(cfg)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not write config: {exc}")
            return False
        return True

    def apply_settings(self) -> None:
        vals = self._gather_settings()
        if not self._save_settings(vals):
            return
        self._set_setting_values(vals)  # reflect clamped values back on the sliders
        self._set_camera_values(vals["width"], vals["height"], vals["fps"], vals["camera_index"])
        self.status_var.set("Settings applied — live on the webcam now (no restart needed)")

    def reset_settings(self) -> None:
        vals = self._settings_defaults()
        vals.update(CAMERA_DEFAULTS)
        if not self._save_settings(vals):
            return
        self._set_setting_values(vals)
        self._set_camera_values(
            CAMERA_DEFAULTS["width"], CAMERA_DEFAULTS["height"],
            CAMERA_DEFAULTS["fps"], CAMERA_DEFAULTS["camera_index"],
        )
        self.hint_var.set("All settings are back to their defaults.")
        self.status_var.set("Settings reset to defaults — live on the webcam now")

    def reload_settings(self) -> None:
        self._load_settings_from_config()
        self.status_var.set("Settings reloaded from swap_config.json")

    def detect_face_bbox(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.mp_face_mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            xs = [p.x * w for p in lm]
            ys = [p.y * h for p in lm]
            x0, x1 = max(0, min(xs)), min(w, max(xs))
            y0, y1 = max(0, min(ys)), min(h, max(ys))
            # Pad slightly for forehead/chin context
            pad_x = (x1 - x0) * 0.22
            pad_y_top = (y1 - y0) * 0.30
            pad_y_bot = (y1 - y0) * 0.18
            bx0 = max(0, int(x0 - pad_x))
            by0 = max(0, int(y0 - pad_y_top))
            bx1 = min(w, int(x1 + pad_x))
            by1 = min(h, int(y1 + pad_y_bot))
            if bx1 - bx0 > 40 and by1 - by0 > 40:
                return (bx0, by0, bx1 - bx0, by1 - by0)
        return None

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a Face Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff *.jfif *.avif *.heic"),
                ("All files", "*.*"),
            ]
        )
        if not path:
            return
        img = load_image_file(path)
        if img is None:
            messagebox.showerror("Error", f"Could not open that image file:\n{path}")
            return

        self.src_bgr = img
        self.auto_center_face(prefix=os.path.basename(path))

    # ------------------------- drag & drop an image ------------------------- #

    @staticmethod
    def _dnd_available(widget) -> bool:
        return DND_FILES is not None and hasattr(widget, "drop_target_register")

    def _register_drop(self, widget, handler) -> bool:
        if not self._dnd_available(widget):
            return False
        try:
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", handler)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[remote] Drag-and-drop registration failed: {exc}")
            return False

    def _apply_image_path(self, path: str) -> bool:
        """Load `path` into the crop box, auto-centered on its face."""
        img = load_image_file(path)
        if img is None or img.size == 0:
            return False
        self.src_bgr = img
        self.auto_center_face(prefix=os.path.basename(path))
        self.status_var.set(
            f"Dropped: {os.path.basename(path)} ({img.shape[1]}x{img.shape[0]}) — drag/zoom, then Scan & Send"
        )
        return True

    def _drop_first_image(self, data) -> Optional[str]:
        """Return an error message if nothing loaded, '' on success, None if no file."""
        paths = parse_drop_paths(data)
        tried = False
        for p in paths:
            if os.path.isfile(p):
                tried = True
                if self._apply_image_path(p):
                    return ""
                return f"Could not open that image file:\n{p}"
        return None if not tried else "Could not open that image file."

    def _on_canvas_drop(self, event):
        result = self._drop_first_image(getattr(event, "data", ""))
        if result:
            messagebox.showerror("Drag Copy Face", result)
        elif result is None:
            messagebox.showwarning("Drag Copy Face", "Drop an image file (png, jpg, webp, bmp, gif ...).")
        return getattr(event, "action", None)

    # ---------------- copy a face from anywhere on the screen --------------- #

    @staticmethod
    def _virtual_screen():
        """(x, y, width, height) of the whole desktop, including other monitors."""
        try:
            import ctypes

            user32 = ctypes.windll.user32
            x, y = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)   # SM_X/YVIRTUALSCREEN
            w, h = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)   # SM_CX/CYVIRTUALSCREEN
            if w > 0 and h > 0:
                return int(x), int(y), int(w), int(h)
        except Exception:  # noqa: BLE001
            pass
        return 0, 0, 0, 0

    @staticmethod
    def _snip_event_xy(event):
        """Mouse coordinates from a Tk event or a simple (x, y) tuple/object."""
        if hasattr(event, "x") and hasattr(event, "y"):
            return int(event.x), int(event.y)
        return int(event[0]), int(event[1])

    def start_screen_snip(self) -> None:
        """
        'Drag Copy Face': hide this window, freeze the screen, and let the user
        drag a selection box over any picture / video / web page on screen.
        The selected region is copied straight into the face crop box.
        """
        win = getattr(self, "_snip_win", None)
        if win is not None:
            try:
                win.lift()
                win.focus_force()
                return
            except Exception:  # noqa: BLE001
                self._snip_win = None
        self.status_var.set("Drag a box around the face on screen (Esc / right-click cancels) ...")
        self.root.withdraw()  # don't let this window block what you want to copy
        self.root.after(220, self._open_snip_overlay)

    def _open_snip_overlay(self) -> None:
        try:
            shot = ImageGrab.grab(all_screens=True)
        except Exception as exc:  # noqa: BLE001
            self._restore_root()
            messagebox.showerror("Drag Copy Face", f"Could not capture the screen:\n{exc}")
            return

        vx, vy, vw, vh = self._virtual_screen()
        if vw <= 0 or vh <= 0:
            vx, vy, vw, vh = 0, 0, shot.width, shot.height
        self._snip_shot = shot
        self._snip_vw, self._snip_vh = vw, vh
        self._snip_state = {"x0": None, "y0": None, "rect": None, "label": None, "label_bg": None}

        win = tk.Toplevel(self.root)
        self._snip_win = win
        win.overrideredirect(True)
        try:
            win.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass
        # Tk geometry: negative offsets must be written "+-795" (a bare "-795"
        # means "from the bottom/right edge" and would shift the overlay).
        win.geometry(f"{vw}x{vh}+{vx}+{vy}")
        win.configure(bg="black")

        canvas = tk.Canvas(win, highlightthickness=0, bd=0, bg="black", cursor="crosshair")
        canvas.pack(fill=tk.BOTH, expand=True)
        self._snip_canvas = canvas

        # Dimmed frozen screenshot covers the whole desktop.
        dim = ImageEnhance.Brightness(shot).enhance(0.62)
        photo = ImageTk.PhotoImage(dim)
        win._shot_photo = photo  # keep a reference so Tk doesn't garbage-collect it
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)

        cx = vw // 2
        canvas.create_rectangle(cx - 365, 14, cx + 365, 50, fill="#101010", outline="#00ff88", width=1)
        canvas.create_text(
            cx, 32,
            text="Drag a box around a face on screen to copy it   ·   Esc / right-click = cancel",
            fill="#e8ffe8", font=("Segoe UI", 13, "bold"),
        )

        canvas.bind("<ButtonPress-1>", self._snip_press)
        canvas.bind("<B1-Motion>", self._snip_move)
        canvas.bind("<ButtonRelease-1>", self._snip_release)
        canvas.bind("<Button-3>", self._snip_cancel)
        win.bind("<Escape>", self._snip_cancel)
        win.bind("<Button-3>", self._snip_cancel)
        try:
            win.update_idletasks()
            win.focus_force()
        except Exception:  # noqa: BLE001
            pass

    def _snip_pt(self, event):
        x, y = self._snip_event_xy(event)
        return max(0, min(self._snip_vw, x)), max(0, min(self._snip_vh, y))

    def _snip_scale(self):
        # Tk canvas coords -> real pixels of the grabbed screenshot (handles DPI scaling).
        return (
            self._snip_shot.width / float(max(1, self._snip_vw)),
            self._snip_shot.height / float(max(1, self._snip_vh)),
        )

    def _snip_press(self, event):
        st = getattr(self, "_snip_state", None)
        if not st or self._snip_canvas is None:
            return
        x, y = self._snip_pt(event)
        st["x0"], st["y0"] = x, y
        if st["rect"] is not None:
            self._snip_canvas.delete(st["rect"])
        st["rect"] = self._snip_canvas.create_rectangle(
            x, y, x, y, outline="#00ff88", width=2, dash=(6, 4)
        )

    def _snip_move(self, event):
        st = getattr(self, "_snip_state", None)
        if not st or st["x0"] is None or self._snip_canvas is None:
            return
        canvas = self._snip_canvas
        x, y = self._snip_pt(event)
        x0, y0 = st["x0"], st["y0"]
        left, top, right, bottom = min(x0, x), min(y0, y), max(x0, x), max(y0, y)
        canvas.coords(st["rect"], left, top, right, bottom)
        sx, sy = self._snip_scale()
        text = f"{int(round((right - left) * sx))} x {int(round((bottom - top) * sy))}"
        if st["label"] is None:
            st["label_bg"] = canvas.create_rectangle(0, 0, 0, 0, fill="#101010", outline="#00ff88")
            st["label"] = canvas.create_text(
                0, 0, text=text, fill="#ffffff", font=("Segoe UI", 10, "bold"), anchor="nw"
            )
        canvas.itemconfigure(st["label"], text=text)
        canvas.coords(st["label"], left + 9, top + 7)
        bbox = canvas.bbox(st["label"])
        if bbox:
            canvas.coords(st["label_bg"], bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2)
        canvas.tag_raise(st["label_bg"])
        canvas.tag_raise(st["label"])

    def _snip_release(self, event):
        st = getattr(self, "_snip_state", None)
        if not st or st["x0"] is None:
            return
        x, y = self._snip_pt(event)
        x0, y0 = st["x0"], st["y0"]
        shot = self._snip_shot
        sx, sy = self._snip_scale()
        self._close_snip_overlay()

        left, top, right, bottom = min(x0, x), min(y0, y), max(x0, x), max(y0, y)
        box = (
            int(round(left * sx)), int(round(top * sy)),
            int(round(right * sx)), int(round(bottom * sy)),
        )
        if box[2] - box[0] < 16 or box[3] - box[1] < 16:
            self.status_var.set("Screen copy cancelled — drag a bigger box around the face")
            return
        try:
            crop = shot.crop(box).convert("RGB")
            bgr = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Drag Copy Face", f"Could not read the copied region:\n{exc}")
            return
        self.src_bgr = np.ascontiguousarray(bgr)
        self.auto_center_face(prefix=f"Screen copy {crop.width}x{crop.height}")
        self.status_var.set(self.status_var.get() + " — drag/zoom, then Scan & Send")

    def _snip_cancel(self, event=None):  # noqa: ANN001
        self._close_snip_overlay()
        self.status_var.set("Screen copy cancelled")

    def _close_snip_overlay(self) -> None:
        win = getattr(self, "_snip_win", None)
        self._snip_win = None
        self._snip_canvas = None
        self._snip_state = {"x0": None, "y0": None, "rect": None, "label": None, "label_bg": None}
        if win is not None:
            try:
                win.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._restore_root()

    def _restore_root(self) -> None:
        try:
            self.root.deiconify()
            self.root.lift()
        except Exception:  # noqa: BLE001
            pass

    def auto_center_face(self, prefix: str = "Image") -> None:
        if self.src_bgr is None:
            return
        h, w = self.src_bgr.shape[:2]
        bbox = self.detect_face_bbox(self.src_bgr)
        margin = (self.canvas_size - CROP_SIZE // 2) // 2
        box_size = CROP_SIZE // 2  # 256px guide inside 420px canvas

        if bbox is not None:
            bx, by, bw, bh = bbox
            target_scale = (box_size * 0.85) / max(bw, bh)
            self.zoom = max(0.2, min(3.0, target_scale))
            face_cx = (bx + bw / 2.0) * self.zoom
            face_cy = (by + bh / 2.0) * self.zoom
            img_cx = (w * self.zoom) / 2.0
            img_cy = (h * self.zoom) / 2.0
            self.offset_x = img_cx - face_cx
            self.offset_y = img_cy - face_cy
            self.status_var.set(f"{prefix}: Face auto-centered")
        else:
            fit_scale = min(self.canvas_size / w, self.canvas_size / h)
            self.zoom = max(0.2, min(3.0, fit_scale))
            self.offset_x = 0.0
            self.offset_y = 0.0
            self.status_var.set(f"{prefix}: No face auto-detected — drag/zoom manually")

        self._set_zoom_ui(round(self.zoom, 2))
        self.redraw()

    def _set_zoom_ui(self, value: float) -> None:
        self.zoom_slider.set(value)
        self.zoom_readout.set(f"{int(round(value * 100))}%")

    def on_drag_start(self, event) -> None:
        self.drag_start = (event.x, event.y)

    def on_drag_move(self, event) -> None:
        if self.src_bgr is None or self.drag_start is None:
            return
        self.offset_x += event.x - self.drag_start[0]
        self.offset_y += event.y - self.drag_start[1]
        self.drag_start = (event.x, event.y)
        self.redraw()

    def on_zoom(self, event) -> None:
        if self.src_bgr is None:
            return
        step = 0.1 if event.delta > 0 else -0.1
        self.zoom = max(0.2, min(3.0, self.zoom + step))
        self._set_zoom_ui(round(self.zoom, 2))
        self.redraw()

    def on_slider_zoom(self, val) -> None:
        self.zoom_readout.set(f"{int(round(float(val) * 100))}%")
        if self.src_bgr is None:
            return
        self.zoom = float(val)
        self.redraw()

    def render_canvas_bgr(self) -> np.ndarray:
        canvas = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        self.last_box = None
        if self.src_bgr is None:
            return canvas

        h, w = self.src_bgr.shape[:2]
        new_w = max(1, int(w * self.zoom))
        new_h = max(1, int(h * self.zoom))
        resized = cv2.resize(self.src_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        cx = int(self.canvas_size // 2 + self.offset_x - new_w // 2)
        cy = int(self.canvas_size // 2 + self.offset_y - new_h // 2)

        x0 = max(0, cx)
        y0 = max(0, cy)
        x1 = min(self.canvas_size, cx + new_w)
        y1 = min(self.canvas_size, cy + new_h)

        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = resized[y0 - cy:y1 - cy, x0 - cx:x1 - cx]

        bbox = self.detect_face_bbox(self.src_bgr)
        if bbox is not None:
            bx, by, bw, bh = bbox
            sx = cx + int(bx * self.zoom)
            sy = cy + int(by * self.zoom)
            sw = int(bw * self.zoom)
            sh = int(bh * self.zoom)
            self.last_box = (sx, sy, sw, sh)
        return canvas

    def redraw(self) -> None:
        self.canvas.delete("all")
        bgr = self.render_canvas_bgr()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.display_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.display_img)

        if self.src_bgr is None:
            cx = cy = self.canvas_size // 2
            self.canvas.create_text(
                cx, cy - 10, text="Drop an image here", fill="#c4c4c4",
                font=(FONT, 11),
            )
            self.canvas.create_text(
                cx, cy + 14, text="or click Choose Image", fill=DIM,
                font=(FONT, 9),
            )

        box_size = CROP_SIZE // 2
        margin = (self.canvas_size - box_size) // 2
        x0, y0 = margin, margin
        x1, y1 = margin + box_size, margin + box_size
        self.canvas.create_rectangle(
            x0, y0, x1, y1, outline="#262626", width=1, dash=(3, 5)
        )
        corner = 18
        for (cx0, cy0, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
            self.canvas.create_line(cx0, cy0, cx0 + dx * corner, cy0, fill="#d4d4d4", width=2)
            self.canvas.create_line(cx0, cy0, cx0, cy0 + dy * corner, fill="#d4d4d4", width=2)
        if self.last_box is not None:
            sx, sy, sw, sh = self.last_box
            self.canvas.create_rectangle(sx, sy, sx + sw, sy + sh, outline="#8ab4f8", width=1)

    @staticmethod
    def _read_config() -> dict:
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
                    cfg = json.load(f)
                if isinstance(cfg, dict):
                    return cfg
            except Exception:
                pass
        return {}

    @staticmethod
    def _write_config(cfg: dict) -> None:
        # Atomic replace so the worker never reads a half-written config.
        tmp = CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, CONFIG_PATH)

    def normal_face(self) -> None:
        """Turn the swap off: the worker fades back to the real (live) face."""
        cfg = self._read_config()
        cfg["enabled"] = False
        cfg.setdefault("camera_index", 0)
        cfg.setdefault("width", 1280)
        cfg.setdefault("height", 720)
        cfg.setdefault("fps", 30)
        try:
            self._write_config(cfg)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not write config: {exc}")
            return
        self._set_state_badge(False)
        self._set_status_dot(OFF_DOT)
        self.status_var.set("Normal face — swap off (press Apply Face — Go Live to swap again)")

    def scan_and_send(self) -> None:
        if self.src_bgr is None:
            messagebox.showwarning("No image", "Click 'Choose Pic / Image' first.")
            return

        canvas_bgr = self.render_canvas_bgr()
        box_size = CROP_SIZE // 2
        margin = (self.canvas_size - box_size) // 2
        cropped = canvas_bgr[margin:margin + box_size, margin:margin + box_size]
        cropped_up = cv2.resize(cropped, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_CUBIC)

        # Reject bad crops (like just a mouth) before sending to OBS
        bbox = self.detect_face_bbox(cropped_up)
        if bbox is None:
            messagebox.showwarning(
                "No full face detected",
                "Zoom out or drag so the full face (eyes, nose, chin) is inside the green box."
            )
            self.status_var.set("Scan blocked: no full face detected in crop")
            return

        for old in glob.glob(os.path.join(BASE_DIR, "active_face_*.png")):
            try:
                os.remove(old)
            except OSError:
                pass

        out_path = os.path.join(BASE_DIR, f"active_face_{int(time.time() * 1000)}.png")
        cv2.imwrite(out_path, cropped_up)

        cfg = self._read_config()
        cfg["source_image"] = out_path
        cfg["enabled"] = True
        cfg.setdefault("camera_index", 0)
        cfg.setdefault("width", 1280)
        cfg.setdefault("height", 720)
        cfg.setdefault("fps", 30)

        try:
            self._write_config(cfg)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not write config: {exc}")
            return

        self._set_state_badge(True)
        self._set_status_dot(GREEN)
        self.status_var.set(f"Live now — using {os.path.basename(out_path)}")


def _report_remote_crash() -> None:
    """Write remote_crash.log and show a dialog (double-clicked / pythonw has no console)."""
    import traceback

    tb = traceback.format_exc()
    try:
        with open(os.path.join(BASE_DIR, "remote_crash.log"), "w", encoding="utf-8") as f:
            f.write(tb)
    except OSError:
        pass
    try:
        r = tk.Tk()
        r.withdraw()
        last = tb.strip().splitlines()[-1] if tb.strip() else "Unknown error"
        messagebox.showerror(
            "Remote Face Swap - crashed",
            f"{last}\n\nDetails were written to remote_crash.log",
        )
        r.destroy()
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    try:
        root = None
        if TkinterDnD is not None:
            try:
                root = TkinterDnD.Tk()
            except Exception as exc:  # noqa: BLE001
                print(f"[remote] Drag-and-drop could not start ({exc}); using plain Tk.")
                root = None
        if root is None:
            root = tk.Tk()
        RemoteFaceSwapUI(root)
        root.mainloop()
    except Exception:  # noqa: BLE001
        _report_remote_crash()


if __name__ == "__main__":
    main()

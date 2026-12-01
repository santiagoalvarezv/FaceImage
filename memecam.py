"""
Meme Cam 67 - tu cámara lee tu expresión (cara + gesto de manos) y muestra el meme que más se parece.

Pon tus imágenes en la carpeta memes/ y ejecuta:  python memecam.py

Teclas (con la ventana seleccionada):
  T        entrenar: cara normal + todos los memes seguidos (imita el que salga)
  N        calibrar tu cara normal (así no sale meme cuando no haces nada)
  TAB      elegir meme (el marcado en amarillo abajo)
  C        copiar tu cara para el meme elegido (imítalo durante la cuenta atrás)
  H        activar / desactivar los gestos con las manos
  + / -    subir / bajar la exigencia de parecido
  R        recargar la carpeta memes/ (y volver a analizar las imágenes)
  Q / ESC  salir
"""
import json
from collections import Counter, deque
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).parent
MEMES_DIR = ROOT / "memes"
REFS_FILE = ROOT / "referencias.json"
GESTOS_FILE = ROOT / "gestos.json"
MODELS = {
    "face": (ROOT / "models" / "face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "hand": (ROOT / "models" / "hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
}
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
REF_VERSION = 4          # súbelo si cambia el formato de las referencias automáticas

W, H = 640, 480          # tamaño de cada mitad de la ventana
PANEL_H = 150            # barra de abajo
SWITCH_FRAMES = 5        # frames que tiene que aguantar un meme nuevo antes de cambiar
CAPTURE_FRAMES = 20      # frames que se promedian al copiar tu cara

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


# ---------------------------------------------------------------- utilidades
def download_models():
    for path, url in MODELS.values():
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            print(f"Descargando {path.name} (solo la primera vez)...")
            urllib.request.urlretrieve(url, path)


def imread(path):
    """cv2.imread no lee rutas con tildes en Windows; esto sí."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def fit(img, w, h):
    """Encaja la imagen en w x h sin deformarla (bandas negras). Devuelve (canvas, escala, offset)."""
    canvas = np.zeros((h, w, 3), np.uint8)
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh))
    return canvas, s, (ox, oy)


def fit_window(win, w, h):
    """Hace que la ventana quepa en la pantalla y la centra."""
    try:
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1) - 80   # menos la barra de tareas
    except Exception:
        return
    s = min(1.0, 0.95 * sw / w, 0.92 * sh / h)
    cv2.resizeWindow(win, int(w * s), int(h * s))
    cv2.moveWindow(win, (sw - int(w * s)) // 2, max(0, (sh - int(h * s)) // 2 - 20))


def text(img, s, pos, scale=0.6, color=(240, 240, 240), thick=1):
    x, y = pos
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)):   # sombra (misma letra, desplazada)
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------- gestos con las manos
# En vez de comparar las manos "a ojo", se reconoce un gesto concreto.
# Cada meme tiene su gesto en gestos.json (puedes editarlo a mano).
GESTOS = {
    "ninguno": "sin manos",
    "rezar": "manos juntas / rezando",
    "stop": "mano abierta hacia delante",
    "tiempo": "T de tiempo fuera / mano horizontal",
    "manos_arriba": "las dos manos arriba abiertas",
    "encogerse": "manos abiertas a los lados (ni idea)",
    "paz": "dedos en V",
    "otro": "mano que no es ningun gesto",
}


def _unit(v):
    return v / (np.linalg.norm(v) or 1.0)


def _hand_info(p, fc, fs):
    palm = np.linalg.norm(p[9] - p[0]) or 1.0
    up = lambda tip, pip: np.linalg.norm(p[tip] - p[0]) > np.linalg.norm(p[pip] - p[0]) * 1.1
    ext = [up(8, 6), up(12, 10), up(16, 14), up(20, 18)]   # índice, corazón, anular, meñique estirados
    return {
        "ext": ext, "n": sum(ext),
        "dir": _unit(p[9] - p[0]),                             # de la muñeca hacia los dedos
        "width": np.linalg.norm(p[5] - p[17]) / palm,          # palma de frente ~0.8, de lado < 0.5
        "rel": (p.mean(0) - fc) / fs,                          # posición respecto a la cara (en caras)
        "size": palm / fs, "pts": p,
    }


def classify_gesture(face_pts, hands_pts):
    if face_pts is None or not hands_pts:
        return "ninguno"
    fc = face_pts.mean(0)
    fs = np.linalg.norm(face_pts[454] - face_pts[234]) or 1.0   # ancho de la cara
    hs = [_hand_info(p, fc, fs) for p in hands_pts[:2]]

    if len(hs) == 2:
        a, b = hs
        gap = np.min(np.linalg.norm(a["pts"][:, None] - b["pts"][None], axis=2)) / fs
        cos = abs(np.dot(a["dir"], b["dir"]))
        if gap < 0.35:                                          # manos tocándose
            return "rezar" if cos > 0.5 else "tiempo"
        opened = a["n"] >= 3 and b["n"] >= 3
        apart = abs(a["rel"][0] - b["rel"][0]) > 1.2
        if opened and apart:
            if a["dir"][1] < -0.3 and b["dir"][1] < -0.3 and max(a["rel"][1], b["rel"][1]) < 1.3:
                return "manos_arriba"
            return "encogerse"
        hs = [max(hs, key=lambda h: h["size"])]                 # si no, nos quedamos con la mano principal

    h = hs[0]
    i, m, r, k = h["ext"]
    if i and m and not r and not k:
        return "paz"
    if h["n"] >= 3 and h["width"] < 0.55 and h["dir"][1] < -0.5 and abs(h["rel"][0]) < 0.9 and -0.3 < h["rel"][1] < 2.2:
        return "rezar"                                          # manos juntas vistas de lado = una sola mano estrecha
    if h["n"] >= 3 and abs(h["dir"][0]) > 0.75 and abs(h["rel"][0]) < 1.5 and h["rel"][1] > 0.4:
        return "tiempo"                                         # mano horizontal delante del pecho
    if h["n"] >= 4:
        if abs(h["rel"][0]) > 1.6 and h["rel"][1] > 0.8:
            return "encogerse"
        return "stop"
    return "otro"


def gesture_score(face_sim, g_user, g_meme):
    """Mezcla el parecido de la cara con el gesto. El gesto manda; la cara desempata."""
    if g_meme == "ninguno":
        return face_sim * (1.0 if g_user in ("ninguno", "otro") else 0.6)
    if g_user == g_meme:
        return 0.5 + 0.5 * face_sim     # mismo gesto: mínimo 50%
    return face_sim * 0.3                # el meme pide un gesto que no haces


# ---------------------------------------------------------------- parecido de la cara
class Matcher:
    """Compara los 52 'blendshapes' de la cara (boca abierta, cejas, sonrisa...)."""

    def __init__(self):
        self.names = None
        self.use_hands = True

    def setup(self, names):
        if self.names:
            return
        self.names = names

        def weight(n):
            if n == "_neutral" or n.startswith("eyeLook"):   # hacia dónde miras no es expresión
                return 0.0
            if n in ("jawLeft", "jawRight", "jawForward", "mouthLeft", "mouthRight"):
                return 0.3                                    # cambian mucho con el ángulo de la cabeza
            if "mouth" in n or "jaw" in n:
                return 1.3
            if "brow" in n:
                return 1.2
            if any(k in n for k in ("eyeBlink", "eyeWide", "eyeSquint")):
                return 1.0
            if "cheek" in n or "nose" in n:
                return 0.8
            return 0.4

        self.w = np.array([weight(n) for n in names])
        swap = lambda n: n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")
        self.mirror = np.array([names.index(swap(n)) if swap(n) in names else i for i, n in enumerate(names)])

    def _face(self, v, r):
        return np.sqrt(np.sum(self.w * (v - r) ** 2) / self.w.sum())

    def sym(self, v):
        """Media izquierda/derecha: así da igual el espejo o si giras un poco la cabeza."""
        return (v + v[self.mirror]) / 2

    def face_similarity(self, v, ref, neutral=None):
        rv = np.array(ref["v"])
        if ref["src"] == "auto":
            # Contra fotos de otra gente: quitamos tu "cara de reposo" (gafas, ojos achinados...)
            if neutral is not None:
                v = np.clip(v - neutral, 0, 1)
            d = self._face(self.sym(v), self.sym(rv))
        else:
            d = self._face(v, rv)
        return max(0.0, 1.0 - d * 2.5)

    def similarity(self, v, gesture, ref, neutral=None):
        fsim = self.face_similarity(v, ref, neutral)
        if not self.use_hands:
            return fsim
        return gesture_score(fsim, gesture, ref.get("g", "ninguno"))


# ---------------------------------------------------------------- programa
class MemeCam:
    def __init__(self):
        download_models()
        mk_face = lambda mode: vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS["face"][0])), running_mode=mode,
            output_face_blendshapes=True, num_faces=1))
        mk_hand = lambda mode: vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS["hand"][0])), running_mode=mode, num_hands=2,
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4))
        self.face_video, self.face_image = mk_face(vision.RunningMode.VIDEO), mk_face(vision.RunningMode.IMAGE)
        self.hand_video, self.hand_image = mk_hand(vision.RunningMode.VIDEO), mk_hand(vision.RunningMode.IMAGE)
        self.ts = 0

        self.matcher = Matcher()
        self.refs = json.loads(REFS_FILE.read_text("utf-8")) if REFS_FILE.exists() else {}
        self.threshold = self.refs.pop("__exigencia", 0.35)
        self.matcher.use_hands = self.refs.pop("__hands", True)
        self.refs.pop("__threshold", None)
        self.memes = {}       # nombre -> imagen
        self.selected = 0
        self.current = None   # cara suavizada
        self.gesture = "ninguno"
        self.gesture_hist = deque(maxlen=8)   # el gesto se decide por mayoría de los últimos frames
        self.gestos = json.loads(GESTOS_FILE.read_text("utf-8")) if GESTOS_FILE.exists() else {}
        self.hand_pts = []    # para dibujar
        self.shown = None
        self.candidate, self.cand_frames = None, 0
        self.capture = None   # {"name", "start", "frames"}
        self.training, self.train_queue = False, []
        self.message, self.message_until = "", 0
        self.load_memes()

    # ---- análisis de una imagen
    def analyze(self, bgr, video):
        h, w = bgr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if video:
            self.ts = max(self.ts + 1, int(time.time() * 1000))   # tiene que crecer siempre
            fr, hr = self.face_video.detect_for_video(img, self.ts), self.hand_video.detect_for_video(img, self.ts)
        else:
            fr, hr = self.face_image.detect(img), self.hand_image.detect(img)
        to_px = lambda lms: np.array([[p.x * w, p.y * h] for p in lms])
        hands = [to_px(l) for l in hr.hand_landmarks]
        if not fr.face_blendshapes:
            return None, None, None, hands
        cats = fr.face_blendshapes[0]
        names = [c.category_name for c in cats]
        v = np.array([c.score for c in cats])
        return names, v, classify_gesture(to_px(fr.face_landmarks[0]), hands), hands

    # ---- datos
    def save(self):
        REFS_FILE.write_text(json.dumps({**self.refs, "__exigencia": self.threshold, "__hands": self.matcher.use_hands}), "utf-8")

    def say(self, msg, secs=2.5):
        print(msg)
        self.message, self.message_until = msg, time.time() + secs

    def load_memes(self, reanalyze=False):
        MEMES_DIR.mkdir(exist_ok=True)
        self.memes = {}
        for p in sorted(MEMES_DIR.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            img = imread(p)
            if img is None:
                continue
            self.memes[p.name] = img
            ref = self.refs.get(p.name)
            if ref and (ref["src"] == "manual" or (ref.get("ver") == REF_VERSION and not reanalyze)):
                if p.name in self.gestos:
                    ref["g"] = self.gestos[p.name]
                continue
            names, v, g, hands = self.analyze(img, video=False)
            if v is not None:
                self.matcher.setup(names)
                g = self.gestos.setdefault(p.name, g)   # gestos.json manda sobre lo detectado
                self.refs[p.name] = {"v": v.tolist(), "g": g, "src": "auto", "ver": REF_VERSION}
                print(f"  {p.name}: cara detectada, gesto = {g}")
            else:
                self.refs.pop(p.name, None)
                print(f"  {p.name}: no hay cara en la imagen -> usa C para copiar tu cara")
        self.selected = min(self.selected, max(0, len(self.memes) - 1))
        GESTOS_FILE.write_text(json.dumps(self.gestos, indent=2, ensure_ascii=False), "utf-8")
        self.save()
        self.say(f"{len(self.memes)} memes cargados")

    # ---- bucle por frame
    def update(self, frame):
        names, v, g, self.hand_pts = self.analyze(frame, video=True)
        if v is None:
            return None
        self.matcher.setup(names)
        self.current = v if self.current is None else 0.5 * self.current + 0.5 * v
        self.gesture_hist.append(g)
        self.gesture = Counter(self.gesture_hist).most_common(1)[0][0]
        cv_, ch = self.current, self.gesture

        if self.capture and time.time() >= self.capture["start"]:
            self.capture["frames"].append((v, g))
            if len(self.capture["frames"]) >= CAPTURE_FRAMES:
                name = self.capture["name"]
                fs = self.capture["frames"]
                gesto = Counter(f[1] for f in fs).most_common(1)[0][0]
                if name != "__neutral" and name in self.gestos:   # el gesto del meme lo decide gestos.json
                    gesto = self.gestos[name]
                self.refs[name] = {"v": np.mean([f[0] for f in fs], axis=0).tolist(), "g": gesto, "src": "manual"}
                self.capture = None
                self.save()
                self.say("Cara normal calibrada" if name == "__neutral" else f"Guardada tu cara para {name}")
                if self.train_queue:   # modo entrenamiento: siguiente meme
                    self.start_capture(self.train_queue.pop(0), wait=4)
                elif self.training:
                    self.training = False
                    self.say("Entrenamiento terminado!", 4)

        nv = np.array(self.refs["__neutral"]["v"]) if "__neutral" in self.refs else None
        sim = lambda ref: self.matcher.similarity(cv_, ch, ref, nv)
        scores = {n: sim(self.refs[n]) for n in self.memes if n in self.refs}
        best = max(scores, key=scores.get) if scores else None
        best_sim = scores.get(best, 0)
        neutral = sim(self.refs["__neutral"]) if "__neutral" in self.refs else 0
        if best_sim < self.threshold or neutral >= best_sim:
            best = None

        # histéresis: evita que el meme parpadee entre dos opciones
        if best == self.shown:
            self.candidate, self.cand_frames = None, 0
        elif best == self.candidate:
            self.cand_frames += 1
            if self.cand_frames >= SWITCH_FRAMES:
                self.shown, self.candidate, self.cand_frames = best, None, 0
        else:
            self.candidate, self.cand_frames = best, 1
        return scores

    # ---- dibujo
    def draw(self, frame, scores):
        cam, s, (ox, oy) = fit(frame, W, H)
        if self.matcher.use_hands:
            for p in self.hand_pts:
                q = (p * s + (ox, oy)).astype(int)
                for a, b in HAND_CONNECTIONS:
                    cv2.line(cam, tuple(q[a]), tuple(q[b]), (0, 204, 255), 2, cv2.LINE_AA)
                for pt in q:
                    cv2.circle(cam, tuple(pt), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if scores is None:
            text(cam, "No veo tu cara", (20, 40), 0.8, (80, 80, 255), 2)
        if self.matcher.use_hands:
            text(cam, f"gesto: {self.gesture}", (W - 230, 30), 0.65, (0, 204, 255), 2)
        else:
            text(cam, "gestos: OFF", (W - 160, 30), 0.6)

        if self.capture:
            left = self.capture["start"] - time.time()
            label = str(int(left) + 1) if left > 0 else "QUIETO!"
            text(cam, label, (W // 2 - 60, H // 2), 2.5, (0, 204, 255), 5)
            target = "tu cara normal" if self.capture["name"] == "__neutral" else self.capture["name"]
            text(cam, f"Imita: {target}", (20, H - 20), 0.7, (0, 204, 255), 2)

        if self.capture and self.capture["name"] in self.memes:   # mientras copias, enseña el meme a imitar
            meme = fit(self.memes[self.capture["name"]], W, H)[0]
            text(meme, "IMITA ESTO", (15, 35), 0.9, (0, 204, 255), 2)
        elif self.shown:
            meme = fit(self.memes[self.shown], W, H)[0]
            pct = int((scores or {}).get(self.shown, 0) * 100)
            text(meme, f"{self.shown}  {pct}%", (15, H - 15), 0.6)
        else:
            meme = np.full((H, W, 3), 26, np.uint8)
            text(meme, "Haz una cara...", (W // 2 - 110, H // 2), 0.9, (160, 160, 170), 2)

        panel = np.full((PANEL_H, W * 2, 3), 20, np.uint8)
        names = list(self.memes)
        if not names:
            text(panel, f"No hay memes. Mete imagenes en {MEMES_DIR} y pulsa R", (15, 40), 0.6, (80, 200, 255))
        x = 10
        for i, n in enumerate(names[:12]):
            panel[8:78, x:x + 90] = fit(self.memes[n], 90, 70)[0]
            if i == self.selected:
                cv2.rectangle(panel, (x - 2, 6), (x + 91, 79), (0, 204, 255), 2)
            if n == self.shown:
                cv2.rectangle(panel, (x - 4, 4), (x + 93, 81), (100, 220, 60), 2)
            sim = (scores or {}).get(n)
            cv2.rectangle(panel, (x, 84), (x + 90, 90), (50, 50, 55), -1)
            if sim is not None:
                cv2.rectangle(panel, (x, 84), (x + int(90 * sim), 90), (100, 220, 60), -1)
            tag = "-" if n not in self.refs else self.refs[n].get("g", "ninguno")[:8] + ("*" if self.refs[n]["src"] == "manual" else "")
            text(panel, f"{int(sim * 100) if sim is not None else '--'}% {tag}", (x, 106), 0.42)
            x += 104
        help_ = (f"[T] entrenar todo  [N] cara normal  [TAB] elegir  [C] copiar mi cara  [H] gestos  "
                 f"[+/-] exigencia {int(self.threshold * 100)}%  [R] recargar  [Q] salir")
        text(panel, help_, (10, 138), 0.5, (170, 170, 180))
        if time.time() < self.message_until:
            text(panel, self.message, (W * 2 - 400, 138), 0.55, (0, 204, 255))
        return np.vstack([np.hstack([cam, meme]), panel])

    # ---- teclas
    def start_capture(self, name, wait=3):
        self.capture = {"name": name, "start": time.time() + wait, "frames": []}

    def key(self, k):
        names = list(self.memes)
        if k in (ord("q"), 27):
            return False
        if k == ord("n"):
            self.start_capture("__neutral")
        elif k == 9 and names:  # TAB
            self.selected = (self.selected + 1) % len(names)
            self.say(f"Elegido: {names[self.selected]}")
        elif k == ord("c") and names:
            self.start_capture(names[self.selected])
        elif k == ord("t") and names:
            # entrenamiento: cara normal y luego todos los memes seguidos
            self.training, self.train_queue = True, list(names)
            self.start_capture("__neutral")
        elif k == ord("h"):
            self.matcher.use_hands = not self.matcher.use_hands
            self.save()
            self.say(f"Gestos {'activados' if self.matcher.use_hands else 'desactivados'}")
        elif k in (ord("+"), ord("=")):
            self.threshold = min(0.95, self.threshold + 0.05); self.save()
        elif k in (ord("-"), ord("_")):
            self.threshold = max(0.0, self.threshold - 0.05); self.save()
        elif k == ord("r"):
            self.gestos = json.loads(GESTOS_FILE.read_text("utf-8")) if GESTOS_FILE.exists() else {}
            self.load_memes(reanalyze=True)
        return True

    def run(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        if not cap.isOpened():
            raise SystemExit("No se pudo abrir la camara. Cierra Teams/Zoom/Discord/OBS o prueba otro indice: python memecam.py 1")
        win = "Meme Cam 67"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        fit_window(win, W * 2, H + PANEL_H)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("La camara no devuelve imagen."); break
                frame = cv2.flip(frame, 1)  # efecto espejo
                scores = self.update(frame)
                out = self.draw(frame, scores)
                if frame.mean() < 4:  # imagen negra: tapa de privacidad, permisos u otra app usando la cámara
                    text(out, "La camara da imagen NEGRA:", (20, 80), 0.7, (80, 80, 255), 2)
                    text(out, "- abre la tapita de privacidad de la webcam", (20, 110), 0.6)
                    text(out, "- cierra otras apps que la usen (Teams, Discord, OBS...)", (20, 135), 0.6)
                    text(out, "- Config. Windows > Privacidad > Camara > apps de escritorio: SI", (20, 160), 0.6)
                    text(out, "- o prueba otra camara: python memecam.py 1", (20, 185), 0.6)
                cv2.imshow(win, out)
                k = cv2.waitKey(1) & 0xFF
                if k != 255 and not self.key(k):
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    MemeCam().run(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

# Meme Cam 67

Programa en Python: tu cámara lee tu expresión (cara + manos) y muestra el meme que más se parece.

## Correrlo en VS Code
1. Abre esta carpeta en VS Code.
2. Abre `memecam.py` y pulsa **F5** (o el botón ▶ de arriba a la derecha).
   - Desde la terminal: `.venv\Scripts\python memecam.py`
   - Si tienes más de una cámara: `.venv\Scripts\python memecam.py 1`

Si te falta el entorno: `python -m venv .venv` y luego `.venv\Scripts\pip install -r requirements.txt`.

## Uso
- Mete tus imágenes (png, jpg, webp) en la carpeta `memes/` y pulsa **R** en la ventana.
- **T**: modo entrenamiento. Calibra tu cara normal y luego te enseña cada meme para que lo imites (3‑4 s cada uno). Es lo que más mejora la precisión.
- **N**: calibra tu cara normal (para que no salga ningún meme si no haces nada).
- **TAB** elige un meme, **C** copia tu cara para ese meme (imítalo durante la cuenta atrás). Así acierta mucho más.
- **H**: activa o desactiva los gestos. **+ / -**: exigencia de parecido. **Q** o **ESC**: salir.

## Cómo funciona
MediaPipe Face Landmarker saca 52 valores de tu cara (boca abierta, cejas, guiño, sonrisa...).
Cada meme guarda esos valores (detectados de la foto = *auto*, o copiados por ti = *tuya*) en `referencias.json`.
En cada frame gana el meme más cercano a tu cara.

## Gestos con las manos
El programa reconoce gestos concretos y el gesto manda: si haces el gesto del meme, ese meme gana (la cara desempata).

| gesto | cómo hacerlo |
|---|---|
| `rezar` | manos juntas delante de la boca o el pecho |
| `stop` | mano abierta hacia la cámara |
| `tiempo` | T con las manos, o mano horizontal delante del pecho |
| `manos_arriba` | las dos manos abiertas a la altura de la cara, separadas |
| `encogerse` | manos abiertas a los lados ("ni idea") |
| `paz` | dedos en V |
| `ninguno` | sin manos |

El gesto de cada meme está en `gestos.json`. Si añades un meme nuevo se detecta solo, y si se equivoca lo cambias ahí y pulsas **R**.
Arriba a la derecha de tu cámara sale el gesto que está viendo.
Si la cámara sale negra: abre la tapa de privacidad de la webcam o cierra otras apps que la usen.

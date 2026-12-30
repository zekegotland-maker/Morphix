# Morphix — Face Swap Preview & Remote Control

A real-time neural **Face Swap** webcam preview window with a **Remote Face Swap** controller. The preview window can be captured in OBS Studio (Window Capture), used in a call, or simply watched standalone — OBS is optional.

---

## What You Need to Install

1. **Python 3.10 – 3.12** (64-bit)
   - Download from [python.org](https://www.python.org/downloads/)
   - Check **"Add Python to PATH"** during installation.
2. **Required Python Libraries**
   Open a terminal / Command Prompt in this folder and run:
   ```bash
   pip install -r requirements.txt
   ```
3. **Models** (~745 MB) are downloaded automatically on the first launch, or set `FACE_SWAP_MODELS` to a folder that already contains them:
   - `models/inswapper_128.onnx`
   - `models/w600k_r50.onnx`
   - `models/inswapper_emap.npy`
   - `models/selfie_multiclass_256x256.tflite`

---

## Setup & Usage

1. Double-click **`Start Face Swap.bat`** — it opens two windows:
   - **Face Swap Preview** — the live webcam with the swapped face.
   - **Face Swap** — the remote controller.
2. In the remote controller:
   - Click **Choose Image** and pick a face picture, then press **Apply Face — Go Live**.
   - Use the **Zoom** slider and drag the picture to frame the source face.
   - Press **Normal Face** to switch the swap off with a smooth fade.
   - **Close App** (top right) closes both the preview and the remote and releases the camera.
3. **Settings** tab:
   - **Camera**: resolution, frame rate and a **Camera device** picker (with **Rescan**) — switching reopens the webcam live, no restart needed.
   - **Face look / Protection / Switching & smoothness** sliders (crispness, hair and hand in front, blink/mouth lock, transition fade, smoothing).
   - Press **Apply Settings** to apply slider changes live.
4. Optional in OBS Studio: add **Window Capture** and select the **Face Swap Preview** window.

---

## Notes

- Config is stored in `swap_config.json` next to the scripts; the worker hot-reloads it about every 0.15 s.
- The swap stays visible when you turn your head to the side, and live hair / hands stay in front of the swapped face.
- If a preview crashes, details are written to `worker_crash.log` / `remote_crash.log` in the same folder.

---

## License

Licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

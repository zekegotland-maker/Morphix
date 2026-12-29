# OBS Face Swap & Remote Control Pack

<p align="center">
  <img src="assets/logo.jpg" alt="Face Swap Pack Logo" width="280" />
</p>

A real-time **OBS Studio Face Swap** video filter and **Remote Face Swap** controller.  
This release is distributed as a **compiled, closed-source package** for installation and use only.

---

## What You Need to Install

1. **Python 3.10 – 3.12** (64-bit, matching your OBS Studio architecture)
   - Download from [python.org](https://www.python.org/downloads/)
   - Check **"Add Python to PATH"** during installation.
2. **OBS Studio** (64-bit)
   - Download from [obsproject.com](https://obsproject.com/)
3. **Required Python Libraries**
   Open a terminal / Command Prompt in this folder and run:
   ```bash
   pip install -r requirements.txt
   ```

---

## Setup & Usage

### 1. OBS Studio Face Swap Filter
1. Open **OBS Studio**.
2. Go to **Tools → Scripts → Python Settings** and set the **Python Install Path** to your Python 3.x folder.
3. In the **Scripts** tab, click **`+`** and select `obs_face_swap_loader.py`.
4. Right-click your **Video Capture Device** (webcam) source → **Filters** → **`+`** (under *Effect Filters*) → **Python Face Swap**.
5. In the filter properties, click **Browse** next to **Source Face Image** and choose any `.jpg`, `.png`, or `.webp` image.

### 2. Remote Face Swap Controller
Run the compiled remote controller from a terminal in this folder:
```bash
python remotefaceswap.pyc
```
Configuration is stored in `swap_config.json`.

---

## License
**All Rights Reserved (Proprietary).**  
You are permitted to install and run this software for personal use. You may **not** open, modify, decompile, reverse-engineer, or redistribute the source code or compiled binaries. See [LICENSE](LICENSE) for details.

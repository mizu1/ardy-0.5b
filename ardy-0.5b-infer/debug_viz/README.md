# Offline SOMA exports

The browser preview lives in [ARDY VRM Studio](../README.md#one-click-launch).

Run these offline tools with NumPy and their rendering dependencies available:

```bash
python debug_viz/export_glb.py --motion motion.npz --out model.glb
python debug_viz/render_anime.py --motion motion.npz --out anime.gif --fps 15 --max-frames 30
```

The GLB exporter uses SciPy and the SOMA77 skin. See `--help` to pass a custom skin path.
The anime renderer uses Matplotlib and Pillow.

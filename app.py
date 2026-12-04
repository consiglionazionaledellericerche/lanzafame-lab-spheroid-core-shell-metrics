#!/usr/bin/env python3
"""
Spheroid Core-Shell Metrics — minimal web tool
================================================

Companion tool for the Data Descriptor:
Veniali et al. (2026) Fluorescence imaging dataset of melanoma fibroblast
co-spheroids with morphometric and radial profiling data. Scientific Data
(submitted).

This is a browser interface that uses the exact same segmentation and
metrics functions as the dataset's published image-analysis pipeline (see
pipeline_core.py), so results match the paper's own analysis exactly.

Scope (deliberate): designed for two-channel widefield fluorescence images
(not confocal z-stacks). One spheroid per image pair (one melanoma-channel image (GFP) + one
fibroblast-channel image (PKH26), already isolated in the frame, same field of
view, same pixel dimensions). Either one pair per submission, or several
pairs at once ("several spheroids" mode), paired by filename exactly as the
pipeline does (same name, channel token GFP / PKH26). Pixel size and segmentation parameters are
set by the user via the form and must be verified via the QC overlay before
trusting the output — this tool does not attempt to auto-validate
segmentation quality on images acquired under conditions different from
the original dataset.

Run locally:
    pip install -r requirements.txt
    python app.py
    # open http://127.0.0.1:5000
"""

import base64
import gc
import html as html_mod
import io
import os
import tempfile
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, request, Response

import pipeline_core as pc

app = Flask(__name__)

PAPER_TITLE = ("Fluorescence imaging dataset of melanoma fibroblast co-spheroids "
               "with morphometric and radial profiling data")
# Links shown on the page; set via environment variables on the host
# (e.g. Render → Environment) or edit the defaults here.
LAB_URL = os.environ.get("LAB_URL", "")
CODE_URL = os.environ.get("CODE_URL", "")
INSTITUTE_URL = os.environ.get("INSTITUTE_URL", "")
INSTITUTE_NAME = os.environ.get("INSTITUTE_NAME",
                                "CNR - Istituto di Genetica Molecolare “Luigi Luca Cavalli-Sforza”")
# Public page of the deposited dataset (BioImage Archive S-BIAD4346). Left
# empty while the study is private: set it (e.g. https://doi.org/10.6019/S-BIAD4346)
# once the dataset is released, and the example-data box links to it.
DATASET_URL = os.environ.get("DATASET_URL", "")
DATASET_ACCESSION = "S-BIAD4346"

# Logos: drop static/logo.png (lab, top of page) and static/institute_logo.png
# (footer), or .svg/.jpg, next to app.py; no file, no logo.
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def find_static(stem):
    return next((f"{stem}.{ext}" for ext in ("svg", "png", "jpg", "jpeg")
                 if os.path.isfile(os.path.join(STATIC_DIR, f"{stem}.{ext}"))), None)


LOGO_FILE = find_static("logo")
INSTITUTE_LOGO_FILE = find_static("institute_logo")

# Example images: unmodified files of the deposited dataset (BioImage Archive
# S-BIAD4346, CC BY 4.0), three spheroids = six TIFFs.
EXAMPLES_DIR = os.path.join(STATIC_DIR, "examples")


def example_files():
    if not os.path.isdir(EXAMPLES_DIR):
        return []
    return sorted((f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith((".tif", ".tiff"))),
                  key=str.lower)

# Core/shell compartments of 02_compute_core_shell_metrics.py
CS_CORE_THRESHOLD = 0.30
CS_SHELL_THRESHOLD = 0.70
# Several-spheroids mode: at most MAX_PAIRS image pairs per submission. A
# widefield image of the dataset is ~2.9 MB, so 20 pairs are ~116 MB.
MAX_PAIRS = 20
app.config["MAX_CONTENT_LENGTH"] = 160 * 1024 * 1024

# ----------------------------------------------------------------------
# Defaults mirror the dataset's own processing parameters
# (see 01_extract_spheroid_metrics.py --help)
# ----------------------------------------------------------------------
PIXEL_SIZE_CHOICES = [
    ("1.62", "1.62 µm/px — Olympus IX71, 4× objective (this dataset's imaging setup)"),
    ("custom", "Other (enter manually)"),
]
MIN_OBJECT_SIZE_CHOICES = ["50", "100", "200", "400", "800"]
CORE_CUTOFF_CHOICES = ["0.3", "0.4", "0.5", "0.6", "0.7"]
N_BINS_CHOICES = ["10", "20", "30"]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Spheroid Core-Shell Metrics</title>
<style>
  body { font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }
  h1 { font-size: 1.4rem; }
  header { display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap; }
  header img.logo { display: block; width: 240px; max-width: 100%; height: auto; }
  /* CNR visual identity manual: clear space around the logo of at least half its height (64px / 2) */
  .institute { display: flex; align-items: center; gap: 0.8rem; margin-top: 32px; padding-bottom: 32px; font-size: 0.85rem; }
  .institute img.inst-logo { display: block; height: 64px; width: auto; max-width: 100%; object-fit: contain; }
  h2 { font-size: 1.1rem; margin-top: 2rem; }
  .note { background: #f4f4f4; border-left: 3px solid #999; padding: 0.6rem 1rem; font-size: 0.9rem; color: #444; }
  .warn { background: #fff3f0; border-left: 3px solid #c0392b; padding: 0.6rem 1rem; font-size: 0.9rem; color: #7a2318; }
  form { border: 1px solid #ddd; border-radius: 8px; padding: 1.2rem; margin-top: 1rem; }
  label { display: block; margin-top: 0.8rem; font-weight: 600; font-size: 0.92rem; }
  select, input[type=number], input[type=file] { margin-top: 0.25rem; padding: 0.35rem; font-size: 0.92rem; width: 260px; box-sizing: border-box; }
  .row { display: flex; gap: 2rem; flex-wrap: wrap; }
  .col { flex: 1; min-width: 260px; }
  button { margin-top: 1.4rem; padding: 0.6rem 1.4rem; font-size: 1rem; background: #2c6e49; color: white; border: none; border-radius: 6px; cursor: pointer; }
  button:hover { background: #245a3b; }
  details.sph table { overflow-x: auto; display: block; }
  table { border-collapse: collapse; margin-top: 0.6rem; font-size: 0.88rem; }
  td, th { border: 1px solid #ddd; padding: 0.35rem 0.6rem; text-align: left; }
  th { background: #f0f0f0; }
  img.qc { max-width: 100%; border: 1px solid #ccc; border-radius: 4px; margin-top: 0.5rem; }
  .error { background: #fdecea; border: 1px solid #c0392b; padding: 1rem; border-radius: 6px; color: #7a2318; white-space: pre-wrap; font-size: 0.9rem; }
  footer { margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #eee; font-size: 0.8rem; color: #888; }
  .modes { display: flex; gap: 0; margin-bottom: 0.4rem; }
  .modes label { margin: 0; font-weight: 600; padding: 0.45rem 1rem; border: 1px solid #ccc; cursor: pointer; background: #f7f7f7; }
  .modes label:first-child { border-radius: 6px 0 0 6px; }
  .modes label:last-child { border-radius: 0 6px 6px 0; border-left: none; }
  .modes input { position: absolute; opacity: 0; }
  .modes label:has(input:checked) { background: #2c6e49; color: white; border-color: #2c6e49; }
  .modes label:has(input:focus-visible) { outline: 2px solid #245a3b; outline-offset: 2px; }
  input[type=file][multiple] { width: 100%; max-width: 360px; }
  .hint { font-size: 0.82rem; color: #555; margin: 0.3rem 0 0; }
  #batch-inputs { position: relative; }
  .help-wrap { display: inline-block; vertical-align: middle; margin-left: 0.35rem; }
  .help { display: inline-flex; align-items: center; justify-content: center; width: 1.25rem; height: 1.25rem; border-radius: 50%;
          background: #2c6e49; color: white; font-size: 0.8rem; font-weight: 700; cursor: help; border: none; padding: 0; margin: 0; }
  .tip { display: none; position: absolute; left: 0; top: 2.3rem; z-index: 10; width: 360px; max-width: calc(100vw - 3rem); background: white;
         border: 1px solid #bbb; border-radius: 6px; box-shadow: 0 4px 14px rgba(0,0,0,0.15); padding: 0.7rem 0.9rem;
         font-weight: normal; font-size: 0.85rem; color: #1a1a1a; line-height: 1.4; }
  .help-wrap:hover .tip, .help-wrap:focus-within .tip { display: block; }
  .tip code, .examples code { background: #f0f0f0; padding: 0 0.2rem; border-radius: 3px; font-size: 0.82rem; }
  .tip ul { margin: 0.3rem 0; padding-left: 1.1rem; }
  .examples { border: 1px solid #cfe3d6; background: #f3f9f5; border-radius: 8px; padding: 0.8rem 1.2rem; margin-top: 1rem; font-size: 0.9rem; }
  .examples h2 { margin-top: 0; font-size: 1rem; }
  .examples ul { margin: 0.4rem 0; padding-left: 1.2rem; columns: 2; }
  button.secondary { background: white; color: #2c6e49; border: 1px solid #2c6e49; margin-top: 0.4rem; font-size: 0.92rem; padding: 0.45rem 1rem; }
  button.secondary:hover { background: #e8f2ec; }
  details.sph { border: 1px solid #ddd; border-radius: 6px; padding: 0.4rem 0.8rem; margin-top: 0.5rem; }
  details.sph summary { cursor: pointer; font-weight: 600; }
  .plots { display: flex; gap: 1rem; flex-wrap: wrap; }
  .plots img { flex: 1; min-width: 280px; max-width: 48%; }
  td.bad { color: #c0392b; }
</style>
</head>
<body>
<header>__LOGO__<h1>Spheroid Core-Shell Metrics</h1></header>
<p class="note">Measure size, shape and core-shell organisation of co-culture spheroids from two-channel widefield fluorescence images. Upload the GFP (melanoma) and PKH26 (fibroblast) images of one spheroid, or of many spheroids at once: the tool outlines each spheroid, shows a QC image to check the outline, and gives morphometric, core-shell and radial-profile metrics, downloadable as CSV. Same functions as the image-analysis pipeline of the Data Descriptor "__PAPER_TITLE__" (Veniali et al., <em>Scientific Data</em>).</p>
<p class="warn"><strong>Check the result before trusting it:</strong> inspect the segmentation mask in the QC image below. If it does not correctly outline the spheroid, adjust the parameters and re-run. This tool does not automatically validate segmentation quality on images acquired under conditions different from the original dataset.</p>

__EXAMPLES_HTML__

<form method="post" enctype="multipart/form-data" id="analysis-form">
  <div class="modes" role="radiogroup" aria-label="Input mode">
    <label><input type="radio" name="mode" value="single"__MODE_SINGLE_CHECKED__> One spheroid</label>
    <label><input type="radio" name="mode" value="batch"__MODE_BATCH_CHECKED__> Several spheroids</label>
  </div>
  <div class="row">
    <div class="col">
      <div id="single-inputs">
        <label>Melanoma channel image (GFP) — TIFF</label>
        <input type="file" name="gfp_file" accept=".tif,.tiff">
        <label>Fibroblast channel image (PKH26) — TIFF</label>
        <input type="file" name="fib_file" accept=".tif,.tiff">
      </div>
      <div id="batch-inputs">
        <label for="batch_files" style="display:inline-block">GFP and PKH26 images — TIFF, select all at once</label><span class="help-wrap"><button type="button" class="help" aria-label="How must the files be named?" aria-describedby="naming-tip">?</button><span class="tip" role="tooltip" id="naming-tip">
          <strong>How files are paired</strong><br>
          The two images of a spheroid must have the <em>same name</em>, apart from the channel token:
          <ul><li><code>GFP</code> = melanoma channel</li>
          <li><code>PKH26</code> = fibroblast channel (<code>TRITC</code> or <code>CY5</code> also accepted)</li></ul>
          Parts of the name are separated by <code>_</code>, <code>-</code> or spaces; upper/lower case does not matter. Example:<br>
          <code>d1_c3pv_gfp_001.tif</code><br><code>d1_c3pv_PKH26_001.tif</code><br>
          &rarr; spheroid <code>D1_C3PV_001</code>.<br>
          A day token (<code>D1</code>, <code>D7</code>, …) fills the <em>timepoint</em> column, and the token after it the <em>sample</em> column.
        </span></span>
        <input type="file" id="batch_files" name="batch_files" accept=".tif,.tiff" multiple>
        <p class="hint">Up to __MAX_PAIRS__ spheroids (__MAX_FILES__ files) per run. Hold Shift or Cmd/Ctrl to select several files.</p>
      </div>
    </div>
    <div class="col">
      <label>Pixel size</label>
      <select name="pixel_size_choice">
        __PIXEL_SIZE_OPTIONS__
      </select>
      <input type="number" step="0.001" name="pixel_size_custom" placeholder="µm/px, if 'Other'">

      <label>Minimum object size (px, post-Otsu)</label>
      <select name="min_object_size">__MIN_OBJ_OPTIONS__</select>

      <label>Core/shell radius cutoff (normalised r)</label>
      <select name="core_r_cutoff">__CORE_CUTOFF_OPTIONS__</select>

      <label>Number of radial bins</label>
      <select name="n_bins">__N_BINS_OPTIONS__</select>

      <label>Manual segmentation threshold (optional)</label>
      <input type="number" step="0.0001" name="manual_threshold" placeholder="leave blank for automatic Otsu">
    </div>
  </div>
  <button type="submit">Analyze</button>
</form>
<script>
(function () {
  var form = document.getElementById('analysis-form');
  function update() {
    var batch = form.querySelector('input[name=mode][value=batch]').checked;
    document.getElementById('single-inputs').style.display = batch ? 'none' : '';
    document.getElementById('batch-inputs').style.display = batch ? '' : 'none';
    form.gfp_file.required = !batch; form.fib_file.required = !batch;
    form.batch_files.required = batch;
  }
  form.querySelectorAll('input[name=mode]').forEach(function (r) { r.addEventListener('change', update); });
  update();
})();
</script>

__RESULT_HTML__

<footer>Veniali et al., "__PAPER_TITLE__", <em>Scientific Data</em> (submitted). __LINKS__Source code and dataset: see the Code Availability section of the Data Descriptor.<br>Copyright &copy; 2026 Institute of Molecular Genetics &ldquo;Luigi Luca Cavalli-Sforza&rdquo; - Consiglio Nazionale delle Ricerche, Italy. Source code released under the MIT Licence.__INSTITUTE__</footer>

</body>
</html>
"""


def render_options(choices, selected=None):
    out = []
    for c in choices:
        if isinstance(c, tuple):
            val, label = c
        else:
            val, label = c, c
        sel = " selected" if (selected is not None and val == selected) else ""
        out.append(f'<option value="{val}"{sel}>{label}</option>')
    return "\n".join(out)


def fig_to_base64(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def make_qc_overlay(g_norm, r_norm, mask, core_mask, dpi=110):
    """QC image: RGB composite (G=melanoma, R=fibroblast) with spheroid-mask
    contour and core/shell boundary contour overlaid, for the user to verify
    segmentation quality before trusting the numeric output."""
    # 8-bit RGB: the picture is the same, but matplotlib needs far less memory
    # than with a float image (the free hosting tier has 512 MB of RAM)
    rgb = np.zeros((*g_norm.shape, 3), dtype=np.uint8)
    rgb[..., 1] = np.round(np.clip(g_norm, 0, 1) * 255)  # green channel = GFP/melanoma
    rgb[..., 0] = np.round(np.clip(r_norm, 0, 1) * 255)  # red channel = fibroblast

    # The QC picture is ~600 px wide: drawing it from every second pixel (for
    # images over 800 px) looks the same and halves matplotlib's memory peak.
    # Only the picture is subsampled; the metrics use the full-resolution mask.
    step = max(1, int(np.ceil(max(mask.shape) / 800)))
    rgb, mask, core_mask = rgb[::step, ::step], mask[::step, ::step], core_mask[::step, ::step]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.imshow(rgb)
    ax.contour(mask.astype(np.float32), levels=[0.5], colors="cyan", linewidths=1.5)
    ax.contour(core_mask.astype(np.float32), levels=[0.5], colors="yellow", linewidths=1.2, linestyles="dashed")
    ax.set_title("QC: spheroid outline (cyan) and core/shell boundary (dashed yellow)", fontsize=9)
    ax.axis("off")
    return fig_to_base64(fig, dpi)


def make_radial_plot(profiles, dpi=110):
    r_mid = [p["r_mid"] for p in profiles]
    g_int = [p["g_int_mean"] for p in profiles]
    r_int = [p["r_int_mean"] for p in profiles]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(r_mid, g_int, color="green", marker="o", markersize=3, label="GFP (melanoma)")
    ax.plot(r_mid, r_int, color="red", marker="o", markersize=3, label="fibroblast")
    ax.set_xlabel("normalised radius (0 = center, 1 = edge)")
    ax.set_ylabel("mean intensity per bin")
    ax.legend(fontsize=8)
    ax.set_title("Radial intensity profile", fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig, dpi)


def metrics_table_html(metrics):
    order = [
        "area_um2", "radius_um", "circularity", "solidity", "eccentricity", "aspect_ratio",
        "core_compaction", "g_r_mean", "r_r_mean", "delta_r",
        "g_area_frac", "r_area_frac", "g_core_frac", "r_core_frac", "core_bias",
        "g_r_wmean", "r_r_wmean", "delta_r_w", "pos_jaccard",
        "g_mean_core", "g_mean_shell", "r_mean_core", "r_mean_shell",
        "mu_mel", "mu_fb", "delta_mu", "mel_core_frac", "fb_core_frac",
        "mel_shell_frac", "fb_shell_frac", "core_enrichment", "segmentation",
    ]
    rows = []
    for k in order:
        v = metrics.get(k)
        v_str = f"{v:.4f}" if isinstance(v, float) and np.isfinite(v) else str(v)
        rows.append(f"<tr><td>{k}</td><td>{v_str}</td></tr>")
    return "<table><tr><th>Metric</th><th>Value</th></tr>" + "".join(rows) + "</table>"


def core_shell_metrics(profiles):
    """Architecture metrics from the radial profile, same formulas as
    02_compute_core_shell_metrics.py (ring-area-weighted intensity centroids,
    core r <= 0.30, shell r >= 0.70)."""
    r_mid = np.array([p["r_mid"] for p in profiles], dtype=float)
    area = np.array([p["ring_area_pix"] for p in profiles], dtype=float)
    g_w = np.nan_to_num(np.array([p["g_int_mean"] for p in profiles], dtype=float)) * area
    r_w = np.nan_to_num(np.array([p["r_int_mean"] for p in profiles], dtype=float)) * area
    g_tot, r_tot = g_w.sum(), r_w.sum()
    if g_tot <= 0 or r_tot <= 0:
        return {k: np.nan for k in ("mu_mel", "mu_fb", "delta_mu", "mel_core_frac", "fb_core_frac",
                                    "mel_shell_frac", "fb_shell_frac", "core_enrichment")}
    core, shell = r_mid <= CS_CORE_THRESHOLD, r_mid >= CS_SHELL_THRESHOLD
    out = {
        "mu_mel": float((r_mid * g_w).sum() / g_tot),
        "mu_fb": float((r_mid * r_w).sum() / r_tot),
        "mel_core_frac": float(g_w[core].sum() / g_tot),
        "fb_core_frac": float(r_w[core].sum() / r_tot),
        "mel_shell_frac": float(g_w[shell].sum() / g_tot),
        "fb_shell_frac": float(r_w[shell].sum() / r_tot),
    }
    out["delta_mu"] = out["mu_mel"] - out["mu_fb"]
    out["core_enrichment"] = out["fb_core_frac"] - out["mel_core_frac"]
    return out


def rows_to_csv(rows):
    """Standard comma-separated, period-decimal CSV (same format as the deposited files)."""
    import csv as csv_mod
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv_mod.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def read_params(form):
    pixel_choice = form.get("pixel_size_choice", "1.62")
    if pixel_choice == "custom":
        pixel_size = float(form.get("pixel_size_custom") or 0)
        if pixel_size <= 0:
            raise ValueError("Invalid custom pixel size.")
    else:
        pixel_size = float(pixel_choice)
    manual_threshold_raw = form.get("manual_threshold", "").strip()
    return {
        "pixel_size": pixel_size,
        "min_object_size": int(form.get("min_object_size", "200")),
        "core_r_cutoff": float(form.get("core_r_cutoff", "0.5")),
        "n_bins": int(form.get("n_bins", "20")),
        "manual_threshold": float(manual_threshold_raw) if manual_threshold_raw else None,
    }


def segment(sum_img, p):
    if p["manual_threshold"] is None:
        return pc.segment_spheroid(sum_img, p["min_object_size"])
    # Same morphological pipeline as segment_spheroid(), but with a
    # user-supplied threshold instead of the automatic Otsu value —
    # exposed for the case where QC shows Otsu picked a bad threshold.
    from skimage import morphology, measure, segmentation as skseg
    mask = sum_img >= p["manual_threshold"]
    mask = morphology.remove_small_objects(mask, min_size=p["min_object_size"])
    mask = morphology.binary_opening(mask, morphology.disk(3))
    mask = morphology.binary_closing(mask, morphology.disk(3))
    mask = skseg.clear_border(mask)
    lab = measure.label(mask)
    if lab.max() > 0:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        return lab == counts.argmax()
    return np.zeros_like(mask, dtype=bool)


def analyze_pair(gfp_path, fib_path, p, base_id="web_upload", sample="N/A", timepoint="N/A", dpi=110):
    """Run the pipeline functions on one GFP/PKH26 pair. Returns
    (metrics, profiles, qc_png_b64, radial_png_b64); raises ValueError with a
    user-readable message when the pair cannot be analysed."""
    img_g = pc.load_gray(gfp_path)
    img_r = pc.load_gray(fib_path)
    if img_g.shape != img_r.shape:
        raise ValueError(
            f"The two images have different dimensions ({img_g.shape} vs {img_r.shape}) — "
            "they must be the same field of view, the same spheroid."
        )

    g_norm = pc.normalize_percentile(img_g)
    r_norm = pc.normalize_percentile(img_r)
    sum_img = g_norm + r_norm
    mask = segment(sum_img, p)
    if not np.any(mask):
        raise ValueError(
            "No spheroid could be segmented with these parameters. Try lowering "
            "'minimum object size' or setting a lower manual threshold."
        )

    metrics, profiles = pc.compute_metrics_and_profiles(
        base_id=base_id,
        sample=sample,
        timepoint=timepoint,
        gfp_img=img_g,
        tritc_img=img_r,
        pixel_size_um=p["pixel_size"],
        core_r_cutoff=p["core_r_cutoff"],
        n_radial_bins=p["n_bins"],
        min_object_size=p["min_object_size"],
        mask=mask,  # the mask shown in the QC image (Otsu or manual threshold)
    )
    if metrics is None:
        raise ValueError("Metrics computation failed with these parameters — check the segmentation.")

    # recompute core_mask exactly as compute_metrics_and_profiles does internally,
    # only for rendering the QC overlay here
    coords = np.column_stack(np.nonzero(mask))
    centroid = coords.mean(axis=0)
    dists = np.sqrt(((coords - centroid) ** 2).sum(axis=1))
    area_pix = int(mask.sum())
    radius_pix = float(np.sqrt(area_pix / np.pi))
    r_norm_map = np.zeros_like(sum_img, dtype=np.float32)
    if radius_pix > 0:
        r_norm_map[mask] = dists / radius_pix
    r_norm_map = np.clip(r_norm_map, 0, 1.0)
    core_mask = (r_norm_map < p["core_r_cutoff"]) & mask

    qc_b64 = make_qc_overlay(g_norm, r_norm, mask, core_mask, dpi)
    radial_b64 = make_radial_plot(profiles, dpi)
    metrics.update(core_shell_metrics(profiles))
    metrics["segmentation"] = (f"manual threshold {p['manual_threshold']}"
                               if p["manual_threshold"] is not None else "Otsu (automatic)")
    return metrics, profiles, qc_b64, radial_b64


def pair_by_filename(named_paths):
    """Pair GFP / PKH26 images by filename, with the same rules as
    01_extract_spheroid_metrics.py (pipeline_core.parse_filename, case-insensitive
    base name). named_paths: list of (original filename, path on disk).
    Returns (pairs, problems): pairs is a list of dicts sorted by file_base."""
    groups = defaultdict(dict)
    problems = []
    for name, path in named_paths:
        if not name.lower().endswith((".tif", ".tiff")):
            problems.append(f"{name}: not a TIFF file, ignored.")
            continue
        base_id, channel, sample, timepoint = pc.parse_filename(Path(name))
        if channel is None:
            problems.append(f"{name}: no channel token (GFP or PKH26) in the name, ignored.")
            continue
        key = base_id.upper()
        if channel in groups[key]:
            problems.append(f"{name}: a second {'GFP' if channel == 'GFP' else 'PKH26'} image for "
                            f"{key}, ignored (kept {groups[key][channel]['name']}).")
            continue
        groups[key][channel] = {"name": name, "path": path, "sample": sample, "timepoint": timepoint}

    pairs = []
    for key in sorted(groups):
        chans = groups[key]
        if "GFP" not in chans or "TRITC" not in chans:
            have = next(iter(chans.values()))["name"]
            missing = "PKH26" if "GFP" in chans else "GFP"
            problems.append(f"{have}: no matching {missing} image for {key}, skipped.")
            continue
        g, r = chans["GFP"], chans["TRITC"]
        if g["sample"] != r["sample"] or g["timepoint"] != r["timepoint"]:
            problems.append(f"{key}: sample/timepoint differ between {g['name']} and {r['name']}, skipped.")
            continue
        pairs.append({"file_base": key, "sample": g["sample"], "timepoint": g["timepoint"],
                      "gfp_name": g["name"], "gfp_path": g["path"],
                      "fib_name": r["name"], "fib_path": r["path"]})
    return pairs, problems


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, float) and np.isfinite(v) else html_mod.escape(str(v))


def single_result_html(metrics, profiles, qc_b64, radial_b64):
    table_html = metrics_table_html(metrics)
    csv_b64 = base64.b64encode(rows_to_csv(profiles).encode("utf-8")).decode("ascii")
    met_b64 = base64.b64encode(rows_to_csv([metrics]).encode("utf-8")).decode("ascii")
    return f"""
    <h2>QC result</h2>
    <img class="qc" src="data:image/png;base64,{qc_b64}">
    <h2>Radial profile</h2>
    <img class="qc" src="data:image/png;base64,{radial_b64}">
    <h2>Per-spheroid metrics</h2>
    {table_html}
    <p><a download="spheroid_metrics.csv" href="data:text/csv;base64,{met_b64}">Download per-spheroid metrics (CSV)</a> ·
    <a download="radial_profile.csv" href="data:text/csv;base64,{csv_b64}">Download radial profile (CSV)</a></p>
    {CS_NOTE}
    """


CS_NOTE = """<p class="note">Core-shell metrics (mu_mel … core_enrichment) use the definitions of 02_compute_core_shell_metrics.py
    (core r ≤ 0.30, shell r ≥ 0.70) and do not depend on the core/shell cutoff selected above, which applies only to
    core_compaction, g/r_core_frac, core_bias and the mean core/shell intensities.</p>"""


def batch_result_html(named_paths, p, title="Results"):
    pairs, problems = pair_by_filename(named_paths)
    if len(pairs) > MAX_PAIRS:
        raise ValueError(f"{len(pairs)} spheroids found: at most {MAX_PAIRS} per run. "
                         "Split the images into smaller groups.")
    if not pairs:
        raise ValueError("No GFP/PKH26 image pair could be formed from the selected files. "
                         "Check the file names (see the ? next to the file field).\n\n" + "\n".join(problems))

    all_metrics, all_profiles, rows, details = [], [], [], []
    for pr in pairs:
        try:
            metrics, profiles, qc_b64, radial_b64 = analyze_pair(
                pr["gfp_path"], pr["fib_path"], p, pr["file_base"], pr["sample"], pr["timepoint"], dpi=80)
        except Exception as e:  # one bad pair must not stop the others
            traceback.print_exc()
            problems.append(f"{pr['file_base']}: {e}")
            rows.append(f'<tr><td>{html_mod.escape(pr["file_base"])}</td><td>{html_mod.escape(pr["gfp_name"])}<br>'
                        f'{html_mod.escape(pr["fib_name"])}</td><td colspan="5" class="bad">not analysed: '
                        f'{html_mod.escape(str(e))}</td></tr>')
            continue
        finally:
            gc.collect()  # free each pair's images before the next one
        all_metrics.append(metrics)
        all_profiles.extend(profiles)
        anchor = "sph-" + html_mod.escape(pr["file_base"])
        rows.append(f'<tr><td><a href="#{anchor}">{html_mod.escape(pr["file_base"])}</a></td>'
                    f'<td>{html_mod.escape(pr["gfp_name"])}<br>{html_mod.escape(pr["fib_name"])}</td>'
                    f'<td>{fmt(metrics.get("area_um2"), 0)}</td><td>{fmt(metrics.get("circularity"))}</td>'
                    f'<td>{fmt(metrics.get("delta_mu"))}</td><td>{fmt(metrics.get("core_enrichment"))}</td>'
                    f'<td>{html_mod.escape(metrics["segmentation"])}</td></tr>')
        details.append(f'<details class="sph" id="{anchor}"><summary>{html_mod.escape(pr["file_base"])} '
                       f'({html_mod.escape(pr["sample"])}, {html_mod.escape(pr["timepoint"])})</summary>'
                       f'<div class="plots"><img class="qc" src="data:image/png;base64,{qc_b64}" alt="QC overlay">'
                       f'<img class="qc" src="data:image/png;base64,{radial_b64}" alt="Radial profile"></div>'
                       f'{metrics_table_html(metrics)}</details>')

    out = [f"<h2>{html_mod.escape(title)}</h2>",
           f"<p>{len(all_metrics)} of {len(pairs)} spheroid(s) analysed.</p>"]
    if problems:
        out.append('<div class="warn"><strong>Not included:</strong><ul>' +
                   "".join(f"<li>{html_mod.escape(m)}</li>" for m in problems) + "</ul></div>")
    if all_metrics:
        met_b64 = base64.b64encode(rows_to_csv(all_metrics).encode("utf-8")).decode("ascii")
        prof_b64 = base64.b64encode(rows_to_csv(all_profiles).encode("utf-8")).decode("ascii")
        out.append(f'<p><a download="spheroid_metrics.csv" href="data:text/csv;base64,{met_b64}">'
                   f'Download per-spheroid metrics, all spheroids (CSV)</a> · '
                   f'<a download="radial_profiles.csv" href="data:text/csv;base64,{prof_b64}">'
                   f'Download radial profiles, all spheroids (CSV)</a></p>')
    out.append('<p class="warn"><strong>Check every QC image</strong> (open each spheroid below) before using the numbers.</p>')
    out.append('<div style="overflow-x:auto"><table><tr><th>Spheroid</th><th>Files</th><th>area_um2</th><th>circularity</th>'
               '<th>delta_mu</th><th>core_enrichment</th><th>segmentation</th></tr>' + "".join(rows) + "</table></div>")
    out.append("<h2>QC and metrics per spheroid</h2>" + "".join(details))
    out.append(CS_NOTE)
    # a spheroid link in the summary table opens its QC panel
    out.append("<script>document.querySelectorAll('a[href^=\"#sph-\"]').forEach(function (a) {"
               "a.addEventListener('click', function () { document.getElementById(a.hash.slice(1)).open = true; });"
               "});</script>")
    return "\n".join(out)


def examples_html():
    files = example_files()
    if not files:
        return ""
    if DATASET_URL:
        source = (f'the dataset deposited in the BioImage Archive '
                  f'(<a href="{html_mod.escape(DATASET_URL)}">{DATASET_ACCESSION}</a>)')
    else:
        source = f"the dataset deposited in the BioImage Archive (accession {DATASET_ACCESSION})"
    items = "".join(f'<li><a href="/static/examples/{html_mod.escape(f)}" download>{html_mod.escape(f)}</a></li>'
                    for f in files)
    return f"""<div class="examples">
<h2>Example data</h2>
<p style="margin:0">{len(files) // 2} spheroids ({len(files)} TIFF images, unmodified) from {source}, CC BY 4.0.
Download them to try the upload, or analyse them directly with the parameters set below.</p>
<ul>{items}</ul>
<a href="/examples.zip">Download all example images (ZIP)</a>
<form method="post" style="border:none;padding:0;margin:0.3rem 0 0" onsubmit="var f=document.getElementById('analysis-form');
 ['pixel_size_choice','pixel_size_custom','min_object_size','core_r_cutoff','n_bins','manual_threshold'].forEach(function(n){{this.elements[n].value=f.elements[n].value;}},this);">
<input type="hidden" name="mode" value="example">
<input type="hidden" name="pixel_size_choice"><input type="hidden" name="pixel_size_custom">
<input type="hidden" name="min_object_size"><input type="hidden" name="core_r_cutoff">
<input type="hidden" name="n_bins"><input type="hidden" name="manual_threshold">
<button type="submit" class="secondary">Analyse the example data</button>
</form>
</div>"""


@app.errorhandler(413)
def too_large(_e):
    mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return Response(f'<!doctype html><meta charset="utf-8"><p style="font-family:sans-serif">The selected files '
                    f'exceed {mb} MB in total. Analyse them in smaller groups. <a href="/">Back</a></p>',
                    status=413, mimetype="text/html")


@app.route("/examples.zip")
def examples_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in example_files():
            zf.write(os.path.join(EXAMPLES_DIR, f), arcname=f"spheroid_examples/{f}")
    return Response(buf.getvalue(), mimetype="application/zip",
                    headers={"Content-Disposition": "attachment; filename=spheroid_examples.zip"})


@app.route("/", methods=["GET", "POST"])
def index():
    result_html = ""
    mode = request.form.get("mode", "single") if request.method == "POST" else "single"
    if request.method == "POST":
        try:
            p = read_params(request.form)
            if mode == "example":
                named = [(f, os.path.join(EXAMPLES_DIR, f)) for f in example_files()]
                result_html = batch_result_html(named, p, "Results — example data")
            elif mode == "batch":
                uploads = [f for f in request.files.getlist("batch_files") if f and f.filename]
                if not uploads:
                    raise ValueError("Select the GFP and PKH26 images to analyse.")
                if len(uploads) > 2 * MAX_PAIRS + 10:
                    raise ValueError(f"Too many files: at most {MAX_PAIRS} spheroids "
                                     f"({2 * MAX_PAIRS} images) per run.")
                with tempfile.TemporaryDirectory() as tmpdir:
                    named = []
                    for i, f in enumerate(uploads):
                        # the original name is used only for pairing; stored under a safe name
                        name = os.path.basename(f.filename.replace("\\", "/"))
                        path = os.path.join(tmpdir, f"{i:03d}.tif")
                        f.save(path)
                        named.append((name, path))
                    result_html = batch_result_html(named, p)
            else:
                gfp_file = request.files.get("gfp_file")
                fib_file = request.files.get("fib_file")
                if not (gfp_file and gfp_file.filename and fib_file and fib_file.filename):
                    raise ValueError("Select both images: GFP (melanoma) and PKH26 (fibroblast).")
                with tempfile.TemporaryDirectory() as tmpdir:
                    gfp_path = os.path.join(tmpdir, "gfp.tif")
                    fib_path = os.path.join(tmpdir, "fib.tif")
                    gfp_file.save(gfp_path)
                    fib_file.save(fib_path)
                    result_html = single_result_html(*analyze_pair(gfp_path, fib_path, p))
        except Exception as e:
            # Log the full traceback server-side for debugging, but show only a
            # clean message to the (potentially anonymous, public) user.
            traceback.print_exc()
            result_html = f'<div class="error">Error: {html_mod.escape(str(e))}</div>'

    links = []
    # With a logo the lab link lives on the logo; otherwise list it in the footer
    if LAB_URL and not LOGO_FILE:
        links.append(f'Laboratory: <a href="{html_mod.escape(LAB_URL)}">{html_mod.escape(LAB_URL)}</a>. ')
    if CODE_URL:
        links.append(f'Code: <a href="{html_mod.escape(CODE_URL)}">{html_mod.escape(CODE_URL)}</a>. ')
    logo = ""
    if LOGO_FILE:
        logo = f'<img class="logo" src="/static/{LOGO_FILE}" alt="Lanzafame Lab logo">'
        if LAB_URL:
            logo = f'<a href="{html_mod.escape(LAB_URL)}" title="Lanzafame Lab">{logo}</a>'
    # The institute logo already carries the institute name: with a logo the
    # link lives on the logo, otherwise the name is listed as text
    institute = ""
    if INSTITUTE_LOGO_FILE:
        institute = (f'<img class="inst-logo" src="/static/{INSTITUTE_LOGO_FILE}" '
                     f'alt="{html_mod.escape(INSTITUTE_NAME)}">')
        if INSTITUTE_URL:
            institute = f'<a href="{html_mod.escape(INSTITUTE_URL)}">{institute}</a>'
    elif INSTITUTE_URL:
        institute = f'<a href="{html_mod.escape(INSTITUTE_URL)}">{html_mod.escape(INSTITUTE_NAME)}</a>'
    if institute:
        institute = f'<div class="institute">{institute}</div>'
    html = PAGE.replace("__PAPER_TITLE__", PAPER_TITLE).replace("__LINKS__", "".join(links))
    html = html.replace("__LOGO__", logo).replace("__INSTITUTE__", institute)
    html = html.replace("__PIXEL_SIZE_OPTIONS__", render_options(PIXEL_SIZE_CHOICES, selected="1.62"))
    html = html.replace("__MIN_OBJ_OPTIONS__", render_options(MIN_OBJECT_SIZE_CHOICES, selected="200"))
    html = html.replace("__CORE_CUTOFF_OPTIONS__", render_options(CORE_CUTOFF_CHOICES, selected="0.5"))
    html = html.replace("__N_BINS_OPTIONS__", render_options(N_BINS_CHOICES, selected="20"))
    html = html.replace("__EXAMPLES_HTML__", examples_html())
    html = html.replace("__MODE_SINGLE_CHECKED__", "" if mode == "batch" else " checked")
    html = html.replace("__MODE_BATCH_CHECKED__", " checked" if mode == "batch" else "")
    html = html.replace("__MAX_PAIRS__", str(MAX_PAIRS)).replace("__MAX_FILES__", str(2 * MAX_PAIRS))
    html = html.replace("__RESULT_HTML__", result_html)
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

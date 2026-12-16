import io
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter
from pyembroidery import (
    EmbPattern, EmbThread, write_dst,
    STITCH, JUMP, COLOR_CHANGE, END
)

st.set_page_config(page_title="Mini Embroidery Digitizing Studio", page_icon="🧵", layout="wide")
st.title("🧵 Mini Embroidery Digitizing Studio")
st.caption("Version 4 • Object isolation, edge sharpening, thread-texture preview, stitch simulation and DST export")

st.warning(
    "This is an educational auto-digitizing prototype. It creates basic running-stitch outlines "
    "or scanline fill stitches. It does not yet create professional satin columns, underlay, "
    "pull compensation or production-ready results. Inspect the DST in embroidery software "
    "and test on scrap fabric before using it on a garment."
)

with st.sidebar:
    st.header("1. Design dimensions")
    design_width_mm = st.slider("Maximum width (mm)", 20, 180, 80, 5)
    design_height_mm = st.slider("Maximum height (mm)", 20, 180, 80, 5)
    st.header("2. Stitch settings")
    stitch_mode = st.selectbox("Stitch type", ["Fill stitch", "Running-stitch outline"])
    fill_spacing_mm = st.slider("Fill spacing (mm)", 0.3, 1.5, 0.5, 0.1)
    fill_angle = st.selectbox("Fill angle", [0, 15, 30, 45, 60, 75, 90], index=3)
    running_length_mm = st.slider("Running stitch length (mm)", 1.0, 4.0, 2.5, 0.5)
    st.header("3. Color settings")
    max_colors = st.slider("Maximum thread colors", 2, 12, 6)
    min_region_percent = st.slider("Ignore tiny color regions (%)", 0.0, 2.0, 0.15, 0.05)
    st.header("4. Image preparation")
    brightness = st.slider("Brightness", 0.5, 1.8, 1.0, 0.05)
    contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.05)
    sharpen_amount = st.slider("Edge sharpness", 0, 250, 110, 10)
    isolate_object = st.checkbox("Try automatic object isolation (GrabCut)", value=False)
    st.caption("Best for one main object against a reasonably simple background. Review the result.")
    thread_texture = st.checkbox("Show raised thread texture in preview", value=True)
    remove_light_bg = st.checkbox("Normalize near-white background", value=False)
    skip_white_background = st.checkbox("Do not stitch white background", value=True)
    bg_threshold = st.slider("Background whiteness threshold", 200, 255, 245, 1, disabled=not remove_light_bg)

uploaded = st.file_uploader("Upload artwork (PNG, JPG or JPEG)", type=["png", "jpg", "jpeg"])

def add_abs(pattern, command, x_mm, y_mm):
    # PyEmbroidery uses 0.1 mm coordinate units.
    pattern.add_stitch_absolute(command, int(round(x_mm * 10)), int(round(y_mm * 10)))

def interpolate_segment(x1, y1, x2, y2, max_len_mm, mm_per_px):
    distance_mm = math.hypot((x2 - x1) * mm_per_px, (y2 - y1) * mm_per_px)
    count = max(1, int(math.ceil(distance_mm / max_len_mm)))
    return [
        (x1 + (x2 - x1) * i / count, y1 + (y2 - y1) * i / count)
        for i in range(count + 1)
    ]

def quantize_artwork(pil_img, colors):
    return pil_img.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)

def make_stitch_design(labels, palette, physical_mm_per_px, mode, spacing_mm, angle_deg,
                       run_len_mm, min_region_percent, skip_white_background):
    h, w = labels.shape
    pattern = EmbPattern()
    preview = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(preview)
    color_rows = []
    all_preview_segments = []
    total_stitches = 0
    used_colors = 0
    min_pixels = max(8, int(labels.size * min_region_percent / 100.0))
    unique_labels, counts = np.unique(labels, return_counts=True)
    regions = sorted(
        [(int(lab), int(cnt)) for lab, cnt in zip(unique_labels, counts) if int(cnt) >= min_pixels],
        key=lambda x: x[1],
        reverse=True
    )

    for label, pixel_count in regions:
        rgb = tuple(int(v) for v in palette[label * 3: label * 3 + 3])
        if skip_white_background and min(rgb) >= 245:
            continue
        mask = (labels == label).astype(np.uint8) * 255
        thread = EmbThread()
        thread.set_color(rgb[0], rgb[1], rgb[2])
        thread.description = f"Thread {used_colors + 1}"

        if used_colors > 0:
            add_abs(pattern, COLOR_CHANGE, 0, 0)
        pattern.add_thread(thread)
        used_colors += 1
        color_stitch_count = 0

        if mode == "Fill stitch":
            # Rotate mask to create angled scan lines, then map scanline endpoints back.
            center = (w / 2.0, h / 2.0)
            rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
            rotated = cv2.warpAffine(mask, rot, (w, h), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            inv = cv2.invertAffineTransform(rot)
            step_px = max(1, int(round(spacing_mm / physical_mm_per_px)))
            row_idx = 0
            for yy in range(0, h, step_px):
                xs = np.flatnonzero(rotated[yy] > 0)
                if len(xs) < 2:
                    continue
                runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
                runs = [r for r in runs if len(r) >= 2]
                if row_idx % 2:
                    runs.reverse()
                for run in runs:
                    xa, xb = int(run[0]), int(run[-1])
                    if row_idx % 2:
                        xa, xb = xb, xa
                    endpoints = []
                    for xx in (xa, xb):
                        ox = inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2]
                        oy = inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]
                        endpoints.append((float(ox), float(oy)))
                    (x1, y1), (x2, y2) = endpoints
                    x1 = min(max(x1, 0), w - 1); x2 = min(max(x2, 0), w - 1)
                    y1 = min(max(y1, 0), h - 1); y2 = min(max(y2, 0), h - 1)
                    add_abs(pattern, JUMP, x1 * physical_mm_per_px, y1 * physical_mm_per_px)
                    add_abs(pattern, STITCH, x1 * physical_mm_per_px, y1 * physical_mm_per_px)
                    add_abs(pattern, STITCH, x2 * physical_mm_per_px, y2 * physical_mm_per_px)
                    segment = ((x1, y1), (x2, y2), rgb)
                    all_preview_segments.append(segment)
                    if thread_texture:
                        dark = tuple(max(0, int(c * 0.58)) for c in rgb)
                        light = tuple(min(255, int(c + (255 - c) * 0.42)) for c in rgb)
                        draw.line((x1, y1 + 1, x2, y2 + 1), fill=dark, width=2)
                        draw.line((x1, y1, x2, y2), fill=rgb, width=2)
                        draw.line((x1, y1 - 1, x2, y2 - 1), fill=light, width=1)
                    else:
                        draw.line((x1, y1, x2, y2), fill=rgb, width=1)
                    color_stitch_count += 2
                row_idx += 1
        else:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 5:
                    continue
                points = contour[:, 0, :]
                if len(points) < 2:
                    continue
                path = []
                for i in range(len(points)):
                    x1, y1 = points[i]
                    x2, y2 = points[(i + 1) % len(points)]
                    interpolated = interpolate_segment(
                        float(x1), float(y1), float(x2), float(y2),
                        run_len_mm, physical_mm_per_px
                    )
                    path.extend(interpolated[:-1])
                if len(path) < 2:
                    continue
                sx, sy = path[0]
                add_abs(pattern, JUMP, sx * physical_mm_per_px, sy * physical_mm_per_px)
                add_abs(pattern, STITCH, sx * physical_mm_per_px, sy * physical_mm_per_px)
                rounded_path = []
                for x, y in path[1:]:
                    add_abs(pattern, STITCH, x * physical_mm_per_px, y * physical_mm_per_px)
                    rounded_path.append((x, y))
                    color_stitch_count += 1
                path_points = [(p[0], p[1]) for p in path] + [(sx, sy)]
                if thread_texture:
                    dark = tuple(max(0, int(c * 0.58)) for c in rgb)
                    light = tuple(min(255, int(c + (255 - c) * 0.42)) for c in rgb)
                    shifted_dark = [(x, y + 1) for x, y in path_points]
                    shifted_light = [(x, y - 1) for x, y in path_points]
                    draw.line(shifted_dark, fill=dark, width=2)
                    draw.line(path_points, fill=rgb, width=2)
                    draw.line(shifted_light, fill=light, width=1)
                else:
                    draw.line(path_points, fill=rgb, width=1)
                all_preview_segments.append((path[0], path[-1], rgb))
        total_stitches += color_stitch_count
        color_rows.append({
            "Thread": used_colors,
            "Color": f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}",
            "Pixels represented": pixel_count,
            "Estimated stitches": color_stitch_count
        })

    add_abs(pattern, END, 0, 0)
    return pattern, preview, color_rows, total_stitches, all_preview_segments

if uploaded:
    original = Image.open(uploaded).convert("RGB")
    prepared = ImageEnhance.Brightness(original).enhance(brightness)
    prepared = ImageEnhance.Contrast(prepared).enhance(contrast)
    if sharpen_amount > 0:
        prepared = prepared.filter(ImageFilter.UnsharpMask(radius=2, percent=sharpen_amount, threshold=3))
    if isolate_object:
        rgb_array = np.array(prepared)
        h_img, w_img = rgb_array.shape[:2]
        if min(h_img, w_img) >= 20:
            gc_mask = np.zeros((h_img, w_img), np.uint8)
            bg_model = np.zeros((1, 65), np.float64)
            fg_model = np.zeros((1, 65), np.float64)
            margin_x = max(1, int(w_img * 0.04))
            margin_y = max(1, int(h_img * 0.04))
            rect = (margin_x, margin_y, max(1, w_img - 2 * margin_x), max(1, h_img - 2 * margin_y))
            try:
                cv2.grabCut(cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR), gc_mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
                foreground = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                rgba = np.dstack([rgb_array, foreground])
                isolated = Image.fromarray(rgba, "RGBA")
                white_bg = Image.new("RGBA", isolated.size, (255, 255, 255, 255))
                prepared = Image.alpha_composite(white_bg, isolated).convert("RGB")
            except cv2.error:
                st.warning("Automatic isolation could not separate this image. Continuing with the original background.")

    left, right = st.columns(2)
    with left:
        st.subheader("Original artwork")
        st.image(original, use_container_width=True)
    with right:
        st.subheader("Prepared artwork")
        st.image(prepared, use_container_width=True)

    if remove_light_bg:
        arr = np.array(prepared)
        light_mask = np.min(arr, axis=2) >= bg_threshold
        arr[light_mask] = [255, 255, 255]
        prepared = Image.fromarray(arr)

    if st.button("🧵 Generate stitch design", type="primary"):
        with st.spinner("Preparing colors and generating stitch commands..."):
            # Render at 3 pixels per millimetre for smoother paths.
            target_w_px = design_width_mm * 3
            target_h_px = design_height_mm * 3
            scale = min(target_w_px / prepared.width, target_h_px / prepared.height)
            new_w = max(1, int(round(prepared.width * scale)))
            new_h = max(1, int(round(prepared.height * scale)))
            resized = prepared.resize((new_w, new_h), Image.Resampling.LANCZOS)

            # Center the design on a white canvas matching the selected design dimensions.
            canvas = Image.new("RGB", (target_w_px, target_h_px), "white")
            offset = ((target_w_px - new_w) // 2, (target_h_px - new_h) // 2)
            canvas.paste(resized, offset)

            quantized = quantize_artwork(canvas, max_colors)
            labels = np.asarray(quantized)
            palette = quantized.getpalette()
            mm_per_px = 1.0 / 3.0

            pattern, preview, color_rows, stitch_count, segments = make_stitch_design(
                labels, palette, mm_per_px, stitch_mode, fill_spacing_mm,
                fill_angle, running_length_mm, min_region_percent, skip_white_background
            )

            with tempfile.NamedTemporaryFile(suffix=".dst", delete=False) as tmp:
                dst_path = tmp.name
            write_dst(pattern, dst_path)
            dst_data = Path(dst_path).read_bytes()
            Path(dst_path).unlink(missing_ok=True)

            preview_buf = io.BytesIO()
            preview.resize((preview.width * 2, preview.height * 2), Image.Resampling.NEAREST).save(preview_buf, format="PNG")

            st.session_state["dst_data"] = dst_data
            st.session_state["preview_png"] = preview_buf.getvalue()
            st.session_state["thread_rows"] = color_rows
            st.session_state["stitch_count"] = stitch_count
            st.session_state["segments"] = segments
            st.session_state["canvas_size"] = (design_width_mm, design_height_mm)
            st.session_state["preview_base"] = preview
            st.session_state["generated_mode"] = stitch_mode

if "dst_data" in st.session_state:
    st.divider()
    st.subheader("5. Stitch simulation and results")
    segments = st.session_state["segments"]
    total_segments = len(segments)
    if total_segments:
        progress_pct = st.slider("Simulation progress (%)", 0, 100, 100, 5)
        visible_count = max(0, int(total_segments * progress_pct / 100))
        sim = Image.new("RGB", st.session_state["preview_base"].size, "white")
        sim_draw = ImageDraw.Draw(sim)
        for seg in segments[:visible_count]:
            (x1, y1), (x2, y2), rgb = seg
            sim_draw.line((x1, y1, x2, y2), fill=rgb, width=1)
        st.image(sim.resize((sim.width * 2, sim.height * 2), Image.Resampling.NEAREST),
                 caption=f"Stitch path simulation • {progress_pct}% complete", use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated stitch commands", f'{st.session_state["stitch_count"]:,}')
    c2.metric("Thread colors", len(st.session_state["thread_rows"]))
    c3.metric("Design area", f'{st.session_state["canvas_size"][0]} × {st.session_state["canvas_size"][1]} mm')

    st.subheader("6. Thread palette and color breakdown")
    st.dataframe(pd.DataFrame(st.session_state["thread_rows"]), use_container_width=True, hide_index=True)

    csv_bytes = pd.DataFrame(st.session_state["thread_rows"]).to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download thread palette (CSV)", csv_bytes, "thread_palette.csv", "text/csv")
    st.download_button("⬇️ Download stitch preview (PNG)", st.session_state["preview_png"],
                       "stitch_preview.png", "image/png")
    st.download_button("⬇️ Download embroidery machine file (DST)", st.session_state["dst_data"],
                       "mini_embroidery_design.dst", "application/octet-stream", type="primary")

    st.success("DST file generated. It is an experimental stitch file; inspect and test it before production.")

st.divider()
st.subheader("Current prototype capabilities")
st.markdown(
    "- Image upload and side-by-side artwork preview\n"
    "- Brightness and contrast adjustment\n"
    "- Optional near-white background cleanup\n"
    "- Automatic color reduction and thread palette report\n"
    "- Fill stitches with adjustable spacing and angle\n"
    "- Running-stitch outlines with adjustable stitch length\n"
    "- Progressive stitch-path simulation\n"
    "- DST, PNG preview and CSV palette downloads"
)
st.caption("Not yet supported: semantic AI object recognition, professional satin columns, lettering, manual node editing, underlay, pull compensation, trims/jump optimization, machine-specific testing.")

import io
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from pyembroidery import EmbPattern, EmbThread, write_dst

st.set_page_config(page_title="Mini Embroidery Digitizing Studio", page_icon="🧵", layout="wide")
st.title("🧵 Mini Embroidery Digitizing Studio")
st.caption("Artwork → stitch paths → preview → DST machine file")

st.warning(
    "Hackathon prototype only. Automatic digitizing is approximate. It does not yet provide "
    "professional satin columns, underlay, pull compensation, or production-quality stitch editing. "
    "Inspect the DST in embroidery software and test on scrap fabric before machine use."
)

with st.sidebar:
    st.header("Design settings")
    hoop_width = st.slider("Maximum design width (mm)", 20, 180, 80, 5)
    hoop_height = st.slider("Maximum design height (mm)", 20, 180, 80, 5)
    color_limit = st.slider("Thread colors", 2, 10, 5)
    method = st.selectbox("Stitch method", ["Fill stitches", "Running-stitch outlines"])
    fill_spacing = st.slider("Fill spacing (mm)", 0.3, 1.2, 0.5, 0.1)
    running_length = st.slider("Running stitch length (mm)", 1.0, 4.0, 2.5, 0.5)

uploaded = st.file_uploader("Upload artwork (PNG or JPG)", type=["png", "jpg", "jpeg"])

def add_point(pattern, command, x_mm, y_mm):
    # PyEmbroidery uses 0.1 mm coordinate units.
    pattern.add_stitch_absolute(command, int(round(x_mm * 10)), int(round(y_mm * 10)))

if uploaded:
    original = Image.open(uploaded).convert("RGB")
    st.subheader("1. Artwork")
    st.image(original, caption=f"{original.width} × {original.height} pixels", width=420)

    if st.button("Generate stitch design", type="primary"):
        with st.spinner("Converting image colors into embroidery paths..."):
            scale = min(hoop_width / original.width, hoop_height / original.height)
            out_w = max(1, int(round(original.width * scale)))
            out_h = max(1, int(round(original.height * scale)))
            resized = original.resize((out_w, out_h), Image.Resampling.LANCZOS)
            indexed = resized.quantize(colors=color_limit, method=Image.Quantize.MEDIANCUT)
            labels = np.asarray(indexed)
            palette = indexed.getpalette()

            # Each output pixel represents approximately one square millimetre after fitting.
            mm_per_px_x = (out_w / scale) * scale / out_w
            mm_per_px_y = (out_h / scale) * scale / out_h
            mm_per_px_x = mm_per_px_y = 1.0

            regions = []
            for label in np.unique(labels):
                count = int(np.count_nonzero(labels == label))
                if count < max(8, int(labels.size * 0.0005)):
                    continue
                rgb = tuple(palette[int(label) * 3:int(label) * 3 + 3])
                regions.append((int(label), rgb, count))
            regions.sort(key=lambda item: item[2], reverse=True)

            pattern = EmbPattern()
            preview = Image.new("RGB", (out_w, out_h), "white")
            draw = ImageDraw.Draw(preview)
            total_stitches = 0
            used_colors = 0
            color_rows = []
            fill_step_px = max(1, int(round(fill_spacing / mm_per_px_y)))
            run_step_mm = running_length

            for region_index, (label, rgb, pixel_count) in enumerate(regions):
                mask = (labels == label).astype(np.uint8) * 255
                thread = EmbThread()
                thread.set_hex_color(f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}")
                thread.description = f"Color {used_colors + 1}"
                pattern.add_thread(thread)
                if used_colors:
                    add_point(pattern, EmbPattern.COLOR_CHANGE, 0, 0)
                used_colors += 1

                if method == "Fill stitches":
                    row_number = 0
                    for y in range(0, mask.shape[0], fill_step_px):
                        xs = np.flatnonzero(mask[y] > 0)
                        if len(xs) < 2:
                            continue
                        runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
                        runs = [r for r in runs if len(r) >= 2]
                        if row_number % 2:
                            runs.reverse()
                        for run in runs:
                            x_start, x_end = int(run[0]), int(run[-1])
                            if row_number % 2:
                                x_start, x_end = x_end, x_start
                            x1, x2, yy = x_start * mm_per_px_x, x_end * mm_per_px_x, y * mm_per_px_y
                            add_point(pattern, EmbPattern.JUMP, x1, yy)
                            add_point(pattern, EmbPattern.STITCH, x1, yy)
                            add_point(pattern, EmbPattern.STITCH, x2, yy)
                            draw.line((x_start, y, x_end, y), fill=rgb, width=1)
                            total_stitches += 2
                        row_number += 1
                else:
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for contour in contours:
                        if cv2.contourArea(contour) < 5:
                            continue
                        pts = contour[:, 0, :]
                        path = []
                        for i in range(len(pts)):
                            x1, y1 = pts[i]
                            x2, y2 = pts[(i + 1) % len(pts)]
                            dist = math.hypot((x2 - x1) * mm_per_px_x, (y2 - y1) * mm_per_px_y)
                            steps = max(1, int(math.ceil(dist / run_step_mm)))
                            for step in range(steps):
                                t = step / steps
                                path.append((int(round(x1 + (x2 - x1) * t)), int(round(y1 + (y2 - y1) * t))))
                        if len(path) < 2:
                            continue
                        x0, y0 = path[0]
                        add_point(pattern, EmbPattern.JUMP, x0 * mm_per_px_x, y0 * mm_per_px_y)
                        add_point(pattern, EmbPattern.STITCH, x0 * mm_per_px_x, y0 * mm_per_px_y)
                        for x, y in path[1:]:
                            add_point(pattern, EmbPattern.STITCH, x * mm_per_px_x, y * mm_per_px_y)
                            total_stitches += 1
                        draw.line(path + [path[0]], fill=rgb, width=1)

                color_rows.append({"Thread": used_colors, "Color": f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}", "Image pixels": pixel_count})

            add_point(pattern, EmbPattern.END, 0, 0)
            if used_colors == 0:
                st.error("No usable color regions found. Please try a clearer image.")
                st.stop()

            with tempfile.NamedTemporaryFile(suffix=".dst", delete=False) as temp:
                dst_path = temp.name
            write_dst(pattern, dst_path)
            dst_data = Path(dst_path).read_bytes()
            Path(dst_path).unlink(missing_ok=True)

            preview_big = preview.resize((out_w * 3, out_h * 3), Image.Resampling.NEAREST)
            preview_buffer = io.BytesIO()
            preview_big.save(preview_buffer, format="PNG")

            st.session_state["dst_data"] = dst_data
            st.session_state["preview_data"] = preview_buffer.getvalue()
            st.session_state["stitch_total"] = total_stitches
            st.session_state["color_rows"] = color_rows
            st.session_state["actual_size"] = (out_w, out_h)

if "dst_data" in st.session_state:
    st.subheader("2. Stitch preview")
    st.image(st.session_state["preview_data"], use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Estimated stitch commands", f'{st.session_state["stitch_total"]:,}')
    b.metric("Thread colors", len(st.session_state["color_rows"]))
    c.metric("Design size", f'{st.session_state["actual_size"][0]} × {st.session_state["actual_size"][1]} mm')
    st.subheader("3. Thread palette")
    st.table(st.session_state["color_rows"])
    st.download_button(
        "⬇️ Download embroidery machine file (.DST)",
        data=st.session_state["dst_data"],
        file_name="mini_embroidery_design.dst",
        mime="application/octet-stream",
        type="primary",
    )
    st.download_button(
        "⬇️ Download stitch preview (.PNG)",
        data=st.session_state["preview_data"],
        file_name="stitch_preview.png",
        mime="image/png",
    )
    st.success("DST file created. Test it carefully before stitching a real item.")

st.divider()
st.caption("Mini Embroidery Digitizing Studio • Hackathon prototype")

import os
import json
import io
import math
import streamlit as st
from PIL import Image

try:
    from groq import Groq
except ImportError:
    Groq = None

st.set_page_config(
    page_title="Mini Embroidery Digitizing Studio",
    page_icon="🧵",
    layout="wide",
)

st.title("🧵 Mini Embroidery Digitizing Studio")
st.caption("A beginner-friendly AI-assisted embroidery planning prototype")

st.info(
    "This prototype creates an embroidery digitizing plan and design preview. "
    "It does not yet generate machine-ready DST/PES embroidery files. "
    "A professional digitizer should check the plan before production."
)

with st.sidebar:
    st.header("Design settings")
    width_cm = st.number_input("Design width (cm)", min_value=1.0, max_value=30.0, value=8.0, step=0.5)
    height_cm = st.number_input("Design height (cm)", min_value=1.0, max_value=30.0, value=8.0, step=0.5)
    fabric = st.selectbox(
        "Fabric",
        ["Cotton", "Denim", "T-shirt knit", "Felt", "Canvas", "Other"],
    )
    stitch_type = st.selectbox(
        "Preferred stitch style",
        ["Satin stitch", "Fill stitch", "Running stitch", "Mixed stitches"],
    )
    detail_level = st.selectbox("Design detail", ["Simple", "Medium", "Detailed"])
    thread_colors = st.slider("Approximate thread colors", 1, 12, 4)

st.subheader("1. Upload your design")
uploaded_file = st.file_uploader(
    "Choose a PNG, JPG, or JPEG image",
    type=["png", "jpg", "jpeg"],
)

image = None
if uploaded_file:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Uploaded design", use_container_width=True)
        with right:
            st.write("**Image information**")
            st.write(f"Image size: {image.width} × {image.height} pixels")
            st.write(f"Selected embroidery size: {width_cm:g} × {height_cm:g} cm")
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")

st.subheader("2. Generate an AI digitizing plan")
api_key = st.text_input(
    "Groq API key",
    type="password",
    help="Paste your Groq API key. It is used only for this app session.",
)

def create_prompt():
    return f"""
You are an embroidery digitizing assistant helping a beginner prepare a design plan.
Review the uploaded image concept (the image is attached separately when supported) and
create a practical, cautious embroidery plan.

Settings:
- Design size: {width_cm} cm wide × {height_cm} cm high
- Fabric: {fabric}
- Preferred stitch style: {stitch_type}
- Detail level: {detail_level}
- Approximate thread colors available: {thread_colors}

Return clear headings for:
1. Design description
2. Suggested stitch sequence (background to foreground)
3. Suggested stitch types for each major area
4. Suggested thread color list (maximum {thread_colors})
5. Approximate stitch-count range, with a note that it is only an estimate
6. Stabilizer and hooping suggestions for the selected fabric
7. Potential digitizing problems (pull compensation, density, small text, jump stitches)
8. Quality-check checklist before stitching

Do not claim that you generated a DST, PES, EXP, or other machine file.
If details cannot be determined from the image, state the assumptions.
"""

def ask_groq(prompt, key):
    if Groq is None:
        raise RuntimeError("The Groq package is not installed. Install requirements.txt first.")
    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a careful, practical embroidery digitizing planning assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1800,
    )
    return response.choices[0].message.content

if st.button("✨ Generate digitizing plan", type="primary", disabled=not uploaded_file):
    if not api_key.strip():
        st.warning("Please enter your Groq API key first.")
    elif image is None:
        st.warning("Please upload a valid image.")
    else:
        with st.spinner("Preparing your embroidery plan..."):
            try:
                plan = ask_groq(create_prompt(), api_key.strip())
                st.session_state["embroidery_plan"] = plan
                st.session_state["design_name"] = uploaded_file.name
            except Exception as exc:
                st.error(f"Could not generate the plan: {exc}")

if "embroidery_plan" in st.session_state:
    st.subheader("3. Your AI-generated embroidery plan")
    st.markdown(st.session_state["embroidery_plan"])
    st.download_button(
        "⬇️ Download plan as text",
        data=st.session_state["embroidery_plan"],
        file_name="embroidery_digitizing_plan.txt",
        mime="text/plain",
    )

st.divider()
st.caption(
    "Mini Embroidery Digitizing Studio • Prototype for learning and hackathon demonstration"
)

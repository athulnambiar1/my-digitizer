"""NE111 Plot Digitizer: extract numerical data from a graph image.

Run with: uv run streamlit run app.py
Dependencies: streamlit, numpy, pandas, pillow, streamlit-image-coordinates
"""
import colorsys
import csv
import hashlib
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from streamlit_image_coordinates import streamlit_image_coordinates


# ------------------------- Coordinate mathematics -------------------------

def axis_transform(value, scale):
    """Work in log10 space for a logarithmic axis and ordinary space otherwise."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Axis values and data must be finite numbers.")
    if scale == "Logarithmic":
        if value <= 0:
            raise ValueError("Logarithmic axes require values greater than zero.")
        return math.log10(value)
    return value


def axis_inverse(value, scale):
    """Convert a linearized value back to the original axis scale."""
    try:
        result = 10.0 ** float(value) if scale == "Logarithmic" else float(value)
    except OverflowError as exc:
        raise ValueError("Coordinate is outside the supported numeric range.") from exc
    if not math.isfinite(result) or (scale == "Logarithmic" and result <= 0):
        raise ValueError("Coordinate is outside the supported numeric range.")
    return result


def make_calibration(points, x0, x1, y0, y1, xscale, yscale):
    """Build an affine coordinate system using three clicked image positions.

    O represents (x0, y0), X represents (x1, y0), and Y represents (x0, y1).
    The columns of the matrix are the two axis vectors in image pixels.
    """
    origin, xref, yref = np.asarray(points, dtype=float)
    vx, vy = xref - origin, yref - origin
    nx, ny = np.linalg.norm(vx), np.linalg.norm(vy)
    if min(nx, ny) < 2:
        raise ValueError("Choose reference points farther from the origin.")
    matrix = np.column_stack((vx, vy))
    # Normalizing the determinant checks the angle between the axes.
    if abs(np.linalg.det(matrix)) / (nx * ny) < 0.05:
        raise ValueError("The axis reference points are almost on one line. Try again.")
    start = np.array([axis_transform(x0, xscale), axis_transform(y0, yscale)])
    end = np.array([axis_transform(x1, xscale), axis_transform(y1, yscale)])
    delta = end - start
    if not np.isfinite(delta).all() or np.any(delta == 0):
        raise ValueError("Each axis needs two distinct reference values of a valid range.")
    return {"origin": origin, "matrix": matrix, "start": start,
            "delta": delta, "scales": (xscale, yscale)}


def pixel_to_data(pixel, cal):
    """Solve M*[u,v] = P-O, then convert the fractions to graph values."""
    fractions = np.linalg.solve(cal["matrix"], np.asarray(pixel) - cal["origin"])
    values = cal["start"] + fractions * cal["delta"]
    return tuple(axis_inverse(value, scale) for value, scale in zip(values, cal["scales"]))


def data_to_pixel(point, cal):
    """Reverse the calibration so edited numerical data can move image markers."""
    linear = np.array([axis_transform(v, s) for v, s in zip(point, cal["scales"])])
    fractions = (linear - cal["start"]) / cal["delta"]
    pixel = cal["origin"] + cal["matrix"] @ fractions
    if not np.isfinite(pixel).all():
        raise ValueError("Point cannot be displayed at this scale.")
    return tuple(pixel)


# ------------------------- CSV and image functions ------------------------

def csv_rows(datasets, x_label, y_label):
    """Two columns per dataset; pad shorter datasets with empty cells."""
    first, second = [], []
    for dataset in datasets.values():
        first.extend([dataset["name"], ""])
        second.extend([x_label, y_label])
    rows = [first, second]
    count = max((len(d["points"]) for d in datasets.values()), default=0)
    for i in range(count):
        row = []
        for dataset in datasets.values():
            if i < len(dataset["points"]):
                x, y = dataset["points"][i]
                row.extend([format(x, ".15g"), format(y, ".15g")])
            else:
                row.extend(["", ""])
        rows.append(row)
    return rows


def make_csv(datasets, x_label, y_label):
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(csv_rows(datasets, x_label, y_label))
    return buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=4)
def load_image(contents):
    """Normalize color, grayscale, palette and transparent images to RGB."""
    with Image.open(io.BytesIO(contents)) as original:
        original.seek(0)  # Use the first frame/page of a GIF or TIFF.
        image = ImageOps.exif_transpose(original).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        white.alpha_composite(image)
        return white.convert("RGB")


def zoom_box(size, zoom, horizontal, vertical):
    """Return a crop in original-image coordinates. Sliders pan within the image."""
    w, h = size
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left = round((w - cw) * horizontal / 100)
    top = round((h - ch) * vertical / 100)
    return left, top, left + cw, top + ch


def click_to_pixel(event, crop):
    """Map browser coordinates to original pixels, accounting for resize and zoom."""
    left, top, right, bottom = crop
    width, height = float(event["width"]), float(event["height"])
    if width <= 0 or height <= 0:
        raise ValueError("Image has not finished loading.")
    return (left + float(event["x"]) * (right - left) / width,
            top + float(event["y"]) * (bottom - top) / height)


def draw_view(image, crop, points, calibration, datasets):
    """Draw onto a resized copy; the uploaded image is never modified."""
    left, top, right, bottom = crop
    cw, ch = right - left, bottom - top
    # Limit the displayed image size, but keep the source at full resolution.
    factor = min(1000 / cw, 850 / ch)
    w, h = max(1, round(cw * factor)), max(1, round(ch * factor))
    view = image.crop(crop).resize((w, h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)

    def screen_point(pixel):
        return ((pixel[0] - left) * w / cw, (pixel[1] - top) * h / ch)

    def marker(pixel, color, radius=5, label=None):
        x, y = screen_point(pixel)
        if not (-radius <= x <= w + radius and -radius <= y <= h + radius):
            return
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color,
                     outline="white", width=2)
        if label:
            # Keep the text readable on both white and dark graphs.
            draw.text((x + 9, y - 15), label, fill=color,
                      stroke_width=2, stroke_fill="white")

    if calibration is not None:
        for dataset in datasets.values():
            for point in dataset["points"]:
                try:
                    marker(data_to_pixel(point, calibration), dataset["color"])
                except ValueError:
                    pass
    # Show calibration guides even after digitizing begins.
    for i, pixel in enumerate(points):
        marker(pixel, "#222222", 6, ("O", "X", "Y")[i])
    return view


# ------------------------- Session and dataset state ----------------------

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
           "#7651A8", "#008B8B", "#B7415A", "#59752B", "#546E7A"]


def dataset_color(index, used):
    """Choose a unique color, including after the initial palette runs out."""
    while True:
        if index < len(PALETTE):
            color = PALETTE[index]
        else:
            rgb = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.8, 0.78)
            color = "#" + "".join(f"{round(channel * 255):02X}" for channel in rgb)
        if color not in used:
            return color
        index += 1


def new_project(image_id):
    return {"image_id": image_id, "refs": [], "cal": None, "datasets": {},
            "next_id": 0, "active": None, "revision": 0, "last_click": None,
            "click_generation": 0}


def add_dataset(project):
    number = project["next_id"]
    project["next_id"] += 1
    colors = {d["color"] for d in project["datasets"].values()}
    project["datasets"][number] = {"name": f"Dataset {number + 1}",
                                   "color": dataset_color(number, colors), "points": []}
    project["active"] = number
    project["revision"] += 1
    return number


def reset_calibration(project):
    project["refs"] = []
    project["cal"] = None
    for dataset in project["datasets"].values():
        dataset["points"] = []
    project["revision"] += 1
    project["click_generation"] += 1
    project["last_click"] = None


# ------------------------------ Streamlit UI ------------------------------

def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    st.title("Plot Digitizer")
    st.caption("NE111 · Convert a graph image into numerical data")
    st.write("Upload a graph, calibrate its axes, and click points to build a downloadable dataset.")

    uploaded = st.file_uploader("Upload a graph image", type=["png", "jpg", "jpeg", "gif", "tiff", "tif"])
    if uploaded is None:
        # Removing an upload ends its project, even if the same image is later uploaded.
        st.session_state.pop("project", None)
        st.info("Choose a color or grayscale graph to get started. GIF and TIFF use the first frame/page.")
        return
    contents = uploaded.getvalue()
    image_id = hashlib.sha256(contents).hexdigest()
    try:
        image = load_image(contents)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(f"Could not read this image: {error}")
        return

    if "project" not in st.session_state or st.session_state.project["image_id"] != image_id:
        # A new image must not inherit the previous graph's calibration or points.
        st.session_state.project = new_project(image_id)
        st.session_state["project_serial"] = st.session_state.get("project_serial", 0) + 1
    project = st.session_state.project
    prefix = f"p{st.session_state.project_serial}"
    datasets = project["datasets"]

    with st.sidebar:
        st.header("1 · Axis settings")
        x_label = st.text_input("X-axis label", "X", key=f"{prefix}_xlabel").strip() or "X"
        y_label = st.text_input("Y-axis label", "Y", key=f"{prefix}_ylabel").strip() or "Y"
        locked = project["cal"] is not None
        xscale = st.selectbox("X-axis scale", ["Linear", "Logarithmic"], disabled=locked, key=f"{prefix}_xscale")
        yscale = st.selectbox("Y-axis scale", ["Linear", "Logarithmic"], disabled=locked, key=f"{prefix}_yscale")
        st.caption("Enter the actual tick values, not their logarithms. The origin is the shared reference corner, not necessarily (0, 0).")
        # Keep settings when the user recalibrates; log defaults are positive.
        x0 = st.number_input("X value at O", value=1.0 if xscale == "Logarithmic" else 0.0,
                             format="%.10g", disabled=locked, key=f"{prefix}_x0_{xscale}")
        x1 = st.number_input("X value at X reference", value=100.0 if xscale == "Logarithmic" else 10.0,
                             format="%.10g", disabled=locked, key=f"{prefix}_x1_{xscale}")
        y0 = st.number_input("Y value at O", value=1.0 if yscale == "Logarithmic" else 0.0,
                             format="%.10g", disabled=locked, key=f"{prefix}_y0_{yscale}")
        y1 = st.number_input("Y value at Y reference", value=100.0 if yscale == "Logarithmic" else 10.0,
                             format="%.10g", disabled=locked, key=f"{prefix}_y1_{yscale}")
        st.divider()
        st.header("2 · Calibration")
        labels = ["O — shared reference corner", "X — known point along x-axis", "Y — known point along y-axis"]
        for i, label in enumerate(labels):
            st.write(("✅ " if i < len(project["refs"]) else "⬜ ") + label)
        if not locked:
            if st.button("Undo reference click", disabled=not project["refs"], key=f"{prefix}_undo_ref"):
                project["refs"].pop()
                st.rerun()
            if st.button("Calibrate axes", type="primary", disabled=len(project["refs"]) != 3, key=f"{prefix}_calibrate"):
                try:
                    project["cal"] = make_calibration(project["refs"], x0, x1, y0, y1, xscale, yscale)
                except ValueError as error:
                    st.error(str(error))
                else:
                    if not datasets:
                        add_dataset(project)
                    project["click_generation"] += 1
                    st.rerun()
        else:
            st.success("Axes calibrated")
        if st.button("Reset calibration & clear points", key=f"{prefix}_reset"):
            reset_calibration(project)
            st.rerun()
        st.caption("Reset clears extracted points from all datasets but keeps their names and colors.")

        st.divider()
        st.header("3 · View / zoom")
        zoom = st.slider("Zoom", 1.0, 8.0, 1.0, 0.5, key=f"{prefix}_zoom", format="%.1fx")
        pan_x = st.slider("Pan horizontally", 0, 100, 50, disabled=zoom == 1, key=f"{prefix}_panx")
        pan_y = st.slider("Pan vertically", 0, 100, 50, disabled=zoom == 1, key=f"{prefix}_pany")
        st.caption("At 1× the whole image is visible. Zoom in and move the pan sliders to inspect a region.")

    cal = project["cal"]
    graph_col, data_col = st.columns([3, 2], gap="large")
    # Process table changes BEFORE drawing the graph, so edited points move immediately.
    with data_col:
        st.subheader("Datasets")
        if cal is None:
            st.info("Calibrate the axes to begin extracting data.")
        else:
            selection_key = f"{prefix}_active"
            if st.button("＋ Add dataset", key=f"{prefix}_add"):
                new_id = add_dataset(project)
                st.session_state[selection_key] = new_id
            if datasets:
                if st.session_state.get(selection_key) not in datasets:
                    st.session_state[selection_key] = next(iter(datasets))
                active_id = st.selectbox("Active dataset", list(datasets),
                                         format_func=lambda d: datasets[d]["name"], key=selection_key)
                project["active"] = active_id
                active = datasets[active_id]
                name = st.text_input("Dataset name", active["name"], key=f"{prefix}_name_{active_id}").strip()
                if name:
                    active["name"] = name
                # Color values are generated internally, not supplied as HTML by users.
                st.markdown(f'<span style="display:inline-block;background:{active["color"]};width:14px;height:14px;border-radius:50%;vertical-align:middle"></span> Active marker color', unsafe_allow_html=True)
                undo_col, delete_col = st.columns(2)
                if undo_col.button("Undo last point", disabled=not active["points"], key=f"{prefix}_undo"):
                    active["points"].pop()
                    project["revision"] += 1
                    st.rerun()
                if delete_col.button("Delete dataset", key=f"{prefix}_delete"):
                    del datasets[active_id]
                    project["active"] = next(iter(datasets), None)
                    project["revision"] += 1
                    st.rerun()
                st.caption(f"{len(active['points'])} points in this dataset. Click the graph to add points.")
            else:
                project["active"] = None
                st.info("Add a dataset to continue.")

        if datasets:
            st.markdown("**All datasets**")
            for d in datasets.values():
                swatch, legend, count = st.columns([1, 5, 2])
                swatch.markdown(f'<span style="display:inline-block;background:{d["color"]};width:14px;height:14px;border-radius:50%"></span>', unsafe_allow_html=True)
                legend.text(d["name"])
                count.write(f"{len(d['points'])} pts")
            total = sum(len(d["points"]) for d in datasets.values())
            if cal is not None and total:
                st.markdown("**Editable data table**")
                st.caption("Edit any existing X or Y cell to move its marker. Empty cells pad shorter datasets; use graph clicks to add points.")
                # Unique internal column keys prevent conflicts if names or axis labels match.
                columns, config = {}, {}
                count = max(len(d["points"]) for d in datasets.values())
                for dataset_id, d in datasets.items():
                    for axis, label in enumerate((x_label, y_label)):
                        column = f"d{dataset_id}_{axis}"
                        columns[column] = [p[axis] for p in d["points"]] + [np.nan] * (count - len(d["points"]))
                        config[column] = st.column_config.NumberColumn(
                            f"{d['name']} · {'X' if axis == 0 else 'Y'}: {label}", format="%.10g")
                frame = pd.DataFrame(columns, dtype=float)
                edited = st.data_editor(frame, hide_index=True, num_rows="fixed", column_config=config,
                                        key=f"{prefix}_editor_{project['revision']}")
                if not edited.equals(frame):
                    try:
                        revisions = {}
                        for dataset_id, d in datasets.items():
                            pair = edited[[f"d{dataset_id}_0", f"d{dataset_id}_1"]]
                            n = len(d["points"])
                            if not pair.iloc[n:].isna().all().all():
                                raise ValueError("Use graph clicks to add points to empty rows.")
                            revisions[dataset_id] = [tuple(map(float, row)) for row in pair.iloc[:n].to_numpy()]
                            for point in revisions[dataset_id]:
                                data_to_pixel(point, cal)  # Reject invalid or nonpositive log values.
                    except (ValueError, TypeError, OverflowError) as error:
                        st.warning(f"Edit not applied: {error} The graph and CSV retain the last valid values.")
                        if st.button("Discard invalid table edits", key=f"{prefix}_discard"):
                            project["revision"] += 1
                            st.rerun()
                    else:
                        for dataset_id, points in revisions.items():
                            datasets[dataset_id]["points"] = points
                        project["revision"] += 1
                        st.rerun()
            st.download_button("Download CSV", data=make_csv(datasets, x_label, y_label),
                               file_name="digitized_data.csv", mime="text/csv", disabled=total == 0,
                               key=f"{prefix}_download")
            with st.expander("CSV file preview", expanded=False):
                st.code(make_csv(datasets, x_label, y_label), language="text")
                st.caption("First row: dataset names. Second row: axis labels. Each dataset occupies two columns.")

    with graph_col:
        st.subheader("Graph workspace")
        if cal is None:
            instructions = ["Click O: the shared reference corner (x₀, y₀).",
                            "Click X: a known point along the x-axis (x₁, y₀).",
                            "Click Y: a known point along the y-axis (x₀, y₁).",
                            "Check your reference values, then click Calibrate axes in the sidebar."]
            st.info(instructions[len(project["refs"])])
        elif project["active"] is not None:
            st.success(f"Click points on the graph for {datasets[project['active']]['name']}.")
        else:
            st.info("Add a dataset before clicking graph points.")
        crop = zoom_box(image.size, zoom, pan_x, pan_y)
        view = draw_view(image, crop, project["refs"], cal, datasets)
        st.caption(f"{image.width} × {image.height} source pixels · {zoom:.1f}× zoom")
        event = streamlit_image_coordinates(view, width="content", cursor="crosshair",
                    key=f"{prefix}_click_{project['click_generation']}")
        if event is not None:
            # The component returns its previous click during widget reruns. A timestamp
            # and position identify a fresh click so changing a control cannot add points.
            token = (event.get("unix_time"), event.get("x"), event.get("y"))
            if token != project["last_click"]:
                project["last_click"] = token
                try:
                    pixel = click_to_pixel(event, crop)
                    if cal is None:
                        if len(project["refs"]) < 3:
                            project["refs"].append(pixel)
                            st.rerun()
                    elif project["active"] in datasets:
                        point = pixel_to_data(pixel, cal)
                        datasets[project["active"]]["points"].append(point)
                        project["revision"] += 1
                        st.rerun()
                except (ValueError, KeyError, np.linalg.LinAlgError) as error:
                    st.warning(f"Point could not be added: {error}")
        st.caption("O, X and Y are calibration markers. Colored circles are extracted dataset points.")

    with st.expander("How does the digitizer work?"):
        st.markdown("""
- Three clicked reference points define two image-space axis vectors. Solving a 2 × 2 linear system gives a clicked point's position relative to those axes, even on a rotated scan.
- Linear axes interpolate the actual reference values. Logarithmic axes interpolate their base-10 logarithms, then convert back.
- Zoom changes only the displayed crop. All calculations use original image coordinates.
- Editing a table cell applies the inverse transformation to redraw the marker. CSV files contain two header rows and two columns per dataset.

The digitizer assumes straight axes with linear or logarithmic scales. Perspective distortion, curved axes and broken scales are not automatically corrected. Data is stored only for the current browser session; download the CSV before leaving.
""")


if __name__ == "__main__":
    main()

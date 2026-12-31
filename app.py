
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path

from src.roadguard_inference import (
    RoadGuardDetector,
    draw_detections
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RoadGuard | VRU Detection",
    page_icon="🚦",
    layout="wide"
)



# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR / "config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

MODEL_PATHS = {
    int(size): BASE_DIR / relative_path
    for size, relative_path
    in CONFIG["model"]["models"].items()
}

CLASS_CONF = {
    0: float(
        CONFIG["inference"]["confidence_thresholds"]["pedestrian"]
    ),
    1: float(
        CONFIG["inference"]["confidence_thresholds"]["rider"]
    )
}

NMS_IOU = float(CONFIG["inference"]["iou_threshold"])


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_detector(imgsz):

    model_path = MODEL_PATHS[imgsz]

    if not model_path.exists():
        raise FileNotFoundError(f"Model missing: {model_path}")

    return RoadGuardDetector(
        model_path=model_path,
        imgsz=imgsz,
        class_conf=CLASS_CONF,
        iou=NMS_IOU
    )

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("RoadGuard")
st.subheader("Reliable Vulnerable Road User Detection")

st.markdown(
    """
    An experimental computer vision system for detecting
    **pedestrians and riders** in road scenes.

    Compare two model input resolutions using the same uploaded image.
    """
)

st.divider()



# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Detection Settings")

st.sidebar.markdown("**Class-specific confidence thresholds**")

st.sidebar.metric(
    "Pedestrian",
    f"{CLASS_CONF[0]:.2f}"
)

st.sidebar.metric(
    "Rider",
    f"{CLASS_CONF[1]:.2f}"
)

st.sidebar.metric(
    "NMS IoU",
    f"{NMS_IOU:.2f}"
)

st.sidebar.divider()

st.sidebar.markdown("**Model Information**")
st.sidebar.write(
    f"Architecture: {CONFIG['model']['architecture']}"
)
st.sidebar.write(
    f"Format: {CONFIG['model']['format']}"
)
st.sidebar.write("Classes: Pedestrian, Rider")
st.sidebar.write(
    f"Execution: {CONFIG['inference']['execution_provider']}"
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.header("Upload Road Scene")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# IMAGE PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    image = cv2.imdecode(
        np.frombuffer(file_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Unable to decode image.")
        st.stop()

    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    st.subheader("Input Image")

    st.image(
        original_rgb,
        use_container_width=True
    )

    st.write(
        f"Image dimensions: {image.shape[1]} × {image.shape[0]}"
    )

    # --------------------------------------------------
    # RUN BOTH MODELS
    # --------------------------------------------------

    if st.button("Compare 640 vs 960", type="primary"):

        missing = [
            str(path)
            for path in MODEL_PATHS.values()
            if not path.exists()
        ]

        if missing:
            st.error("Missing model files: " + ", ".join(missing))
            st.stop()

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded_file.name).suffix,
                delete=False
            ) as temp_file:

                temp_file.write(file_bytes)
                temp_path = temp_file.name

            results = {}

            
            with st.spinner("Benchmarking both RoadGuard models..."):

                for resolution in [640, 960]:

                    detector = load_detector(resolution)
                    # Warm-up: exclude this run from benchmark
                    detector.predict(temp_path)

                    timings = []
                    detections = None
                    result_image = None

                    # Five measured runs
                    for _ in range(5):

                        result_image, detections, timing = detector.predict(
                            temp_path
                        )

                        timings.append(timing)

                    # Median timing for stable comparison
                    timing_summary = {}

                    for key in [
                        "preprocess_ms",
                        "inference_ms",
                        "postprocess_ms",
                        "total_ms"
                    ]:

                        values = [t[key] for t in timings]

                        timing_summary[key] = float(
                            np.median(values)
                        )

                    annotated = draw_detections(
                        result_image,
                        detections
                    )

                    results[resolution] = {
                        "detections": detections,
                        "timing": timing_summary,
                        "annotated": cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        )
                    }

            # --------------------------------------------------
            # RAW RIDER PREDICTION DIAGNOSTICS
            # --------------------------------------------------

            st.divider()
            st.header("Raw Prediction Diagnostics")

            st.caption(
                "Examines candidate class scores before confidence "
                "filtering and NMS."
            )

            debug_rows = []

            for resolution in [640, 960]:

                detector = load_detector(resolution)

                tensor, metadata = detector.preprocess(image)

                raw_output = detector.session.run(
                    None,
                    {detector.input_name: tensor}
                )[0]

                predictions = raw_output[0].T

                pedestrian_scores = predictions[:, 4]
                rider_scores = predictions[:, 5]

                top_idx = np.argsort(
                    rider_scores
                )[-5:][::-1]

                debug_rows.append({
                    "Resolution": resolution,
                    "Maximum rider score": round(
                        float(rider_scores.max()), 5
                    ),
                    "Rider candidates >= 0.01": int(
                        np.sum(rider_scores >= 0.01)
                    ),
                    "Rider candidates >= 0.05": int(
                        np.sum(rider_scores >= 0.05)
                    ),
                    "Rider candidates >= 0.10": int(
                        np.sum(rider_scores >= 0.10)
                    ),
                    "Rider candidates >= 0.25": int(
                        np.sum(rider_scores >= 0.25)
                    ),
                    "Top candidate pedestrian score": round(
                        float(pedestrian_scores[top_idx[0]]), 5
                    )
                })

            st.dataframe(
                pd.DataFrame(debug_rows),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Top Five Rider Candidates")

            for resolution in [640, 960]:

                detector = load_detector(resolution)

                tensor, _ = detector.preprocess(image)

                raw_output = detector.session.run(
                    None,
                    {detector.input_name: tensor}
                )[0]

                predictions = raw_output[0].T

                rider_scores = predictions[:, 5]
                pedestrian_scores = predictions[:, 4]

                top_idx = np.argsort(
                    rider_scores
                )[-5:][::-1]

                candidate_rows = []

                for idx in top_idx:

                    candidate_rows.append({
                        "Candidate": int(idx),
                        "Rider score": round(
                            float(rider_scores[idx]), 5
                        ),
                        "Pedestrian score": round(
                            float(pedestrian_scores[idx]), 5
                        )
                    })

                with st.expander(
                    f"{resolution} × {resolution} raw candidates"
                ):

                    st.dataframe(
                        pd.DataFrame(candidate_rows),
                        hide_index=True,
                        use_container_width=True
                    )

            # --------------------------------------------------
            # SIDE-BY-SIDE RESULTS
            # --------------------------------------------------

            st.divider()
            st.header("Resolution Comparison")

            col640, col960 = st.columns(2)

            with col640:

                st.subheader("640 × 640")

                st.image(
                    results[640]["annotated"],
                    use_container_width=True
                )

            with col960:

                st.subheader("960 × 960")

                st.image(
                    results[960]["annotated"],
                    use_container_width=True
                )

            # --------------------------------------------------
            # DETECTION COUNTS
            # --------------------------------------------------

            st.divider()
            st.header("Detection Statistics")

            def get_counts(detections):

                pedestrian = sum(
                    d["class_name"] == "pedestrian"
                    for d in detections
                )

                rider = sum(
                    d["class_name"] == "rider"
                    for d in detections
                )

                return pedestrian, rider

            p640, r640 = get_counts(
                results[640]["detections"]
            )

            p960, r960 = get_counts(
                results[960]["detections"]
            )

            comparison = pd.DataFrame({
                "Metric": [
                    "Total detections",
                    "Pedestrians",
                    "Riders",
                    "Total latency (ms)"
                ],
                "640": [
                    len(results[640]["detections"]),
                    p640,
                    r640,
                    round(results[640]["timing"]["total_ms"], 2)
                ],
                "960": [
                    len(results[960]["detections"]),
                    p960,
                    r960,
                    round(results[960]["timing"]["total_ms"], 2)
                ]
            })

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # LATENCY COMPARISON
            # --------------------------------------------------

            st.header("Inference Performance")

            latency640 = results[640]["timing"]["total_ms"]
            latency960 = results[960]["timing"]["total_ms"]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "640 Latency",
                f"{latency640:.2f} ms"
            )

            col2.metric(
                "960 Latency",
                f"{latency960:.2f} ms"
            )

            if latency640 > 0:
                ratio = latency960 / latency640

                col3.metric(
                    "960 / 640 Latency",
                    f"{ratio:.2f}×",
                    delta=f"{(ratio - 1) * 100:.1f}% slower",
                    delta_color="inverse"
                )

            # --------------------------------------------------
            # TIMING BREAKDOWN
            # --------------------------------------------------

            st.subheader("Timing Breakdown")

            timing_rows = []

            for resolution in [640, 960]:

                timing = results[resolution]["timing"]

                timing_rows.append({
                    "Resolution": resolution,
                    "Preprocessing (ms)": round(
                        timing["preprocess_ms"], 2
                    ),
                    "Model inference (ms)": round(
                        timing["inference_ms"], 2
                    ),
                    "Postprocessing (ms)": round(
                        timing["postprocess_ms"], 2
                    ),
                    "Total (ms)": round(
                        timing["total_ms"], 2
                    )
                })

            st.dataframe(
                pd.DataFrame(timing_rows),
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # DETECTION DETAILS
            # --------------------------------------------------

            st.divider()
            st.header("Detection Details")

            all_records = []

            for resolution in [640, 960]:

                for detection in results[resolution]["detections"]:

                    x1, y1, x2, y2 = detection["bbox"]

                    all_records.append({
                        "Resolution": resolution,
                        "Class": detection["class_name"].title(),
                        "Confidence (%)": round(
                            detection["confidence"] * 100, 2
                        ),
                        "X1": round(x1, 1),
                        "Y1": round(y1, 1),
                        "X2": round(x2, 1),
                        "Y2": round(y2, 1)
                    })

            if all_records:

                df = pd.DataFrame(all_records)

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Comparison CSV",
                    data=csv,
                    file_name="roadguard_comparison.csv",
                    mime="text/csv"
                )

            else:

                st.warning(
                    "Neither model detected objects at this threshold."
                )

        except Exception as error:

            st.error(f"Comparison failed: {error}")

        finally:

            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink()

else:

    st.info("Upload an image to begin.")

    st.markdown(
        """
        **Supported classes**

        - Pedestrian
        - Rider

        **Available resolutions**

        - 640 × 640
        - 960 × 960
        """
    )

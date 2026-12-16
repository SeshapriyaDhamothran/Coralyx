
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib

from PIL import Image


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Coralyx | Coral Reef Monitoring",
    page_icon="🪸",
    layout="wide"
)


# ============================================
# LOAD V3 MODEL
# ============================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "coralyx_v3_hybrid.keras",
        compile=False
    )


@st.cache_data
def load_labels():
    health_labels = np.load(
        "coralyx_v3_health_labels.npy"
    ).tolist()

    condition_labels = np.load(
        "coralyx_v3_condition_labels.npy"
    ).tolist()

    return health_labels, condition_labels


@st.cache_data
def load_thresholds():
    return np.load(
        "coralyx_v3_thresholds.npy",
        allow_pickle=True
    ).item()


model = load_model()

HEALTH_LABELS, CONDITION_LABELS = load_labels()

THRESHOLDS = load_thresholds()

if model.input_shape[1:] != (96, 96, 3):
    st.error("Unexpected V3 model input shape.")
    st.stop()

if model.output_names != ["condition_output", "health_output"]:
    st.error("Unexpected V3 model output structure.")
    st.stop()

if len(HEALTH_LABELS) != 3 or len(CONDITION_LABELS) != 4:
    st.error("Model labels do not match expected outputs.")
    st.stop()


# ============================================
# DISPLAY SETTINGS
# ============================================

HEALTH_ICONS = {
    "healthy": "🟢",
    "compromised": "🟡",
    "dead": "⚪"
}

CONDITION_ICONS = {
    "competition": "🌿",
    "disease": "🦠",
    "predation": "🐟",
    "physical_issues": "🔧"
}


def format_label(label):

    icon = HEALTH_ICONS.get(
        label,
        CONDITION_ICONS.get(label, "🪸")
    )

    return icon + " " + label.replace("_", " ").title()


ALL_LABELS = HEALTH_LABELS + CONDITION_LABELS


# ============================================
# IMAGE PREPROCESSING
# ============================================

def preprocess_image(image):

    image = image.convert("RGB")

    image_array = np.array(image)

    image_array = tf.image.resize(
        image_array,
        (96, 96)
    )

    image_array = tf.cast(
        image_array,
        tf.float32
    ) / 255.0

    return image_array.numpy()


# ============================================
# PATCH EXTRACTION
# ============================================

def get_positions(length, patch_size=512):

    if length <= patch_size:
        return [(length - patch_size) // 2]

    if length <= 640:
        return [(length - patch_size) // 2]

    step = 384

    positions = list(
        range(0, length - patch_size + 1, step)
    )

    last_position = length - patch_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def extract_patches(image):

    image = image.convert("RGB")

    width, height = image.size

    scale = max(
        512 / width,
        512 / height,
        1
    )

    if scale > 1:

        new_width = int(round(width * scale))
        new_height = int(round(height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

    width, height = image.size

    x_positions = get_positions(width)
    y_positions = get_positions(height)

    patches = []

    for y in y_positions:
        for x in x_positions:

            patch = image.crop((
                x,
                y,
                x + 512,
                y + 512
            ))

            patches.append(patch)

    return patches


# ============================================
# V3 PREDICTION
# ============================================

def predict_patches(patch_arrays):

    predictions = model.predict(
        patch_arrays,
        verbose=0
    )

    if isinstance(predictions, dict):

        condition_predictions = predictions["condition_output"]
        health_predictions = predictions["health_output"]

    else:

        condition_predictions, health_predictions = predictions

    condition_predictions = np.asarray(
        condition_predictions
    )

    health_predictions = np.asarray(
        health_predictions
    )

    # Health: mutually exclusive softmax classification.
    health_indices = np.argmax(
        health_predictions,
        axis=1
    )

    health_detections = np.zeros_like(
        health_predictions,
        dtype=int
    )

    health_detections[
        np.arange(len(health_indices)),
        health_indices
    ] = 1

    # Additional conditions: independent sigmoid predictions.
    condition_thresholds = np.array([
        THRESHOLDS[label]
        for label in CONDITION_LABELS
    ])

    condition_detections = (
        condition_predictions >= condition_thresholds
    ).astype(int)

    return (
        health_predictions,
        health_detections,
        condition_predictions,
        condition_detections
    )


# ============================================
# CUSTOM STYLING
# ============================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #062b3d,
        #07516b,
        #087e8b
    );
    color: white;
}

h1 {
    color: #66e6d2 !important;
    font-size: 3rem !important;
    font-weight: 800 !important;
}

h2, h3, h4 {
    color: #a8f0e6 !important;
}

p, label, .stMarkdown {
    color: #f0ffff;
}

.stButton > button {
    background-color: #06b6a4;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 0.6rem 1.5rem;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #ff6b6b;
    color: white;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.10);
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stDataFrame"] {
    background: rgba(255,255,255,0.06);
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================
# HEADER
# ============================================

st.title("🪸 Coralyx")

st.subheader("Coral Reef Health Monitoring")

st.markdown(
    "Explore coral reef health and additional conditions "
)

st.divider()


# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("🪸 Coralyx")

st.sidebar.markdown("### Coral Health Categories")

sidebar_descriptions = {
    "healthy": "Living coral showing healthy characteristics.",
    "compromised": "Coral showing signs of stress or deterioration.",
    "dead": "Coral classified as dead by the model.",
    "competition": "Competition between coral and other organisms.",
    "disease": "Coral showing possible signs of disease.",
    "predation": "Possible damage caused by coral predators.",
    "physical_issues": "Possible physical damage to coral."
}

for label in ALL_LABELS:

    st.sidebar.markdown(
        f"**{format_label(label)}**"
    )

    st.sidebar.caption(
        sidebar_descriptions[label]
    )

st.sidebar.divider()



# ============================================
# SESSION STATE
# ============================================

if "coralyx_analysis_results" not in st.session_state:
    st.session_state.coralyx_analysis_results = None


# ============================================
# IMAGE UPLOAD
# ============================================

st.subheader("📤 Upload Coral Image")

uploaded_file = st.file_uploader(
    "Choose an underwater coral image",
    type=["jpg", "jpeg", "png"],
    key="coralyx_uploader"
)


if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image_key = hashlib.sha256(
        image_bytes
    ).hexdigest()

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    saved_results = st.session_state.coralyx_analysis_results

    if (
        saved_results is not None
        and saved_results["image_key"] != image_key
    ):
        st.session_state.coralyx_analysis_results = None

    col1, col2 = st.columns([1, 1])

    with col1:

        st.image(
            image,
            caption="Uploaded Coral Reef Image",
            use_container_width=True
        )

    with col2:

        st.markdown("### Ready for analysis?")

        st.write(
            "Coralyx will examine different regions "
            "of your uploaded coral image."
        )

        st.write(
            f"**Health categories:** {len(HEALTH_LABELS)}"
        )

        st.write(
            f"**Additional conditions:** {len(CONDITION_LABELS)}"
        )

        analyze = st.button(
            "🔍 Analyze Coral Health",
            use_container_width=True,
            key="coralyx_analyze_button"
        )


    # ========================================
    # RUN CNN ONLY WHEN BUTTON IS CLICKED
    # ========================================

    if analyze:

        with st.spinner("Analysing coral image..."):

            patches = extract_patches(image)

            patch_arrays = np.array(
                [
                    preprocess_image(patch)
                    for patch in patches
                ],
                dtype="float32"
            )

            (
                health_predictions,
                health_detections,
                condition_predictions,
                condition_detections
            ) = predict_patches(patch_arrays)

            # Combine both outputs for reporting.
            all_predictions = np.concatenate(
                [
                    health_predictions,
                    condition_predictions
                ],
                axis=1
            )

            all_detections = np.concatenate(
                [
                    health_detections,
                    condition_detections
                ],
                axis=1
            )

            all_thresholds = np.array([
                np.nan,
                np.nan,
                np.nan,
                *[
                    THRESHOLDS[label]
                    for label in CONDITION_LABELS
                ]
            ])

            all_counts = np.sum(
                all_detections,
                axis=0
            )

            all_percentages = (
                all_counts / len(patches)
            ) * 100

            mean_scores = np.mean(
                all_predictions,
                axis=0
            )

            st.session_state.coralyx_analysis_results = {
                "image_key": image_key,
                "patches": patches,
                "health_predictions": health_predictions,
                "health_detections": health_detections,
                "condition_predictions": condition_predictions,
                "condition_detections": condition_detections,
                "all_predictions": all_predictions,
                "all_detections": all_detections,
                "all_counts": all_counts,
                "all_percentages": all_percentages,
                "mean_scores": mean_scores,
                "all_thresholds": all_thresholds
            }


    # ========================================
    # DISPLAY SAVED RESULTS
    # ========================================

    saved_results = st.session_state.coralyx_analysis_results

    if (
        saved_results is not None
        and saved_results["image_key"] == image_key
    ):

        patches = saved_results["patches"]

        health_predictions = saved_results["health_predictions"]
        health_detections = saved_results["health_detections"]

        condition_predictions = saved_results["condition_predictions"]
        condition_detections = saved_results["condition_detections"]

        all_predictions = saved_results["all_predictions"]
        all_detections = saved_results["all_detections"]

        all_counts = saved_results["all_counts"]
        all_percentages = saved_results["all_percentages"]
        mean_scores = saved_results["mean_scores"]

        all_thresholds = saved_results["all_thresholds"]


        # ====================================
        # ANALYSIS SUMMARY
        # ====================================

        st.divider()

        st.subheader("🩺 Coral Health Analysis")

        total_patches = len(patches)

        health_winner = np.argmax(
            np.mean(health_predictions, axis=0)
        )

        dominant_health = HEALTH_LABELS[health_winner]

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Patches Analysed",
                total_patches
            )

        with col2:

            st.metric(
                "Health Classification",
                dominant_health.replace(
                    "_", " "
                ).title()
            )

        with col3:

            detected_conditions = int(
                np.sum(all_counts[3:])
            )

            st.metric(
                "Additional Detections",
                detected_conditions
            )


        # ====================================
        # CONDITION SUMMARY
        # ====================================

        st.markdown("### 📊 Coral Condition Summary")

        summary_results = []

        for i, label in enumerate(ALL_LABELS):

            count = int(all_counts[i])

            if i < 3:

                status = (
                    "Dominant Health Category"
                    if i == health_winner
                    else "Alternative Health Category"
                )

                threshold_display = "Softmax"

            else:

                status = (
                    "Detected"
                    if count > 0
                    else "Not Detected"
                )

                threshold_display = (
                    f"{all_thresholds[i] * 100:.1f}%"
                )

            summary_results.append({

                "Category": format_label(label),

                "Patches": count,

                "Detection (%)": round(
                    float(all_percentages[i]), 1
                ),

                "Mean Model Score (%)": round(
                    float(mean_scores[i] * 100), 2
                ),

                "Threshold": threshold_display,

                "Status": status

            })

        st.dataframe(
            pd.DataFrame(summary_results),
            use_container_width=True,
            hide_index=True
        )


        # ====================================
        # DEAD VERIFICATION
        # ====================================

        dead_index = HEALTH_LABELS.index("dead")

        dead_count = int(
            np.sum(health_detections[:, dead_index])
        )

        if dead_count > 0:

            st.warning(
                f"Possible dead coral classification in "
                f"{dead_count} of {total_patches} patches. "
                "Visual verification is recommended."
            )


        # ====================================
        # CONDITION-WISE PATCH GALLERY
        # ====================================

        st.divider()

        st.markdown("### 🔬 Explore Analysed Image Patches")

        dropdown_options = ["All Patches"] + [
            format_label(label)
            for label in ALL_LABELS
        ]

        selected_condition = st.selectbox(
            "Select a coral category to view its patches",
            dropdown_options,
            key="coralyx_condition_filter"
        )

        if selected_condition == "All Patches":

            selected_indices = list(
                range(total_patches)
            )

            selected_label = None

        else:

            selected_label = next(
                label for label in ALL_LABELS
                if format_label(label) == selected_condition
            )

            selected_class_index = ALL_LABELS.index(
                selected_label
            )

            selected_indices = [
                patch_index
                for patch_index in range(total_patches)
                if all_detections[
                    patch_index,
                    selected_class_index
                ] == 1
            ]

        st.markdown(
            f"**{len(selected_indices)} patches displayed**"
        )

        if not selected_indices:

            st.info(
                f"No patches identified for {selected_condition}."
            )

        else:

            gallery_columns = st.columns(3)

            for position, patch_index in enumerate(selected_indices):

                with gallery_columns[position % 3]:

                    with st.container(border=True):

                        st.image(
                            patches[patch_index],
                            use_container_width=True
                        )

                        st.markdown(
                            f"**Patch {patch_index + 1}**"
                        )

                        detected_labels = [
                            format_label(ALL_LABELS[i])
                            for i in range(len(ALL_LABELS))
                            if all_detections[
                                patch_index, i
                            ] == 1
                        ]

                        if detected_labels:

                            st.caption(
                                ", ".join(detected_labels)
                            )

                        else:

                            st.caption(
                                "No additional condition detected"
                            )


        # ====================================
        # INDIVIDUAL PATCH DETAILS
        # ====================================

        st.divider()

        st.markdown("### 🔍 Individual Patch Details")

        patch_choices = [
            f"Patch {i + 1}"
            for i in range(total_patches)
        ]

        selected_patch_name = st.selectbox(
            "Choose a patch to inspect",
            patch_choices,
            key="coralyx_patch_selector"
        )

        selected_patch_index = int(
            selected_patch_name.split(" ")[1]
        ) - 1

        col1, col2 = st.columns([1, 1])

        with col1:

            st.image(
                patches[selected_patch_index],
                caption=selected_patch_name,
                use_container_width=True
            )

        with col2:

            st.markdown("#### Health Classification")

            health_score_results = []

            for i, label in enumerate(HEALTH_LABELS):

                detected = (
                    health_detections[
                        selected_patch_index, i
                    ] == 1
                )

                health_score_results.append({

                    "Health": format_label(label),

                    "Probability (%)": round(
                        float(
                            health_predictions[
                                selected_patch_index, i
                            ] * 100
                        ),
                        2
                    ),

                    "Status": (
                        "Predicted"
                        if detected
                        else "Not Predicted"
                    )

                })

            st.dataframe(
                pd.DataFrame(health_score_results),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("#### Additional Conditions")

            condition_score_results = []

            for i, label in enumerate(CONDITION_LABELS):

                detected = (
                    condition_detections[
                        selected_patch_index, i
                    ] == 1
                )

                condition_score_results.append({

                    "Condition": format_label(label),

                    "Probability (%)": round(
                        float(
                            condition_predictions[
                                selected_patch_index, i
                            ] * 100
                        ),
                        2
                    ),

                    "Threshold (%)": round(
                        float(THRESHOLDS[label] * 100),
                        2
                    ),

                    "Status": (
                        "Detected"
                        if detected
                        else "Not Detected"
                    )

                })

            st.dataframe(
                pd.DataFrame(condition_score_results),
                use_container_width=True,
                hide_index=True
            )


# ============================================
# FOOTER
# ============================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#a8f0e6;">
    <h3>🪸 Coralyx</h3>
    Coral Reef Health Monitoring System
</div>
""", unsafe_allow_html=True)

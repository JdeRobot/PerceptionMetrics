"""Computational cost component for Image Detection in Streamlit GUI."""

import pandas as pd
import streamlit as st

from gui.tasks.utils import render_cost_metrics


def render_image_detection_computational_cost() -> None:
    """Render the computational cost tab for Image Detection models.

    Allows users to configure input image dimensions, inference runs,
    trigger latency and memory estimation, and download results as CSV.
    """
    st.header("Computational Cost Analysis")
    st.markdown(
        "Analyze the computational cost (parameters, model size, inference latency) "
        "of the loaded Image Detection model."
    )

    if (
        not st.session_state.get("detection_model_loaded", False)
        or st.session_state.get("detection_model") is None
    ):
        st.warning(
            "⚠️ Load an image detection model from the sidebar to analyze its computational cost."
        )
        return

    st.success("Model is loaded and ready for computational cost analysis.")

    col1, col2 = st.columns(2)
    with col1:
        img_height = st.number_input(
            "Input Height",
            min_value=32,
            value=640,
            step=32,
            key="id_cost_height",
            help="Height of the dummy input image in pixels.",
        )
        img_width = st.number_input(
            "Input Width",
            min_value=32,
            value=640,
            step=32,
            key="id_cost_width",
            help="Width of the dummy input image in pixels.",
        )
    with col2:
        runs = st.number_input(
            "Inference Runs",
            min_value=1,
            value=30,
            step=5,
            key="id_cost_runs",
            help="Number of inference iterations to average over.",
        )
        warm_up_runs = st.number_input(
            "Warm-up Runs",
            min_value=0,
            value=5,
            step=1,
            key="id_cost_warm_up_runs",
            help="Number of warm-up iterations prior to timing.",
        )

    if st.button(
        "Calculate Computational Cost",
        type="primary",
        key="id_cost_calc_btn",
    ):
        with st.spinner("Calculating computational cost..."):
            try:
                cost_df = st.session_state.detection_model.get_computational_cost(
                    image_size=(int(img_height), int(img_width)),
                    runs=int(runs),
                    warm_up_runs=int(warm_up_runs),
                )
                st.session_state.id_cost_results = cost_df
            except Exception as e:
                st.error(f"Error calculating computational cost: {e}")

    results_df = st.session_state.get("id_cost_results")
    if (
        results_df is not None
        and isinstance(results_df, pd.DataFrame)
        and not results_df.empty
    ):
        render_cost_metrics(results_df, download_key="id_cost_download_btn")

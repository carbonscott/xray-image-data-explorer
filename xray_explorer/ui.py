#!/usr/bin/env python3
"""
X-ray Diffraction Data Explorer - Streamlit UI

A minimal web interface for exploring X-ray diffraction datasets
with SQL queries, filters, and image preview.

Usage:
    streamlit run app.py
"""

import os
import streamlit as st
from xray_explorer.dataset import XRayDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Page configuration
st.set_page_config(
    layout="wide",
    page_title="X-ray Data Explorer",
    page_icon="🔬",
    initial_sidebar_state="collapsed"
)

# Query templates
QUERY_TEMPLATES = {
    "Custom Query": "",
    "High Quality Samples": """SELECT sample_id, identifier, num_good_peaks, num_bad_peaks, lattice_type
FROM samples
WHERE num_good_peaks > 50 AND num_bad_peaks < 100
ORDER BY num_good_peaks DESC
LIMIT 20""",
    "Tetragonal Crystals": """SELECT sample_id, identifier, num_good_peaks, lattice_type, centering
FROM samples
WHERE lattice_type = 'tetragonal' AND has_crystal = true
LIMIT 20""",
    "Peak Statistics by Experiment": """SELECT
    experiment,
    COUNT(*) as num_samples,
    AVG(num_good_peaks) as avg_good_peaks,
    AVG(num_bad_peaks) as avg_bad_peaks,
    SUM(has_crystal) as samples_with_crystal
FROM samples
GROUP BY experiment
ORDER BY num_samples DESC""",
    "Top 50 by Good Peaks": """SELECT sample_id, identifier, num_good_peaks, num_bad_peaks, experiment
FROM samples
ORDER BY num_good_peaks DESC
LIMIT 50""",
    "Training Subset Selection": """SELECT sample_id, identifier, num_good_peaks, num_bad_peaks
FROM samples
WHERE has_crystal = true
  AND num_good_peaks > 20
  AND num_bad_peaks < 300
ORDER BY num_good_peaks DESC"""
}


@st.cache_resource
def load_dataset():
    """Load dataset (cached).

    Reads paths from environment variables set by xray-ui CLI:
    - XRAY_EXPLORER_METADATA: Path to metadata Parquet file
    - XRAY_EXPLORER_ZARR_ROOT: Root directory containing ZARR files
    """
    # Read paths from environment variables (set by CLI) or use defaults
    metadata_path = Path(os.environ.get('XRAY_EXPLORER_METADATA', 'metadata/samples.parquet'))
    zarr_root = os.environ.get('XRAY_EXPLORER_ZARR_ROOT', '..')

    if not metadata_path.exists():
        st.error(
            f"Metadata file not found: `{metadata_path}`\n\n"
            f"To create it, run:\n\n"
            f"```bash\n"
            f"xray-index --zarr-root /path/to/zarr --output {metadata_path}\n"
            f"```"
        )
        st.stop()

    return XRayDataset(str(metadata_path), zarr_root=zarr_root)


def format_number(n):
    """Format large numbers with commas."""
    return f"{n:,}" if isinstance(n, (int, float)) else n


# Initialize dataset
dataset = load_dataset()

# Header
st.title("🔬 X-ray Diffraction Data Explorer")
st.markdown("*Explore and query X-ray diffraction datasets with SQL*")

# Statistics dashboard
stats = dataset.stats()
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Samples", format_number(stats['total_samples']))
with col2:
    st.metric("Experiments", stats['experiments'])
with col3:
    st.metric("Runs", stats['runs'])
with col4:
    st.metric("With Crystal", format_number(stats['samples_with_crystal']))
with col5:
    st.metric("Avg Good Peaks", f"{stats['peak_stats']['avg_good_peaks_per_image']:.1f}")

st.divider()

# Main layout: Data panel + SQL panel
data_col, sql_col = st.columns([2, 1])

# ===== LEFT PANEL: Data Table =====
with data_col:
    st.subheader("📊 Data Table")

    # Quick filters
    with st.expander("🔍 Quick Filters", expanded=True):
        filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

        with filter_col1:
            min_good_peaks = st.number_input("Min Good Peaks", 0, 500, 0, step=5)
        with filter_col2:
            max_bad_peaks = st.number_input("Max Bad Peaks", 0, 2000, 2000, step=50)
        with filter_col3:
            filter_crystal = st.selectbox("Crystal Status", ["All", "Has Crystal", "No Crystal"])
        with filter_col4:
            lattice_filter = st.selectbox("Lattice Type", ["All"] + sorted([lt for lt in stats.get('lattice_types', {}).keys() if lt]))

    # Build filter query
    filter_conditions = []
    if min_good_peaks > 0:
        filter_conditions.append(f"num_good_peaks >= {min_good_peaks}")
    if max_bad_peaks < 2000:
        filter_conditions.append(f"num_bad_peaks <= {max_bad_peaks}")
    if filter_crystal == "Has Crystal":
        filter_conditions.append("has_crystal = true")
    elif filter_crystal == "No Crystal":
        filter_conditions.append("has_crystal = false")
    if lattice_filter != "All":
        filter_conditions.append(f"lattice_type = '{lattice_filter}'")

    # Apply filters
    if filter_conditions:
        filter_query = " AND ".join(filter_conditions)
        filtered_data = dataset.query(filter_query)
    else:
        filtered_data = dataset.to_dataframe()

    # Sort options
    sort_col1, sort_col2 = st.columns([3, 1])
    with sort_col1:
        sort_by = st.selectbox("Sort by", ['sample_id', 'num_good_peaks', 'num_bad_peaks', 'total_peaks', 'identifier'], index=1)
    with sort_col2:
        sort_order = st.radio("Order", ["Descending", "Ascending"], horizontal=True)

    filtered_data = filtered_data.sort_values(sort_by, ascending=(sort_order == "Ascending"))

    st.info(f"Showing **{len(filtered_data):,}** samples")

    # Display columns selection
    display_cols = ['sample_id', 'identifier', 'experiment', 'num_good_peaks',
                    'num_bad_peaks', 'has_crystal', 'lattice_type', 'photon_energy_eV']
    available_cols = [col for col in display_cols if col in filtered_data.columns]

    # Data table with pagination
    page_size = st.select_slider("Rows per page", options=[10, 20, 50, 100], value=20)
    total_pages = (len(filtered_data) - 1) // page_size + 1 if len(filtered_data) > 0 else 1

    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, len(filtered_data))

    page_data = filtered_data.iloc[start_idx:end_idx]

    # Interactive dataframe with single-row selection
    event = st.dataframe(
        page_data[available_cols],
        use_container_width=True,
        height=400,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="data_table"
    )

    # Get selected row(s) from the event
    selected_rows = event.selection.rows if event.selection else []

    st.caption(f"Page {page} of {total_pages} • Showing rows {start_idx + 1}-{end_idx} of {len(filtered_data):,}")

    # Action buttons
    action_col1, action_col2 = st.columns(2)

    with action_col1:
        # Export CSV
        csv = filtered_data.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            f"filtered_data_{len(filtered_data)}_samples.csv",
            "text/csv",
            help="Download filtered data as CSV"
        )

    with action_col2:
        # Export sample IDs for training
        if st.button("📝 Export Sample IDs"):
            sample_ids = filtered_data['sample_id'].tolist()
            ids_text = '\n'.join(map(str, sample_ids))
            st.download_button(
                "Download Sample IDs",
                ids_text,
                "sample_ids.txt",
                "text/plain"
            )

    # Image preview section - only show if a row is selected
    if len(selected_rows) == 1:
        st.divider()
        st.subheader("🖼️ Image Preview")

        # Get selected row data
        selected_idx = selected_rows[0]
        sample_row = page_data.iloc[selected_idx]
        sample_id = sample_row['sample_id']

        # Display settings
        with st.expander("🎨 Display Settings", expanded=True):
            ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)

            with ctrl_col1:
                sigma_multiplier = st.slider(
                    "Sigma Multiplier",
                    min_value=1.0,
                    max_value=10.0,
                    value=4.0,
                    step=0.5,
                    help="Controls colorbar max: vmax = min + sigma × std"
                )
                colorbar_mode = st.radio(
                    "Colorbar Mode",
                    ["Automatic", "Manual"],
                    index=0,
                    horizontal=True,
                    help="Automatic uses mean, Manual allows custom values"
                )

            with ctrl_col2:
                colormap = st.selectbox(
                    "Colormap",
                    ["viridis", "gray", "hot", "inferno", "plasma", "cividis", "magma"],
                    index=0,
                    help="Color scheme for displaying images"
                )

            with ctrl_col3:
                show_labels = st.checkbox("Show Labels", value=False, help="Overlay label masks")

                if colorbar_mode == "Manual":
                    manual_min = st.number_input(
                        "Min Value",
                        value=0.0,
                        format="%.1f",
                        help="Minimum value for colorbar (vmin)"
                    )
                    manual_std = st.number_input(
                        "Std Value",
                        value=100.0,
                        format="%.1f",
                        help="Standard deviation for colorbar range"
                    )

        # Load and display single image
        with st.spinner(f"Loading image {sample_id} from ZARR..."):
            try:
                data = dataset.get_samples(
                    [sample_id],
                    load_images=True,
                    load_labels=show_labels,
                    load_metadata=False
                )

                if 'images' not in data or len(data['images']) == 0:
                    st.error("No images loaded. Check zarr_path in metadata.")
                    st.stop()

                # Get image (handle both array and list)
                if isinstance(data['images'], np.ndarray):
                    img = data['images'][0]
                else:
                    img = data['images'][0]

                # Create figure for single image
                fig, ax = plt.subplots(1, 1, figsize=(12, 10))

                # Colorbar normalization
                if colorbar_mode == "Automatic":
                    # Use calculated mean and std
                    center_value = np.mean(img)
                    std_value = np.std(img)
                    vmin = center_value
                    vmax = center_value + sigma_multiplier * std_value
                else:
                    # Use manual values
                    vmin = manual_min
                    vmax = manual_min + sigma_multiplier * manual_std

                # Display image
                im = ax.imshow(img, cmap=colormap, vmin=vmin, vmax=vmax)

                # Title with metadata
                title = f"Sample {sample_id} • {sample_row['identifier']}\n"
                title += f"Good Peaks: {sample_row['num_good_peaks']} | Bad Peaks: {sample_row['num_bad_peaks']} | "
                title += f"Size: {img.shape[0]}×{img.shape[1]}"
                ax.set_title(title, fontsize=11, pad=10)
                ax.axis('off')

                # Colorbar
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=9)

                # Optionally overlay labels
                if show_labels and 'labels' in data and data['labels'] is not None:
                    if isinstance(data['labels'], np.ndarray):
                        labels = data['labels'][0]
                    else:
                        labels = data['labels'][0]
                    ax.contour(labels, colors='red', alpha=0.6, linewidths=1.0)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                if colorbar_mode == "Automatic":
                    st.info(f"📊 Colorbar: vmin = mean ({vmin:.1f}), vmax = mean + {sigma_multiplier}×std ({vmax:.1f})")
                else:
                    st.info(f"📊 Colorbar: vmin = {vmin:.1f} (manual), vmax = {vmin:.1f} + {sigma_multiplier}×{manual_std:.1f} = {vmax:.1f}")

            except Exception as e:
                st.error(f"❌ Failed to load image: {str(e)}")
                st.info("💡 Tip: Ensure metadata index has absolute paths. Run rebuild if needed.")
                import traceback
                with st.expander("Debug Info"):
                    st.code(traceback.format_exc())

# ===== RIGHT PANEL: SQL Query =====
with sql_col:
    st.subheader("💻 SQL Query")

    # Template selector
    selected_template = st.selectbox(
        "Query Templates",
        list(QUERY_TEMPLATES.keys()),
        help="Select a pre-built query or write your own"
    )

    # SQL editor
    if selected_template == "Custom Query":
        default_sql = "SELECT * FROM samples LIMIT 20"
    else:
        default_sql = QUERY_TEMPLATES[selected_template]

    sql_query = st.text_area(
        "SQL Editor",
        value=default_sql,
        height=250,
        help="Write SQL query (read-only: SELECT, WHERE, GROUP BY, ORDER BY)"
    )

    # Run query button
    run_query = st.button("▶️ Run Query", type="primary", use_container_width=True)

    if run_query:
        with st.spinner("Executing query..."):
            try:
                # Validate query (basic security)
                sql_upper = sql_query.strip().upper()
                forbidden = ['INSERT', 'UPDATE', 'DELETE', 'DROP', 'ALTER', 'CREATE', 'TRUNCATE']
                if any(kw in sql_upper for kw in forbidden):
                    st.error("❌ Query contains forbidden operations. Only SELECT queries are allowed.")
                else:
                    # Execute query
                    results = dataset.query(sql_query)

                    st.success(f"✅ Query returned **{len(results):,}** rows")

                    # Display results
                    st.dataframe(results, use_container_width=True, height=300)

                    # Download results
                    csv = results.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results (CSV)",
                        csv,
                        "query_results.csv",
                        "text/csv",
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"❌ Query failed: {str(e)}")

    # Help section
    with st.expander("❓ SQL Query Help"):
        st.markdown("""
        **Available table:** `samples`

        **Common columns:**
        - `sample_id`, `identifier`, `experiment`, `run`
        - `num_good_peaks`, `num_bad_peaks`, `total_peaks`
        - `has_crystal`, `lattice_type`, `centering`
        - `photon_energy_eV`, `camera_length_m`
        - `zarr_file`, `zarr_path`, `zarr_index`

        **Example queries:**
        ```sql
        -- Filter by peaks
        SELECT * FROM samples
        WHERE num_good_peaks > 50
        LIMIT 20;

        -- Group by experiment
        SELECT experiment, COUNT(*) as count
        FROM samples
        GROUP BY experiment;

        -- Find specific crystal types
        SELECT * FROM samples
        WHERE lattice_type = 'tetragonal'
        AND has_crystal = true;
        ```
        """)

# Footer
st.divider()
st.caption("X-ray Diffraction Data Explorer • Built with Streamlit + DuckDB • Queries powered by XRayDataset API")

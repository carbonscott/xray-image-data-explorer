#!/usr/bin/env python3
"""CLI launcher for Streamlit UI."""
import sys
import os
import argparse
from pathlib import Path


def launch_ui():
    """Launch Streamlit UI with optional metadata and zarr-root paths.

    Examples:
        xray-ui
        xray-ui --metadata /path/to/metadata.parquet
        xray-ui --metadata /path/to/data.parquet --zarr-root /data/zarr
        xray-ui --metadata custom.parquet -- --server.port 8502
    """
    parser = argparse.ArgumentParser(
        description="Launch X-ray Data Explorer UI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  xray-ui
  xray-ui --metadata /path/to/metadata.parquet
  xray-ui --metadata /path/to/data.parquet --zarr-root /data/zarr
  xray-ui --metadata custom.parquet -- --server.port 8502
        """
    )
    parser.add_argument(
        '--metadata',
        default='metadata/samples.parquet',
        help='Path to metadata Parquet file (default: metadata/samples.parquet)'
    )
    parser.add_argument(
        '--zarr-root',
        default='..',
        help='Root directory containing ZARR files (default: ..)'
    )

    # Parse known args, pass rest to streamlit
    args, streamlit_args = parser.parse_known_args()

    # Set environment variables for ui.py to read
    os.environ['XRAY_EXPLORER_METADATA'] = args.metadata
    os.environ['XRAY_EXPLORER_ZARR_ROOT'] = args.zarr_root

    # Get path to ui.py in the same package
    ui_path = Path(__file__).parent / "ui.py"

    # Launch streamlit with ui.py and pass through remaining arguments
    os.execvp("streamlit", ["streamlit", "run", str(ui_path)] + streamlit_args)


if __name__ == "__main__":
    launch_ui()

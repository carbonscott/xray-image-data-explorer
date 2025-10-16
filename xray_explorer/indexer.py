#!/usr/bin/env python3
"""
Build searchable metadata index from ZARR files.

This script scans all ZARR files, extracts per-image metadata,
and creates a Parquet file for fast SQL queries via DuckDB.

Usage:
    python build_index.py --zarr-root /path/to/zarr/files --output metadata.parquet
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Any

import zarr
import pandas as pd
from joblib import Parallel, delayed


def extract_metadata_from_zarr(zarr_path: str) -> List[Dict[str, Any]]:
    """Extract metadata from a single ZARR file.

    Args:
        zarr_path: Path to ZARR directory

    Returns:
        List of metadata dictionaries, one per image
    """
    try:
        z = zarr.open(zarr_path, 'r')

        if 'metadata' not in z or 'images' not in z:
            return []

        num_images = z['images'].shape[0]
        zarr_filename = os.path.basename(zarr_path)

        records = []
        for idx in range(num_images):
            # Load metadata
            meta = z['metadata'][idx]
            if isinstance(meta, bytes):
                meta = json.loads(meta.decode())
            elif isinstance(meta, str):
                meta = json.loads(meta)

            # Extract queryable fields
            record = {
                # Location information
                'zarr_file': zarr_filename,
                'zarr_path': os.path.abspath(zarr_path),  # Store absolute path for robustness
                'zarr_index': idx,
                'identifier': meta.get('identifier', ''),

                # Peak counts
                'num_good_peaks': len(meta.get('good_peaks', [])),
                'num_bad_peaks': len(meta.get('bad_peaks', [])),
                'total_peaks': len(meta.get('good_peaks', [])) + len(meta.get('bad_peaks', [])),

                # Crystal information
                'has_crystal': bool(meta.get('crystals', [])),
                'lattice_type': meta['crystals'][0].get('lattice_type', None) if meta.get('crystals') else None,
                'centering': meta['crystals'][0].get('centering', None) if meta.get('crystals') else None,
                'unique_axis': meta['crystals'][0].get('unique_axis', None) if meta.get('crystals') else None,

                # Detector parameters
                'photon_energy_eV': float(meta.get('detector', {}).get('photon_energy_eV', 0)),
                'camera_length_m': float(meta.get('detector', {}).get('average_camera_length', '0').split()[0]),

                # Experiment info (parsed from identifier)
                'experiment': meta.get('identifier', '').split('_')[0] if meta.get('identifier') else '',
                'run': meta.get('identifier', '').split('_')[1] if '_' in meta.get('identifier', '') else '',

                # Pixel map reference
                'pixel_map': meta.get('pixel_map', ''),
            }

            records.append(record)

        return records

    except Exception as e:
        print(f"Error processing {zarr_path}: {e}")
        return []


def build_index(zarr_root: str, output_path: str, pattern: str = "**/*.zarr", n_jobs: int = -1):
    """Build metadata index from all ZARR files.

    Args:
        zarr_root: Root directory containing ZARR files
        output_path: Output Parquet file path
        pattern: Glob pattern for finding ZARR files
        n_jobs: Number of parallel jobs (-1 uses all cores, default: -1)
    """
    print(f"Scanning for ZARR files in {zarr_root}...")
    zarr_files = sorted(glob.glob(os.path.join(zarr_root, pattern), recursive=True))
    print(f"Found {len(zarr_files)} ZARR files")

    if len(zarr_files) == 0:
        print("No ZARR files found!")
        return

    print(f"\nExtracting metadata using {n_jobs if n_jobs > 0 else 'all'} CPU cores...")
    print("This may take a few minutes for large datasets...")

    # Parallel processing with joblib
    # verbose=10 shows progress bar
    results = Parallel(n_jobs=n_jobs, verbose=10, backend='loky')(
        delayed(extract_metadata_from_zarr)(zarr_path)
        for zarr_path in zarr_files
    )

    # Flatten list of lists
    all_records = [record for sublist in results for record in sublist]

    print(f"\nExtracted metadata for {len(all_records):,} images")

    # Create DataFrame
    df = pd.DataFrame(all_records)

    # Add sample_id (unique identifier)
    df['sample_id'] = range(len(df))

    # Reorder columns for better readability
    cols = ['sample_id', 'identifier', 'experiment', 'run',
            'zarr_file', 'zarr_path', 'zarr_index',
            'num_good_peaks', 'num_bad_peaks', 'total_peaks',
            'has_crystal', 'lattice_type', 'centering', 'unique_axis',
            'photon_energy_eV', 'camera_length_m', 'pixel_map']
    df = df[cols]

    # Print statistics
    print("\n=== Dataset Statistics ===")
    print(f"Total images: {len(df):,}")
    print(f"Unique experiments: {df['experiment'].nunique()}")
    print(f"Unique runs: {df['run'].nunique()}")
    print(f"Images with crystals: {df['has_crystal'].sum():,} ({df['has_crystal'].mean()*100:.1f}%)")
    print(f"\nPeak statistics:")
    print(f"  Good peaks: {df['num_good_peaks'].sum():,} total, {df['num_good_peaks'].mean():.1f} avg per image")
    print(f"  Bad peaks: {df['num_bad_peaks'].sum():,} total, {df['num_bad_peaks'].mean():.1f} avg per image")

    if df['lattice_type'].notna().any():
        print(f"\nLattice types:")
        for lattice_type, count in df['lattice_type'].value_counts().head().items():
            print(f"  {lattice_type}: {count}")

    # Save to Parquet
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {output_path}...")
    df.to_parquet(output_path, index=False, compression='snappy')

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Index saved: {file_size_mb:.2f} MB")
    print(f"\nMetadata index built successfully!")
    print(f"Use XRayDataset class to query this data.")


def main():
    parser = argparse.ArgumentParser(description='Build metadata index from ZARR files')
    parser.add_argument('--zarr-root', type=str, default='..',
                        help='Root directory containing ZARR files (default: parent directory)')
    parser.add_argument('--output', type=str, default='metadata/samples.parquet',
                        help='Output Parquet file path (default: metadata/samples.parquet)')
    parser.add_argument('--pattern', type=str, default='**/*.zarr',
                        help='Glob pattern for ZARR files (default: **/*.zarr)')
    parser.add_argument('--n-jobs', type=int, default=-1,
                        help='Number of parallel jobs (-1 uses all CPU cores, default: -1)')

    args = parser.parse_args()

    build_index(args.zarr_root, args.output, args.pattern, args.n_jobs)


if __name__ == '__main__':
    main()

"""
XRayDataset: HuggingFace-like interface for XFEL diffraction data.

Provides SQL and Pythonic querying over ZARR-backed datasets.
Metadata is stored in Parquet files and queried via DuckDB.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import duckdb
import pandas as pd
import zarr
import numpy as np


class XRayDataset:
    """HuggingFace-like dataset interface for X-ray diffraction data.

    Combines:
    - Fast SQL queries on metadata (via DuckDB/Parquet)
    - Efficient data loading from ZARR files

    Example:
        >>> dataset = XRayDataset('metadata/samples.parquet', zarr_root='..')
        >>>
        >>> # SQL queries
        >>> high_quality = dataset.query("num_good_peaks > 50")
        >>>
        >>> # Pythonic filtering
        >>> tetragonal = dataset.filter(lattice_type='tetragonal')
        >>>
        >>> # Load actual data
        >>> samples = dataset.get_samples([0, 1, 2])
        >>> images = samples['images']  # numpy array
    """

    def __init__(self, metadata_path: str, zarr_root: str = '..'):
        """Initialize dataset.

        Args:
            metadata_path: Path to Parquet metadata file
            zarr_root: Root directory containing ZARR files
        """
        self.metadata_path = Path(metadata_path)
        self.zarr_root = Path(zarr_root)

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {self.metadata_path}\n"
                f"Run build_index.py first to create the metadata index."
            )

        # Initialize DuckDB connection
        self.conn = duckdb.connect(':memory:')

        # Load metadata into DuckDB for fast queries
        self._load_metadata()

        # Cache for opened ZARR files
        self._zarr_cache = {}

    def _load_metadata(self):
        """Load metadata Parquet file into DuckDB."""
        self.conn.execute(f"""
            CREATE TABLE samples AS
            SELECT * FROM read_parquet('{self.metadata_path}')
        """)

    def query(self, sql: str) -> pd.DataFrame:
        """Execute SQL query on metadata.

        Args:
            sql: SQL query (can be WHERE clause or full SELECT)

        Returns:
            DataFrame with query results

        Examples:
            >>> # WHERE clause only
            >>> df = dataset.query("num_good_peaks > 50 AND has_crystal = true")
            >>>
            >>> # Full SELECT
            >>> df = dataset.query('''
            ...     SELECT experiment, AVG(num_good_peaks) as avg_peaks
            ...     FROM samples
            ...     GROUP BY experiment
            ... ''')
        """
        # If query doesn't start with SELECT, assume it's a WHERE clause
        if not sql.strip().upper().startswith('SELECT'):
            sql = f"SELECT * FROM samples WHERE {sql}"

        return self.conn.execute(sql).df()

    def filter(self, **kwargs) -> pd.DataFrame:
        """Filter samples using Pythonic keyword arguments.

        Supports operators via double underscore suffix:
        - __gt: greater than
        - __gte: greater than or equal
        - __lt: less than
        - __lte: less than or equal
        - __ne: not equal
        - __in: in list
        - (no suffix): equal

        Args:
            **kwargs: Field names and values

        Returns:
            DataFrame with filtered results

        Examples:
            >>> # Simple equality
            >>> df = dataset.filter(lattice_type='tetragonal')
            >>>
            >>> # Comparison operators
            >>> df = dataset.filter(num_good_peaks__gt=50, num_bad_peaks__lt=100)
            >>>
            >>> # Multiple experiments
            >>> df = dataset.filter(experiment__in=['mfx13016', 'mfxl1027522'])
        """
        conditions = []

        for key, value in kwargs.items():
            # Parse operator suffix
            if '__' in key:
                field, op = key.rsplit('__', 1)
            else:
                field, op = key, 'eq'

            # Build SQL condition
            if op == 'eq':
                if isinstance(value, str):
                    conditions.append(f"{field} = '{value}'")
                elif value is None:
                    conditions.append(f"{field} IS NULL")
                else:
                    conditions.append(f"{field} = {value}")
            elif op == 'ne':
                conditions.append(f"{field} != {value}")
            elif op == 'gt':
                conditions.append(f"{field} > {value}")
            elif op == 'gte':
                conditions.append(f"{field} >= {value}")
            elif op == 'lt':
                conditions.append(f"{field} < {value}")
            elif op == 'lte':
                conditions.append(f"{field} <= {value}")
            elif op == 'in':
                if isinstance(value[0], str):
                    value_list = "', '".join(value)
                    conditions.append(f"{field} IN ('{value_list}')")
                else:
                    value_list = ', '.join(map(str, value))
                    conditions.append(f"{field} IN ({value_list})")
            else:
                raise ValueError(f"Unknown operator: {op}")

        if not conditions:
            return self.to_dataframe()

        where_clause = ' AND '.join(conditions)
        return self.query(where_clause)

    def get_samples(
        self,
        sample_ids: Union[int, List[int]],
        load_images: bool = True,
        load_labels: bool = True,
        load_metadata: bool = True
    ) -> Dict[str, Any]:
        """Load actual data from ZARR files.

        Args:
            sample_ids: Sample ID(s) to load
            load_images: Load image data
            load_labels: Load label masks
            load_metadata: Load metadata

        Returns:
            Dictionary with requested data:
            - 'images': (N, H, W) array if all same size, else list of arrays
            - 'labels': (N, H, W) array if all same size, else list of arrays
            - 'metadata': list of metadata dicts

        Note:
            Images/labels are returned as stacked numpy arrays if all have the
            same shape (common case). If samples have different detector sizes,
            they are returned as a list of arrays instead.

        Example:
            >>> results = dataset.query("num_good_peaks > 100")
            >>> data = dataset.get_samples(results['sample_id'].tolist())
            >>> images = data['images']  # (N, 1920, 1920) or list of arrays
        """
        if isinstance(sample_ids, int):
            sample_ids = [sample_ids]

        # Get metadata for these samples
        sample_id_list = ', '.join(map(str, sample_ids))
        meta_df = self.query(f"sample_id IN ({sample_id_list})")

        # Group by ZARR file for efficient loading
        grouped = meta_df.groupby('zarr_path')

        images_list = []
        labels_list = []
        metadata_list = []

        for zarr_path, group in grouped:
            # Open ZARR file (cached)
            z = self._open_zarr(zarr_path)

            # Load data for each sample in this ZARR file
            for _, row in group.iterrows():
                idx = int(row['zarr_index'])

                if load_images and 'images' in z:
                    images_list.append(z['images'][idx])

                if load_labels and 'labels' in z:
                    labels_list.append(z['labels'][idx])

                if load_metadata:
                    metadata_list.append(row.to_dict())

        result = {}

        if load_images and images_list:
            # Try to stack if all images have same shape (common case)
            # Otherwise return as list (handles different detector sizes)
            try:
                result['images'] = np.stack(images_list)
            except ValueError:
                # Different shapes - return as list
                result['images'] = images_list

        if load_labels and labels_list:
            # Try to stack if all labels have same shape
            # Otherwise return as list
            try:
                result['labels'] = np.stack(labels_list)
            except ValueError:
                # Different shapes - return as list
                result['labels'] = labels_list

        if load_metadata:
            result['metadata'] = metadata_list

        return result

    def _open_zarr(self, zarr_path: str) -> zarr.Group:
        """Open ZARR file with caching."""
        if zarr_path not in self._zarr_cache:
            # Convert to absolute path if needed
            if not os.path.isabs(zarr_path):
                zarr_path = os.path.join(self.zarr_root, zarr_path)
            self._zarr_cache[zarr_path] = zarr.open(zarr_path, 'r')
        return self._zarr_cache[zarr_path]

    def stats(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with dataset statistics
        """
        df = self.to_dataframe()

        stats = {
            'total_samples': len(df),
            'experiments': df['experiment'].nunique(),
            'runs': df['run'].nunique(),
            'samples_with_crystal': int(df['has_crystal'].sum()),
            'crystal_percentage': float(df['has_crystal'].mean() * 100),
            'peak_stats': {
                'total_good_peaks': int(df['num_good_peaks'].sum()),
                'total_bad_peaks': int(df['num_bad_peaks'].sum()),
                'avg_good_peaks_per_image': float(df['num_good_peaks'].mean()),
                'avg_bad_peaks_per_image': float(df['num_bad_peaks'].mean()),
            },
            'experiments_breakdown': df['experiment'].value_counts().to_dict(),
        }

        if df['lattice_type'].notna().any():
            stats['lattice_types'] = df['lattice_type'].value_counts().to_dict()

        return stats

    def to_dataframe(self) -> pd.DataFrame:
        """Export all metadata as pandas DataFrame.

        Returns:
            DataFrame with all metadata
        """
        return self.conn.execute("SELECT * FROM samples").df()

    def head(self, n: int = 5) -> pd.DataFrame:
        """Get first N samples.

        Args:
            n: Number of samples

        Returns:
            DataFrame with first N samples
        """
        return self.conn.execute(f"SELECT * FROM samples LIMIT {n}").df()

    def sample(self, n: int = 5, random_state: Optional[int] = None) -> pd.DataFrame:
        """Get random sample of N samples.

        Args:
            n: Number of samples
            random_state: Random seed

        Returns:
            DataFrame with random N samples
        """
        if random_state is not None:
            # DuckDB uses setseed for reproducibility
            self.conn.execute(f"SELECT setseed({random_state / 2147483647.0})")

        return self.conn.execute(f"""
            SELECT * FROM samples
            ORDER BY random()
            LIMIT {n}
        """).df()

    def __len__(self) -> int:
        """Get number of samples."""
        result = self.conn.execute("SELECT COUNT(*) FROM samples").fetchone()
        return result[0]

    def __repr__(self) -> str:
        """String representation."""
        return (f"XRayDataset(samples={len(self)}, "
                f"metadata='{self.metadata_path.name}')")

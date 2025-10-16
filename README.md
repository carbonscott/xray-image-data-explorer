# X-ray Diffraction Data Explorer

A **hybrid SQL + ZARR** interface for querying and loading petabyte-scale X-ray diffraction datasets.

## Overview

This tool provides a **HuggingFace-like interface** for scientific datasets, combining:

- ✅ **Fast SQL queries** on metadata (via DuckDB + Parquet)
- ✅ **Efficient data loading** from ZARR files
- ✅ **Pythonic filtering** with `filter()` API
- ✅ **Scalable** to PB-scale datasets

### Architecture

```
data-explorer/
├── build_index.py      # Extract metadata from ZARR → Parquet
├── xray_dataset.py     # Python query API (like HuggingFace)
├── example_usage.py    # Demo script
└── metadata/
    └── samples.parquet # Queryable metadata index
```

**Data Flow:**
1. ZARR files contain images, labels, and per-image metadata
2. `build_index.py` extracts metadata into queryable Parquet file
3. `XRayDataset` class provides SQL/Pythonic queries + data loading

## Quick Start

### 1. Install Dependencies

```bash
pip install zarr duckdb pandas pyarrow tqdm
```

### 2. Build Metadata Index

Extract metadata from all ZARR files (one-time setup):

```bash
cd data-explorer
python build_index.py --zarr-root .. --output metadata/samples.parquet
```

This will:
- Scan ~651 ZARR files
- Extract metadata for ~19,000 images
- Create a ~5MB Parquet file for fast queries

**Expected output:**
```
Scanning for ZARR files in ..
Found 651 ZARR files

Extracting metadata...
Processing ZARR files: 100%|████████| 651/651

Extracted metadata for 18,646 images

=== Dataset Statistics ===
Total images: 18,646
Unique experiments: 12
Unique runs: 48
Images with crystals: 15,234 (81.7%)

Peak statistics:
  Good peaks: 523,456 total, 28.1 avg per image
  Bad peaks: 4,231,234 total, 227.0 avg per image

Index saved: 4.82 MB
```

### 3. Query and Load Data

```python
from xray_dataset import XRayDataset

# Initialize
dataset = XRayDataset('metadata/samples.parquet', zarr_root='..')

# SQL queries
high_quality = dataset.query("""
    SELECT * FROM samples
    WHERE num_good_peaks > 50 AND num_bad_peaks < 100
""")

# Pythonic filtering (HuggingFace-like)
tetragonal = dataset.filter(lattice_type='tetragonal')
many_peaks = dataset.filter(num_good_peaks__gt=40, has_crystal=True)

# Load actual data from ZARR
sample_ids = high_quality['sample_id'].head(10).tolist()
data = dataset.get_samples(sample_ids)

images = data['images']  # (10, 1920, 1920) numpy array
labels = data['labels']  # (10, 1920, 1920) numpy array
```

### 4. Launch Web UI (Optional)

For interactive exploration with a graphical interface:

```bash
cd data-explorer

# Option 1: Quick launch
./run_ui.sh

# Option 2: Manual launch
pip install streamlit matplotlib
streamlit run app.py
```

Opens browser at `http://localhost:8501`

**Web UI Features:**
- 📊 Interactive data table with filters
- 💻 SQL query editor with templates
- 🖼️ Image preview (view diffraction images)
- 📥 CSV export
- 📈 Real-time statistics dashboard

See `PLAN-UI.md` for detailed UI documentation.

### 5. Run Python Examples

```bash
python example_usage.py
```

## Web UI vs Python API

| Feature | Web UI (Streamlit) | Python API |
|---------|-------------------|------------|
| Learning Curve | Easy (point and click) | Requires Python knowledge |
| Use Case | Quick exploration | Programmatic analysis |
| Filters | GUI widgets | Code-based |
| SQL Queries | Text editor | Code strings |
| Image Preview | Built-in | Manual matplotlib |
| Export | One-click CSV | Code required |
| Customization | Limited | Full flexibility |
| Best For | Scientists exploring data | ML engineers building pipelines |

## API Reference

### `XRayDataset`

#### Constructor

```python
dataset = XRayDataset(
    metadata_path='metadata/samples.parquet',
    zarr_root='..'  # Directory containing ZARR files
)
```

#### Methods

**SQL Queries:**
```python
# Full SELECT statement
df = dataset.query("SELECT * FROM samples WHERE num_good_peaks > 50")

# WHERE clause only
df = dataset.query("num_good_peaks > 50 AND has_crystal = true")

# Aggregations
df = dataset.query("""
    SELECT experiment, AVG(num_good_peaks) as avg_peaks
    FROM samples
    GROUP BY experiment
""")
```

**Pythonic Filtering:**
```python
# Equality
df = dataset.filter(lattice_type='tetragonal')

# Comparison operators
df = dataset.filter(
    num_good_peaks__gt=50,      # greater than
    num_good_peaks__lte=200,    # less than or equal
    num_bad_peaks__lt=100       # less than
)

# IN operator
df = dataset.filter(experiment__in=['mfx13016', 'mfxl1027522'])

# Multiple conditions (AND)
df = dataset.filter(
    lattice_type='tetragonal',
    has_crystal=True,
    num_good_peaks__gt=30
)
```

**Supported operators:**
- `__gt`: greater than
- `__gte`: greater than or equal
- `__lt`: less than
- `__lte`: less than or equal
- `__ne`: not equal
- `__in`: in list
- (no suffix): equal

**Load Data:**
```python
# Load images, labels, metadata
data = dataset.get_samples(
    sample_ids=[0, 1, 2],
    load_images=True,
    load_labels=True,
    load_metadata=True
)

# Returns dict with:
data['images']   # (N, H, W) numpy array
data['labels']   # (N, H, W) numpy array
data['metadata'] # list of dicts
```

**Utilities:**
```python
dataset.stats()       # Dataset statistics
dataset.to_dataframe() # Export all metadata as DataFrame
dataset.head(10)      # First N samples
dataset.sample(10)    # Random N samples
len(dataset)          # Total number of samples
```

## Metadata Schema

The Parquet index contains these queryable fields:

| Column | Type | Description |
|--------|------|-------------|
| `sample_id` | int | Unique sample identifier (0 to N-1) |
| `identifier` | str | Original identifier (e.g., `mfx13016_r0036_000223`) |
| `experiment` | str | Experiment name (e.g., `mfx13016`) |
| `run` | str | Run identifier (e.g., `r0036`) |
| `zarr_file` | str | ZARR filename (for loading) |
| `zarr_path` | str | Full ZARR path |
| `zarr_index` | int | Index within ZARR file |
| `num_good_peaks` | int | Number of high-quality Bragg peaks |
| `num_bad_peaks` | int | Number of low-quality peaks |
| `total_peaks` | int | Total peaks detected |
| `has_crystal` | bool | Whether crystal structure was indexed |
| `lattice_type` | str | Crystal lattice type (e.g., `tetragonal`) |
| `centering` | str | Unit cell centering (e.g., `P`, `I`) |
| `unique_axis` | str | Unique crystallographic axis |
| `photon_energy_eV` | float | X-ray photon energy (eV) |
| `camera_length_m` | float | Detector distance (m) |
| `pixel_map` | str | Detector geometry reference |

## Common Workflows

### 1. Find High-Quality Training Samples

```python
training_set = dataset.filter(
    has_crystal=True,
    num_good_peaks__gt=20,
    num_bad_peaks__lt=300
)

# Export sample IDs
training_set[['sample_id']].to_csv('training_ids.csv', index=False)
```

### 2. Analyze by Experiment

```python
stats_by_exp = dataset.query("""
    SELECT
        experiment,
        COUNT(*) as num_samples,
        AVG(num_good_peaks) as avg_good_peaks,
        SUM(has_crystal) as num_with_crystal
    FROM samples
    GROUP BY experiment
    ORDER BY num_samples DESC
""")
```

### 3. Quality Control

```python
# Find outliers
outliers = dataset.filter(num_good_peaks__gt=100)

# Low-quality samples
low_quality = dataset.filter(
    num_good_peaks__lt=5,
    num_bad_peaks__gt=500
)

# Check photon energy distribution
energy_dist = dataset.query("""
    SELECT photon_energy_eV, COUNT(*) as count
    FROM samples
    GROUP BY photon_energy_eV
""")
```

### 4. Create Stratified Dataset

```python
# Sample from each lattice type
lattice_types = dataset.query("SELECT DISTINCT lattice_type FROM samples WHERE lattice_type IS NOT NULL")

stratified = []
for lt in lattice_types['lattice_type']:
    samples = dataset.filter(lattice_type=lt)
    stratified.append(samples.sample(100))  # 100 per type

import pandas as pd
stratified_dataset = pd.concat(stratified)
```

## Scaling to Petabytes

This architecture is designed for PB-scale datasets:

### Current Scale (GB)
- 651 ZARR files
- ~19K images
- ~94 GB total
- Metadata: ~5 MB Parquet

### At Terabyte Scale
- 10K+ ZARR files
- ~1M images
- Metadata: ~50 MB Parquet
- Query time: <1 second

### At Petabyte Scale
- 1M+ ZARR files
- ~100M+ images
- Metadata: ~5 GB Parquet
- Query time: 1-5 seconds
- Consider partitioned Parquet (by experiment)

### Optimization Tips

1. **Partitioned Parquet** - Split by experiment for faster queries:
   ```python
   df.to_parquet('metadata/', partition_cols=['experiment'])
   ```

2. **Selective Loading** - Only load needed data:
   ```python
   data = dataset.get_samples(ids, load_images=True, load_labels=False)
   ```

3. **Batch Processing** - Process in chunks:
   ```python
   for i in range(0, len(results), batch_size):
       batch_ids = results['sample_id'][i:i+batch_size]
       data = dataset.get_samples(batch_ids)
   ```

4. **DuckDB Optimization** - Create indexes for common queries:
   ```python
   dataset.conn.execute("CREATE INDEX idx_peaks ON samples(num_good_peaks)")
   ```

## Integration with PyTorch

```python
from torch.utils.data import Dataset, DataLoader

class XRayTorchDataset(Dataset):
    def __init__(self, xray_dataset, sample_ids, transform=None):
        self.xray_dataset = xray_dataset
        self.sample_ids = sample_ids
        self.transform = transform

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        data = self.xray_dataset.get_samples([sample_id])

        image = data['images'][0]
        label = data['labels'][0]

        if self.transform:
            image, label = self.transform(image, label)

        return image, label

# Create dataset from query
high_quality = dataset.filter(num_good_peaks__gt=50)
sample_ids = high_quality['sample_id'].tolist()

torch_dataset = XRayTorchDataset(dataset, sample_ids)
dataloader = DataLoader(torch_dataset, batch_size=32, shuffle=True)
```

## Why This Architecture?

### ZARR for Data
- ✅ Optimized for multidimensional arrays
- ✅ Fast random access for training
- ✅ Native compression
- ✅ Cloud-native
- ✅ Easy to extend (add new labels)

### DuckDB + Parquet for Metadata
- ✅ SQL queries (familiar interface)
- ✅ Embedded (no server needed)
- ✅ Handles billions of rows
- ✅ Direct Parquet queries (no loading)
- ✅ Portable metadata

### Python API
- ✅ HuggingFace-like UX
- ✅ Hides complexity
- ✅ Easy to extend
- ✅ Works with existing tools (pandas, PyTorch)

## Troubleshooting

**Q: `FileNotFoundError: metadata/samples.parquet`**
A: Run `build_index.py` first to create the metadata index.

**Q: Slow queries?**
A: For PB-scale, partition Parquet by experiment or create DuckDB indexes.

**Q: Out of memory when loading data?**
A: Load data in smaller batches, or use `load_images=False` if you only need metadata.

**Q: Want to update metadata after adding ZARR files?**
A: Re-run `build_index.py` - it's fast (few minutes for 1000s of files).

## Next Steps

1. **Run the examples** - `python example_usage.py`
2. **Explore your data** - Modify queries to your needs
3. **Create training subsets** - Filter and export sample IDs
4. **Scale up** - Test with full dataset
5. **Integrate with ML** - Build PyTorch DataLoaders

## License

This tool is part of the LCLS peaknet10k dataset curation project.

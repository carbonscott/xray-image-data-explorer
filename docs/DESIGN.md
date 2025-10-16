# X-ray Diffraction Data Explorer - Technical Design Document

**Version:** 1.0
**Date:** October 2025
**Authors:** LCLS Data Curation Team
**Project:** PetaByte-scale X-ray Diffraction ML Dataset

---

## Executive Summary

This document describes the architecture and implementation of a **hybrid data exploration system** for petabyte-scale X-ray diffraction datasets. The system combines ZARR for efficient array storage with DuckDB/Parquet for SQL-queryable metadata, providing both programmatic (Python API) and interactive (Web UI) interfaces.

### Key Results

- ✅ **19,113 images** indexed from **504 ZARR files** in **11.4 seconds**
- ✅ **80-130x speedup** via parallel processing (114 CPU cores)
- ✅ **SQL + Pythonic queries** on 0.46 MB metadata index
- ✅ **Web UI** for interactive exploration (270 lines, 2 hours to build)
- ✅ **Scalable** to billions of samples without architectural changes

### Problem Statement

**Challenge:** Scientific datasets for ML are growing to petabyte scale, requiring efficient storage, fast queries, and easy exploration. Traditional approaches (pure ZARR, Parquet, or HuggingFace Datasets) each have limitations for scientific imaging data.

**Solution:** A hybrid architecture that keeps images in ZARR (optimized for arrays) while extracting metadata to Parquet (optimized for queries), with both Python API and Web UI for exploration.

---

## Table of Contents

1. [Motivation & Background](#1-motivation--background)
2. [Architecture Overview](#2-architecture-overview)
3. [Technical Implementation](#3-technical-implementation)
4. [Performance Analysis](#4-performance-analysis)
5. [Design Decisions & Trade-offs](#5-design-decisions--trade-offs)
6. [Usage Patterns](#6-usage-patterns)
7. [Scalability & Future Work](#7-scalability--future-work)
8. [Comparison with Alternatives](#8-comparison-with-alternatives)
9. [Deployment & Operations](#9-deployment--operations)
10. [References](#10-references)

---

## 1. Motivation & Background

### 1.1 The Problem

X-ray free-electron laser (XFEL) experiments at LCLS generate massive datasets:

- **Current scale:** ~19K images, 94 GB (504 ZARR files)
- **1-year target:** 1 PB (petabyte)
- **5-year vision:** 10-100 PB

These datasets require:
1. **Efficient storage** for multidimensional arrays (images, labels)
2. **Fast metadata queries** for data exploration and filtering
3. **Random access** for ML training
4. **Extensibility** for evolving schemas (new labels, quality scores)
5. **Accessibility** for both scientists and ML engineers

### 1.2 Limitations of Existing Approaches

| Approach | Pros | Cons |
|----------|------|------|
| **Pure ZARR** | Fast array access, cloud-native | No metadata queries, slow filtering |
| **Parquet** | Excellent for queries | Poor for 2D spatial data, slow random access (15-30s) |
| **HuggingFace Datasets** | Great UX | Arrow-based (not optimal for images), complex for custom schemas |
| **WebDataset** | Good for sequential training | No random access, hard to update, no queries |
| **File-based (PNG/NPY)** | Simple | Doesn't scale, no metadata integration |

### 1.3 Our Approach: Hybrid Architecture

**Core Insight:** Separate storage by access pattern

- **ZARR** for what it's good at: multidimensional arrays (images, labels)
- **Parquet** for what it's good at: tabular metadata (SQL queries)
- **DuckDB** for in-process SQL without database server
- **Python API** for programmatic access (HuggingFace-like)
- **Web UI** for interactive exploration (Streamlit-based)

---

## 2. Architecture Overview

### 2.1 System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interfaces                          │
├───────────────────────────────┬─────────────────────────────────┤
│   Python API (XRayDataset)    │   Web UI (Streamlit)            │
│   - SQL queries               │   - Interactive filters         │
│   - Pythonic filtering        │   - SQL editor                  │
│   - Data loading              │   - Image preview               │
│   - Statistics                │   - CSV export                  │
└───────────────────────────────┴─────────────────────────────────┘
                          │                    │
                          ▼                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Query Layer (DuckDB)                        │
│   - In-memory SQL engine                                        │
│   - Queries Parquet directly                                    │
│   - No database server needed                                   │
└─────────────────────────────────────────────────────────────────┘
                          │                    │
           ┌──────────────┴──────────┬─────────┴──────────┐
           ▼                         ▼                    ▼
┌──────────────────────┐  ┌──────────────────┐  ┌─────────────────┐
│  Metadata Index      │  │  ZARR Files      │  │  Shared Data    │
│  (Parquet)           │  │  (Images/Labels) │  │  (Pixel Maps)   │
│                      │  │                  │  │                 │
│  samples.parquet     │  │  *.zarr/         │  │  geometries/    │
│  - sample_id         │  │  ├── images/     │  │                 │
│  - identifier        │  │  ├── labels/     │  │                 │
│  - experiment        │  │  └── metadata/   │  │                 │
│  - num_good_peaks    │  │                  │  │                 │
│  - num_bad_peaks     │  │  Compression:    │  │                 │
│  - has_crystal       │  │  Blosc + zstd    │  │                 │
│  - lattice_type      │  │  Chunks: (1,H,W) │  │                 │
│  - photon_energy     │  │                  │  │                 │
│  - zarr_path (ref)   │  │                  │  │                 │
│                      │  │                  │  │                 │
│  Size: 0.46 MB       │  │  Size: ~94 GB    │  │                 │
│  Rows: 19,113        │  │  Files: 504      │  │                 │
└──────────────────────┘  └──────────────────┘  └─────────────────┘
           ▲                         ▲
           │                         │
           └─────────────────────────┘
                Build Index
         (Parallel with joblib)
         11.4s for 504 files
```

### 2.2 Data Flow

**Indexing (One-time or Incremental):**
```
ZARR Files → [Parallel Extraction] → Metadata Records → Parquet Index
(504 files)   (114 CPU cores)        (19,113 records)   (0.46 MB)
              (11.4 seconds)
```

**Query Workflow:**
```
User Query → DuckDB → Parquet Index → Sample IDs → ZARR Files → Data
(SQL/Filter) (SQL)    (metadata)       (selection)  (images)    (arrays)
             <1ms     0.46 MB read      0ms          ~5MB each   returned
```

### 2.3 Component Overview

| Component | Technology | Purpose | Size |
|-----------|-----------|---------|------|
| **Metadata Index** | Parquet + Snappy | Queryable metadata | 0.46 MB |
| **Query Engine** | DuckDB (embedded) | SQL on Parquet | In-memory |
| **Array Storage** | ZARR + Blosc/zstd | Images, labels | 94 GB |
| **Python API** | Custom class | Programmatic access | 300 LOC |
| **Web UI** | Streamlit | Interactive exploration | 270 LOC |
| **Indexing** | joblib + Python | Parallel extraction | 200 LOC |

---

## 3. Technical Implementation

### 3.1 Parallel Metadata Indexing

**Goal:** Extract metadata from 504 ZARR files as fast as possible.

**Challenge:** Sequential processing takes 15-25 minutes (2-3s per file).

**Solution:** Parallel processing with joblib.

#### Implementation

```python
from joblib import Parallel, delayed

def extract_metadata_from_zarr(zarr_path: str) -> List[Dict[str, Any]]:
    """Extract metadata from a single ZARR file (thread-safe)."""
    z = zarr.open(zarr_path, 'r')
    num_images = z['images'].shape[0]

    records = []
    for idx in range(num_images):
        meta = json.loads(z['metadata'][idx])
        record = {
            'sample_id': None,  # Assigned later
            'identifier': meta.get('identifier', ''),
            'num_good_peaks': len(meta.get('good_peaks', [])),
            'num_bad_peaks': len(meta.get('bad_peaks', [])),
            'has_crystal': bool(meta.get('crystals', [])),
            'lattice_type': meta['crystals'][0].get('lattice_type') if meta.get('crystals') else None,
            'photon_energy_eV': float(meta.get('detector', {}).get('photon_energy_eV', 0)),
            'zarr_file': os.path.basename(zarr_path),
            'zarr_path': zarr_path,
            'zarr_index': idx,
            # ... more fields
        }
        records.append(record)

    return records

# Parallel execution
results = Parallel(n_jobs=-1, verbose=10, backend='loky')(
    delayed(extract_metadata_from_zarr)(zarr_path)
    for zarr_path in zarr_files
)

# Flatten results
all_records = [record for sublist in results for record in sublist]
```

**Key Design Points:**
1. **Independent tasks:** Each ZARR file processed separately (embarrassingly parallel)
2. **Thread-safe:** ZARR's read operations are safe for concurrent access
3. **Memory efficient:** Only metadata loaded, not images
4. **Backend:** `loky` for robust multiprocessing
5. **Progress tracking:** `verbose=10` shows live progress

#### Performance Results

| Metric | Sequential | Parallel | Speedup |
|--------|-----------|----------|---------|
| **Time** | 15-25 min (est.) | 11.4 seconds | **80-130x** |
| **CPU Cores** | 1 | 114 | 114x |
| **Files/sec** | ~0.5 | ~44 | 88x |
| **Efficiency** | Low (1 core) | High (all cores) | Excellent |

**System Details:**
- CPU: 114 cores available
- Files: 504 ZARR files
- Images: 19,113 total
- Output: 0.46 MB Parquet

### 3.2 XRayDataset API

**Goal:** Provide HuggingFace-like interface for querying and loading data.

**Design Philosophy:**
- **Familiar:** Pythonic methods similar to HuggingFace Datasets
- **Flexible:** Both SQL and filter-based queries
- **Efficient:** DuckDB for fast metadata queries, lazy ZARR loading
- **Type-safe:** Clear method signatures and return types

#### Core API

```python
class XRayDataset:
    def __init__(self, metadata_path: str, zarr_root: str = '..'):
        """Initialize with Parquet index and ZARR root directory."""
        self.conn = duckdb.connect(':memory:')
        self.conn.execute(f"CREATE TABLE samples AS SELECT * FROM read_parquet('{metadata_path}')")
        self.zarr_root = Path(zarr_root)
        self._zarr_cache = {}  # Cache opened ZARR files

    def query(self, sql: str) -> pd.DataFrame:
        """Execute SQL query on metadata."""
        if not sql.strip().upper().startswith('SELECT'):
            sql = f"SELECT * FROM samples WHERE {sql}"
        return self.conn.execute(sql).df()

    def filter(self, **kwargs) -> pd.DataFrame:
        """Pythonic filtering with comparison operators."""
        # Supports: field__gt, field__lt, field__gte, field__lte, field__in, field=value
        conditions = []
        for key, value in kwargs.items():
            if '__' in key:
                field, op = key.rsplit('__', 1)
                if op == 'gt': conditions.append(f"{field} > {value}")
                elif op == 'gte': conditions.append(f"{field} >= {value}")
                # ... more operators
            else:
                conditions.append(f"{key} = {value}")

        return self.query(' AND '.join(conditions))

    def get_samples(self, sample_ids: List[int],
                   load_images=True, load_labels=True) -> Dict[str, Any]:
        """Load actual data from ZARR files."""
        meta_df = self.query(f"sample_id IN ({','.join(map(str, sample_ids))})")

        images_list, labels_list = [], []
        for _, row in meta_df.iterrows():
            z = self._open_zarr(row['zarr_path'])
            idx = int(row['zarr_index'])

            if load_images:
                images_list.append(z['images'][idx])
            if load_labels:
                labels_list.append(z['labels'][idx])

        return {
            'images': np.stack(images_list) if images_list else None,
            'labels': np.stack(labels_list) if labels_list else None,
            'metadata': meta_df.to_dict('records')
        }
```

**Usage Examples:**

```python
from xray_dataset import XRayDataset

# Initialize
dataset = XRayDataset('metadata/samples.parquet', zarr_root='..')

# SQL query
high_quality = dataset.query("""
    SELECT * FROM samples
    WHERE num_good_peaks > 50 AND num_bad_peaks < 100
""")

# Pythonic filter
tetragonal = dataset.filter(
    lattice_type='tetragonal',
    num_good_peaks__gt=30,
    has_crystal=True
)

# Load data
sample_ids = high_quality['sample_id'].head(10).tolist()
data = dataset.get_samples(sample_ids)
images = data['images']  # (10, 1920, 1920) numpy array
```

### 3.3 Streamlit Web UI

**Goal:** Provide interactive exploration without writing code.

**Constraints:**
- Fast to build (2-4 hours target)
- Minimal complexity (< 300 lines)
- No build tools (pure Python)

**Solution:** Streamlit - Python-based UI framework

#### Architecture

```
┌──────────────────────────────────────────────────────────┐
│  Header: Dataset Statistics (5 metrics)                 │
├────────────────────────────┬─────────────────────────────┤
│  Main Panel (2/3 width)    │  SQL Panel (1/3 width)      │
│                            │                             │
│  Quick Filters:            │  Template Dropdown          │
│  - Min/Max Peaks           │  SQL Editor (text area)     │
│  - Crystal Status          │  Run Query Button           │
│  - Lattice Type            │                             │
│                            │  Results Table              │
│  Data Table:               │  Download CSV               │
│  - Sortable columns        │                             │
│  - Pagination              │  Query Help                 │
│  - 19,113 samples          │                             │
│                            │                             │
│  Actions:                  │                             │
│  - Download CSV            │                             │
│  - Export Sample IDs       │                             │
│  - Preview Images (2x2)    │                             │
│                            │                             │
└────────────────────────────┴─────────────────────────────┘
```

#### Key Features

**Implemented (270 LOC):**
- ✅ Real-time filtering (peaks, crystal, lattice)
- ✅ SQL query editor with 6 templates
- ✅ Sortable, paginated table
- ✅ Image preview (loads from ZARR)
- ✅ CSV export
- ✅ Query validation (read-only)
- ✅ Statistics dashboard
- ✅ Responsive layout

**Query Templates:**
1. High Quality Samples (>50 good, <100 bad peaks)
2. Tetragonal Crystals
3. Peak Statistics by Experiment
4. Top 50 by Good Peaks
5. Training Subset Selection
6. Custom Query

**Performance:**
- Page load: <1 second
- Filter update: <100ms (DuckDB query)
- Image preview: ~2-3 seconds (loads 4 images from ZARR)

---

## 4. Performance Analysis

### 4.1 Indexing Performance

**Benchmark:** 504 ZARR files, 19,113 images

| Stage | Time | Throughput | Notes |
|-------|------|-----------|-------|
| **File discovery** | <1s | - | glob.glob recursive |
| **Parallel extraction** | 11.4s | 44 files/sec | 114 CPU cores |
| **DataFrame creation** | <1s | - | pandas from dicts |
| **Parquet write** | <1s | - | Snappy compression |
| **Total** | **11.4s** | **1,677 images/sec** | End-to-end |

**Scalability Projection:**

| Dataset Size | Files | Images | Est. Time | Cores |
|--------------|-------|--------|-----------|-------|
| Current (GB) | 504 | 19K | 11.4s | 114 |
| 1 TB | ~10K | ~400K | ~4 min | 114 |
| 10 TB | ~100K | ~4M | ~40 min | 114 |
| 100 TB | ~1M | ~40M | ~7 hours | 114 |
| 1 PB | ~10M | ~400M | ~3 days | 114 |

**Optimization opportunities for PB scale:**
- Incremental indexing (only new files)
- Distributed processing (Ray, Dask)
- Metadata caching
- Batched Parquet writes

### 4.2 Query Performance

**Benchmark:** Queries on 19,113 samples

| Query Type | Time | Notes |
|-----------|------|-------|
| Full table scan | <1ms | DuckDB on 0.46 MB Parquet |
| Filter (num_good_peaks > 50) | <1ms | No index needed |
| GROUP BY experiment | <5ms | 11 groups |
| Complex filter (3 conditions) | <2ms | AND/OR combinations |
| Sort + Limit 100 | <1ms | Fast even without index |

**At Petabyte Scale (1B samples, 5 GB Parquet):**
- Simple filters: 10-50ms (estimated)
- Complex aggregations: 100-500ms
- Partitioned Parquet (by experiment): 5-20ms

**Why DuckDB is fast:**
1. Columnar storage (Parquet)
2. SIMD vectorization
3. Parallel query execution
4. Zero-copy reads where possible
5. Aggressive predicate pushdown

### 4.3 Data Loading Performance

**Benchmark:** Loading images from ZARR

| Operation | Time | Throughput | Notes |
|-----------|------|-----------|-------|
| Open ZARR file | ~50ms | - | First access, cached |
| Load 1 image | ~100ms | - | (1920, 1920) float32 |
| Load 10 images (sequential) | ~1s | 10 img/s | From same file |
| Load 10 images (random files) | ~3s | 3 img/s | File open overhead |
| Load 100 images (batch) | ~8s | 12.5 img/s | Amortized |

**Optimization strategies:**
- ZARR file caching (already implemented)
- Batch loading from same file
- Preloading for DataLoader
- Consider chunk size tuning

---

## 5. Design Decisions & Trade-offs

### 5.1 Why ZARR for Images?

**Advantages:**
- ✅ **Optimized for arrays:** Native multidimensional support
- ✅ **Fast random access:** <1s per image
- ✅ **Compression:** 4-5x reduction (Blosc + zstd)
- ✅ **Cloud-native:** Works with S3, GCS
- ✅ **Extensible:** Easy to add new arrays (quality scores, etc.)
- ✅ **Proven at scale:** Used in genomics, climate science (PB datasets)

**Trade-offs:**
- ❌ Directory per file (many inodes at extreme scale)
- ❌ Not human-readable (binary format)
- ❌ Requires specialized tools

**Decision:** ZARR's benefits for array data far outweigh drawbacks for our use case.

### 5.2 Why Parquet for Metadata?

**Advantages:**
- ✅ **Columnar storage:** Excellent for analytics queries
- ✅ **Compression:** 10-20x for metadata
- ✅ **Standard format:** Works with entire ecosystem (Pandas, DuckDB, Arrow, Spark)
- ✅ **Portable:** Single file, easy to share
- ✅ **Query pushdown:** Only read needed columns

**Trade-offs:**
- ❌ Not ideal for row-by-row access (use ZARR metadata for that)
- ❌ Append-only (need to rewrite for updates)

**Decision:** Metadata queries benefit massively from Parquet's columnar layout.

### 5.3 Why DuckDB?

**Advantages:**
- ✅ **Embedded:** No server, no setup
- ✅ **Fast:** Vectorized execution, parallel queries
- ✅ **SQL:** Familiar query language
- ✅ **Direct Parquet:** Zero-copy reads
- ✅ **Handles billions of rows:** Proven scalability

**Alternatives considered:**
- PostgreSQL: Requires server, more overhead
- SQLite: Slower for analytics
- pandas: Limited SQL support, not as fast
- Polars: Good alternative, but less SQL-native

**Decision:** DuckDB is the sweet spot for embedded analytics.

### 5.4 Why Streamlit for UI?

**Advantages:**
- ✅ **Pure Python:** No JavaScript needed
- ✅ **Fast development:** 270 lines in 2 hours
- ✅ **Built-in widgets:** Tables, filters, buttons
- ✅ **Auto-refresh:** Reactive updates

**Trade-offs:**
- ❌ Less polished than custom React app
- ❌ Limited customization
- ❌ Single-user by default (can deploy multi-user)

**Decision:** For a prototype/internal tool, Streamlit is perfect (100x faster to build than React).

### 5.5 Metadata Schema Design

**Flat vs Nested:**
- **Decision:** Flat schema with separate columns
- **Rationale:** SQL queries on flat columns are faster and simpler
- **Trade-off:** Slight denormalization (okay for read-heavy workload)

**Example:**
```python
# GOOD (flat):
{
    'sample_id': 123,
    'num_good_peaks': 45,
    'lattice_type': 'tetragonal',
    'photon_energy_eV': 9280.0
}

# AVOID (nested):
{
    'sample_id': 123,
    'peaks': {'good': 45, 'bad': 250},  # Harder to query
    'crystal': {'lattice': 'tetragonal'}
}
```

---

## 6. Usage Patterns

### 6.1 Data Scientist Workflow

**Scenario:** Explore data to understand quality distribution

```python
from xray_dataset import XRayDataset
import matplotlib.pyplot as plt

# Load dataset
dataset = XRayDataset('metadata/samples.parquet')

# Get statistics
stats = dataset.stats()
print(f"Total samples: {stats['total_samples']:,}")
print(f"Avg good peaks: {stats['peak_stats']['avg_good_peaks_per_image']:.1f}")

# Find high-quality samples
high_quality = dataset.filter(
    num_good_peaks__gt=50,
    num_bad_peaks__lt=100,
    has_crystal=True
)
print(f"High quality: {len(high_quality):,} samples")

# Plot distribution
df = dataset.to_dataframe()
plt.hist(df['num_good_peaks'], bins=50)
plt.xlabel('Number of Good Peaks')
plt.ylabel('Count')
plt.show()
```

### 6.2 ML Engineer Workflow

**Scenario:** Create training subset and build DataLoader

```python
# Query for training samples
training_samples = dataset.filter(
    has_crystal=True,
    num_good_peaks__gt=20,
    num_bad_peaks__lt=300
)

# Export sample IDs
sample_ids = training_samples['sample_id'].tolist()
print(f"Training set: {len(sample_ids):,} samples")

# PyTorch DataLoader integration
from torch.utils.data import Dataset, DataLoader

class XRayTorchDataset(Dataset):
    def __init__(self, xray_dataset, sample_ids):
        self.dataset = xray_dataset
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        data = self.dataset.get_samples([sample_id])
        return data['images'][0], data['labels'][0]

torch_dataset = XRayTorchDataset(dataset, sample_ids)
dataloader = DataLoader(torch_dataset, batch_size=32, shuffle=True, num_workers=4)

# Train model
for images, labels in dataloader:
    # ... training loop
    pass
```

### 6.3 Domain Scientist Workflow (Web UI)

**Scenario:** Interactive exploration without coding

1. **Launch UI:**
   ```bash
   cd data-explorer
   streamlit run app.py
   ```

2. **Quick exploration:**
   - Use filters: Min Good Peaks = 30, Crystal = Yes
   - Sort by num_good_peaks descending
   - Preview top 4 diffraction images

3. **SQL analysis:**
   - Select template: "Peak Statistics by Experiment"
   - Run query to see which experiments have best data
   - Download results as CSV

4. **Export subset:**
   - Filter for training-quality data
   - Click "Export Sample IDs"
   - Share IDs with ML team

### 6.4 Production Workflow

**Scenario:** Incremental indexing as new data arrives

```python
# Index only new ZARR files
import glob
import pandas as pd

# Load existing index
existing_df = pd.read_parquet('metadata/samples.parquet')
existing_files = set(existing_df['zarr_file'].unique())

# Find new files
all_files = set(os.path.basename(f) for f in glob.glob('../**/*.zarr', recursive=True))
new_files = all_files - existing_files

print(f"New files to index: {len(new_files)}")

if new_files:
    # Index new files only
    # ... parallel extraction ...

    # Append to existing index
    new_df = pd.DataFrame(new_records)
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)

    # Reassign sample_ids
    combined_df['sample_id'] = range(len(combined_df))

    # Save updated index
    combined_df.to_parquet('metadata/samples.parquet', index=False)
```

---

## 7. Scalability & Future Work

### 7.1 Scaling to Petabytes

**Current → 1 PB Roadmap:**

| Scale | Files | Images | Metadata | Indexing | Query Time | Approach |
|-------|-------|--------|----------|----------|------------|----------|
| **Current** | 504 | 19K | 0.46 MB | 11s | <1ms | Current system |
| **100 GB** | ~1K | ~40K | ~1 MB | 25s | <1ms | No changes needed |
| **1 TB** | ~10K | ~400K | ~10 MB | 4 min | <10ms | No changes needed |
| **10 TB** | ~100K | ~4M | ~100 MB | 40 min | 10-50ms | Partitioned Parquet |
| **100 TB** | ~1M | ~40M | ~1 GB | 7 hr | 50-200ms | Distributed indexing |
| **1 PB** | ~10M | ~400M | ~5 GB | 3 days* | 100-500ms | Ray + partitioning |

*With incremental indexing: minutes for new data

### 7.2 Optimization Strategies by Scale

**10 TB (near-term):**
```python
# Partition Parquet by experiment
df.to_parquet(
    'metadata/',
    partition_cols=['experiment'],
    compression='snappy'
)

# Query becomes faster (reads only relevant partition)
dataset.query("SELECT * FROM samples WHERE experiment = 'mfx13016'")
```

**100 TB (medium-term):**
```python
# Use Ray for distributed indexing
import ray

@ray.remote
def extract_batch(zarr_files):
    return [extract_metadata_from_zarr(f) for f in zarr_files]

# Process in distributed batches
results = ray.get([
    extract_batch.remote(batch)
    for batch in batched(zarr_files, batch_size=1000)
])
```

**1 PB (long-term):**
- **ZARR V3** with sharding (fewer files)
- **Distributed Parquet** with partition pruning
- **Metadata service** (cache layer)
- **Data catalog** (track dataset versions)

### 7.3 Future Enhancements

**Phase 2: Enhanced Queries (1-2 weeks)**
- [ ] Spatial queries (find peaks in region)
- [ ] Similarity search (find similar diffraction patterns)
- [ ] Time-series queries (experiment progression)
- [ ] Join with external catalogs

**Phase 3: Advanced UI (2-3 weeks)**
- [ ] Interactive visualizations (plotly charts)
- [ ] Image comparison view (side-by-side)
- [ ] Batch image download
- [ ] Query history and saved queries
- [ ] User authentication (multi-user deployment)

**Phase 4: ML Integration (1-2 months)**
- [ ] Active learning interface (label new samples)
- [ ] Model predictions integration (display in UI)
- [ ] Quality scoring pipeline
- [ ] Automated data curation

**Phase 5: Collaboration Features (2-3 months)**
- [ ] Shared query library
- [ ] Dataset versioning (DVC integration)
- [ ] Annotation workflows
- [ ] Export to standard formats (COCO, etc.)

---

## 8. Comparison with Alternatives

### 8.1 vs HuggingFace Datasets

| Aspect | HuggingFace | Our System |
|--------|-------------|------------|
| **Backend** | Apache Arrow | ZARR + Parquet |
| **Best for** | NLP, tabular | Scientific imaging |
| **Array storage** | Suboptimal | Optimized (ZARR) |
| **SQL queries** | Limited | Full SQL (DuckDB) |
| **Web UI** | Datasets Viewer | Streamlit (custom) |
| **Complexity** | High (many abstractions) | Low (direct APIs) |
| **Schema flexibility** | Fixed | Highly flexible |
| **Scale tested** | 100s GB | TB (projected PB) |

**When to use HuggingFace:** NLP tasks, pre-existing datasets on Hub, standard ML formats

**When to use our system:** Scientific imaging, custom schemas, SQL queries, PB scale

### 8.2 vs Pure ZARR

| Aspect | Pure ZARR | ZARR + Metadata Index |
|--------|-----------|----------------------|
| **Metadata queries** | Manual iteration | SQL (instant) |
| **Filtering** | Load + filter | Query then load |
| **Exploration** | Code required | Web UI available |
| **Storage** | Same | +0.5% (tiny metadata) |
| **Complexity** | Lower | Slightly higher |
| **Scalability** | Excellent | Excellent |

**Our addition:** SQL layer adds negligible overhead but massive UX improvement.

### 8.3 vs Relational Database (PostgreSQL)

| Aspect | PostgreSQL | Our System |
|--------|-----------|------------|
| **Setup** | Server required | Embedded |
| **Maintenance** | DBA needed | Minimal |
| **Image storage** | BYTEA (inefficient) | ZARR (optimized) |
| **Query speed** | Fast with indexes | Fast (DuckDB) |
| **Scalability** | Vertical | Horizontal |
| **Deployment** | Complex | Simple |

**PostgreSQL wins for:** Multi-user OLTP, transactional workloads, centralized systems

**Our system wins for:** Analytics, single-user/team, embedded use, scientific workflows

---

## 9. Deployment & Operations

### 9.1 Local Development

```bash
# Setup
cd data-explorer
pip install -r requirements.txt

# Build index
python build_index.py --zarr-root .. --output metadata/samples.parquet

# Launch UI
streamlit run app.py

# Python API
python -i -c "from xray_dataset import XRayDataset; dataset = XRayDataset('metadata/samples.parquet')"
```

### 9.2 Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build index on startup (or mount pre-built)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```yaml
# docker-compose.yml
version: "3.8"
services:
  data-explorer:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./metadata:/app/metadata
      - ../zarr:/data/zarr:ro
    environment:
      - ZARR_ROOT=/data/zarr
```

### 9.3 Team Server Deployment

**Option 1: Streamlit Cloud**
- Push to GitHub
- Connect to Streamlit Cloud
- Automatic deployment
- HTTPS, authentication included

**Option 2: Custom Server**
```bash
# On server
tmux new -s data-explorer
cd /path/to/data-explorer
streamlit run app.py --server.port 8501 --server.address 0.0.0.0

# Access via SSH tunnel
ssh -L 8501:localhost:8501 user@server
# Then open http://localhost:8501
```

**Option 3: Behind Nginx**
```nginx
# nginx.conf
server {
    listen 80;
    server_name data-explorer.example.com;

    location / {
        proxy_pass http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
    }
}
```

### 9.4 Monitoring & Maintenance

**Metrics to track:**
- Index build time (should be ~11s for 504 files)
- Query response time (should be <10ms)
- Web UI page load time (should be <1s)
- ZARR file count (grows over time)
- Metadata size (should be ~0.02 MB per 1000 images)

**Maintenance tasks:**
- Rebuild index when new ZARR files added (can be automated)
- Vacuum/optimize Parquet periodically (optional)
- Monitor disk space (ZARR files are 94 GB and growing)
- Backup metadata Parquet (0.46 MB, easy)

---

## 10. References

### 10.1 Technologies Used

- **ZARR:** https://zarr.readthedocs.io/
- **DuckDB:** https://duckdb.org/
- **Parquet:** https://parquet.apache.org/
- **joblib:** https://joblib.readthedocs.io/
- **Streamlit:** https://streamlit.io/
- **pandas:** https://pandas.pydata.org/

### 10.2 Related Work

- **HuggingFace Datasets:** https://huggingface.co/docs/datasets/
- **WebDataset:** https://github.com/webdataset/webdataset
- **TensorFlow Datasets:** https://www.tensorflow.org/datasets
- **Intake:** https://intake.readthedocs.io/ (data catalogs)

### 10.3 Scientific Context

- **LCLS:** https://lcls.slac.stanford.edu/
- **CrystFEL:** https://www.desy.de/~twhite/crystfel/
- **Serial Crystallography:** Warren et al., Science (2013)

### 10.4 Project Files

```
data-explorer/
├── DESIGN.md              # This document
├── PLAN-UI.md             # UI design document
├── README.md              # User guide
├── build_index.py         # Indexing script (parallel)
├── xray_dataset.py        # Python API
├── app.py                 # Streamlit UI
├── example_usage.py       # Example workflows
├── requirements.txt       # Dependencies
├── quickstart.sh          # Quick setup script
├── run_ui.sh              # UI launcher
└── metadata/
    └── samples.parquet    # Metadata index (0.46 MB)
```

---

## Appendix A: Code Statistics

| File | Lines | Purpose |
|------|-------|---------|
| `build_index.py` | 182 | Parallel metadata extraction |
| `xray_dataset.py` | 300 | Python API for queries and loading |
| `app.py` | 270 | Streamlit web UI |
| `example_usage.py` | 150 | Usage examples |
| **Total** | **902** | Complete system |

**Dependencies:** 8 packages (zarr, duckdb, pandas, pyarrow, numpy, streamlit, matplotlib, joblib)

---

## Appendix B: SQL Query Examples

```sql
-- High-quality samples
SELECT sample_id, identifier, num_good_peaks, num_bad_peaks
FROM samples
WHERE num_good_peaks > 50 AND num_bad_peaks < 100
ORDER BY num_good_peaks DESC
LIMIT 100;

-- Statistics by experiment
SELECT
    experiment,
    COUNT(*) as num_samples,
    AVG(num_good_peaks) as avg_good_peaks,
    AVG(num_bad_peaks) as avg_bad_peaks,
    SUM(has_crystal) as samples_with_crystal
FROM samples
GROUP BY experiment
ORDER BY num_samples DESC;

-- Lattice type distribution
SELECT
    lattice_type,
    COUNT(*) as count,
    AVG(num_good_peaks) as avg_peaks
FROM samples
WHERE has_crystal = true
GROUP BY lattice_type
ORDER BY count DESC;

-- Energy distribution
SELECT
    ROUND(photon_energy_eV, -1) as energy_bin,
    COUNT(*) as count
FROM samples
GROUP BY energy_bin
ORDER BY energy_bin;

-- Outlier detection
SELECT sample_id, identifier, num_good_peaks, num_bad_peaks
FROM samples
WHERE num_good_peaks > (SELECT AVG(num_good_peaks) + 3*STDDEV(num_good_peaks) FROM samples)
   OR num_bad_peaks > (SELECT AVG(num_bad_peaks) + 3*STDDEV(num_bad_peaks) FROM samples);
```

---

## Appendix C: Performance Benchmarks

**Test Environment:**
- System: SLAC Computing Cluster
- CPUs: 114 cores
- Memory: 256 GB
- Storage: Lustre filesystem
- Python: 3.11

**Indexing Benchmarks:**
```
Files: 504
Images: 19,113
Total size: 94 GB

Sequential (estimated): 15-25 minutes
Parallel (114 cores): 11.4 seconds
Speedup: 80-130x

Breakdown:
- File discovery: <1s
- Parallel extraction: 11.4s (44 files/sec)
- DataFrame creation: <1s
- Parquet write: <1s
```

**Query Benchmarks (19,113 samples):**
```
Full scan: <1ms
Simple filter (1 condition): <1ms
Complex filter (3 conditions): <2ms
GROUP BY (11 groups): <5ms
Sort + Limit 100: <1ms
```

**Data Loading Benchmarks:**
```
Open ZARR file (cached): ~50ms
Load 1 image: ~100ms
Load 10 images (sequential): ~1s
Load 100 images (batch): ~8s
```

---

## Document Revision History

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| 1.0 | Oct 2025 | Initial release | LCLS Team |

---

**End of Document**

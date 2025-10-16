# Minimal Data Explorer UI - X-ray Diffraction Dataset
## "Poor Man's Version" - Practical Design Document

---

## Executive Summary

This document outlines a **minimal but functional** web UI for exploring X-ray diffraction datasets. Unlike the full Hugging Face implementation, this version focuses on **essential features only**, leveraging the existing `XRayDataset` API we've already built.

**Design Philosophy:**
- ✅ Leverage existing code (XRayDataset, DuckDB, Parquet)
- ✅ Minimal tech stack (single-page app, no build complexity)
- ✅ Domain-specific (X-ray diffraction, not general-purpose)
- ✅ Fast to implement (~1-2 days)
- ✅ Easy to deploy (single Python process)

**Target Users:** Scientists exploring X-ray diffraction data interactively

---

## 1. Simplified Architecture

### 1.1 Two-Panel Layout (Not Three)

We simplify HuggingFace's three-panel layout to two panels:

```
┌─────────────────────────────────────────────────────────────┐
│  Header: Dataset Stats, Quick Filters                      │
├───────────────────────────┬─────────────────────────────────┤
│   Main Content            │   Right Panel                   │
│   (Data Table + Preview)  │   (SQL Query)                   │
│                           │                                 │
│ [Filter Chips]            │ [SQL Editor]                    │
│ [Data Table]              │ [Run Query Button]              │
│ [Pagination]              │ [Query Templates Dropdown]      │
│                           │ [Results Preview]               │
│ [Image Preview on Click]  │                                 │
│                           │                                 │
└───────────────────────────┴─────────────────────────────────┘
```

**Why two panels?**
- Left sidebar not needed - metadata is in table columns
- Simpler to implement
- More screen space for data table

### 1.2 Tech Stack (Minimal)

**Backend:**
- FastAPI (Python) - already have this ecosystem
- XRayDataset class (reuse what we built!)
- DuckDB + Parquet (already working)
- No separate database needed

**Frontend:**
- **HTML + Vanilla JS** (no build step!) OR
- **Streamlit** (even simpler - Python only!) ← RECOMMENDED

**Deployment:**
- Single Python process
- Runs on localhost initially
- Can dockerize later if needed

---

## 2. Implementation Options

### Option A: Streamlit (RECOMMENDED - Fastest to Build)

**Pros:**
- ✅ Pure Python (no JavaScript needed)
- ✅ Built-in UI components (tables, buttons, text inputs)
- ✅ Auto-refreshing
- ✅ Can integrate with our XRayDataset directly
- ✅ Interactive widgets (filters, pagination)
- ✅ Can display images inline
- ✅ ~100 lines of code for full UI

**Cons:**
- ❌ Less customizable than custom React app
- ❌ Slight performance overhead for very large datasets
- ❌ Single-user by default (but fine for exploration)

**Estimated time:** 2-4 hours

### Option B: FastAPI + HTML/JS + Monaco Editor

**Pros:**
- ✅ Full control over UI
- ✅ Can look more polished
- ✅ Monaco editor for SQL (syntax highlighting)
- ✅ Multi-user capable

**Cons:**
- ❌ More code to write (~500-1000 lines)
- ❌ Need to write JavaScript
- ❌ More complex deployment

**Estimated time:** 1-2 days

---

## 3. Recommended Approach: Streamlit UI

Given your needs and existing code, **Streamlit is the best bang-for-buck**.

### 3.1 Streamlit UI Structure

```python
# data-explorer/app.py
import streamlit as st
from xray_dataset import XRayDataset
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(layout="wide", page_title="X-ray Data Explorer")

# Initialize dataset
@st.cache_resource
def load_dataset():
    return XRayDataset('metadata/samples.parquet', zarr_root='..')

dataset = load_dataset()

# Header
st.title("X-ray Diffraction Data Explorer")
stats = dataset.stats()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Samples", f"{stats['total_samples']:,}")
col2.metric("Experiments", stats['experiments'])
col3.metric("With Crystal", f"{stats['samples_with_crystal']:,}")
col4.metric("Avg Good Peaks", f"{stats['peak_stats']['avg_good_peaks_per_image']:.1f}")

# Layout: Main content + SQL panel
main_col, sql_col = st.columns([2, 1])

with main_col:
    st.subheader("Data Table")

    # Quick filters
    with st.expander("Quick Filters", expanded=True):
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            min_good_peaks = st.number_input("Min Good Peaks", 0, 200, 0)
        with filter_col2:
            max_bad_peaks = st.number_input("Max Bad Peaks", 0, 1000, 1000)
        with filter_col3:
            has_crystal = st.checkbox("Has Crystal", value=False)

    # Apply filters
    query_parts = []
    if min_good_peaks > 0:
        query_parts.append(f"num_good_peaks >= {min_good_peaks}")
    if max_bad_peaks < 1000:
        query_parts.append(f"num_bad_peaks <= {max_bad_peaks}")
    if has_crystal:
        query_parts.append("has_crystal = true")

    if query_parts:
        filtered_data = dataset.query(" AND ".join(query_parts))
    else:
        filtered_data = dataset.to_dataframe()

    st.write(f"Showing {len(filtered_data)} samples")

    # Display table
    display_cols = ['sample_id', 'identifier', 'num_good_peaks', 'num_bad_peaks',
                    'has_crystal', 'lattice_type', 'photon_energy_eV']
    st.dataframe(filtered_data[display_cols], use_container_width=True, height=400)

    # Image preview
    if st.button("Preview Selected Samples"):
        sample_ids = filtered_data['sample_id'].head(4).tolist()
        data = dataset.get_samples(sample_ids, load_labels=True)

        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        for idx, ax in enumerate(axes.flat):
            if idx < len(data['images']):
                ax.imshow(data['images'][idx], cmap='gray')
                ax.set_title(f"Sample {sample_ids[idx]}")
                ax.axis('off')
        st.pyplot(fig)

with sql_col:
    st.subheader("SQL Query")

    # Query templates
    templates = {
        "High Quality Samples": "SELECT * FROM samples WHERE num_good_peaks > 50 AND num_bad_peaks < 100 LIMIT 20",
        "Tetragonal Crystals": "SELECT * FROM samples WHERE lattice_type = 'tetragonal' LIMIT 20",
        "Peak Statistics by Experiment": "SELECT experiment, AVG(num_good_peaks) as avg_peaks, COUNT(*) as count FROM samples GROUP BY experiment",
        "Top 20 by Good Peaks": "SELECT * FROM samples ORDER BY num_good_peaks DESC LIMIT 20"
    }

    selected_template = st.selectbox("Query Templates", ["Custom"] + list(templates.keys()))

    if selected_template == "Custom":
        default_query = "SELECT * FROM samples LIMIT 20"
    else:
        default_query = templates[selected_template]

    # SQL editor (text area)
    sql_query = st.text_area("SQL Query", default_query, height=200)

    if st.button("Run Query", type="primary"):
        try:
            results = dataset.query(sql_query)
            st.success(f"Query returned {len(results)} rows")
            st.dataframe(results, use_container_width=True, height=300)

            # Download results
            csv = results.to_csv(index=False)
            st.download_button(
                "Download Results (CSV)",
                csv,
                "query_results.csv",
                "text/csv"
            )
        except Exception as e:
            st.error(f"Query failed: {e}")
```

### 3.2 Key Features

**Implemented:**
1. ✅ Dataset statistics dashboard
2. ✅ Quick filters (good peaks, bad peaks, crystal filter)
3. ✅ Data table view with pagination
4. ✅ SQL query editor
5. ✅ Query templates (common queries)
6. ✅ Image preview (displays actual diffraction images)
7. ✅ CSV export

**Not Implemented (but easy to add):**
- Advanced visualizations (histograms, scatter plots)
- Query history (can add with session state)
- Multi-sample comparison
- Authentication (not needed for single-user)

---

## 4. Directory Structure

```
data-explorer/
├── app.py                  # Streamlit UI (new)
├── xray_dataset.py         # API class (already exists)
├── build_index.py          # Indexing script (already exists)
├── requirements.txt        # Add streamlit
├── metadata/
│   └── samples.parquet     # Dataset index
└── README.md
```

---

## 5. Installation & Usage

### 5.1 Setup

```bash
cd data-explorer

# Install dependencies
pip install streamlit matplotlib

# Already have: zarr, duckdb, pandas, numpy

# Build index if not done
python build_index.py --zarr-root .. --output metadata/samples.parquet
```

### 5.2 Run UI

```bash
streamlit run app.py
```

Opens browser at `http://localhost:8501`

---

## 6. Alternative: FastAPI + Simple HTML

If you want a more traditional web app (not Streamlit), here's the minimal structure:

### 6.1 Backend (FastAPI)

```python
# api_server.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from xray_dataset import XRayDataset
import numpy as np

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"])

# Initialize dataset
dataset = XRayDataset('metadata/samples.parquet', zarr_root='..')

class QueryRequest(BaseModel):
    sql: str

@app.get("/api/stats")
async def get_stats():
    return dataset.stats()

@app.get("/api/data")
async def get_data(page: int = 1, limit: int = 20):
    df = dataset.to_dataframe()
    start = (page - 1) * limit
    end = start + limit
    return {
        "data": df.iloc[start:end].to_dict(orient='records'),
        "total": len(df),
        "page": page,
        "limit": limit
    }

@app.post("/api/query")
async def execute_query(request: QueryRequest):
    try:
        results = dataset.query(request.sql)
        return {"data": results.to_dict(orient='records')}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/samples/{sample_id}/image")
async def get_image(sample_id: int):
    data = dataset.get_samples([sample_id], load_labels=False)
    # Convert to base64 or serve directly
    return {"image": data['images'][0].tolist()}

# Serve static HTML
app.mount("/", StaticFiles(directory="static", html=True), name="static")
```

### 6.2 Frontend (Simple HTML + JS)

```html
<!-- static/index.html -->
<!DOCTYPE html>
<html>
<head>
    <title>X-ray Data Explorer</title>
    <script src="https://cdn.jsdelivr.net/npm/axios/dist/axios.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; }
        .container { display: flex; gap: 20px; }
        .main { flex: 2; }
        .sidebar { flex: 1; }
        table { width: 100%; border-collapse: collapse; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #4CAF50; color: white; }
        textarea { width: 100%; height: 200px; font-family: monospace; }
        button { background-color: #4CAF50; color: white; padding: 10px 20px; border: none; cursor: pointer; }
        button:hover { background-color: #45a049; }
    </style>
</head>
<body>
    <h1>X-ray Diffraction Data Explorer</h1>
    <div id="stats"></div>

    <div class="container">
        <div class="main">
            <h2>Data Table</h2>
            <div id="table"></div>
            <div id="pagination"></div>
        </div>

        <div class="sidebar">
            <h2>SQL Query</h2>
            <textarea id="sqlEditor">SELECT * FROM samples LIMIT 20</textarea>
            <button onclick="runQuery()">Run Query</button>
            <div id="results"></div>
        </div>
    </div>

    <script>
        async function loadStats() {
            const res = await axios.get('/api/stats');
            document.getElementById('stats').innerHTML = `
                Total: ${res.data.total_samples} |
                Experiments: ${res.data.experiments} |
                With Crystal: ${res.data.samples_with_crystal}
            `;
        }

        async function loadData(page = 1) {
            const res = await axios.get(`/api/data?page=${page}&limit=20`);
            const data = res.data.data;

            let html = '<table><tr><th>ID</th><th>Identifier</th><th>Good Peaks</th><th>Bad Peaks</th><th>Crystal</th></tr>';
            data.forEach(row => {
                html += `<tr>
                    <td>${row.sample_id}</td>
                    <td>${row.identifier}</td>
                    <td>${row.num_good_peaks}</td>
                    <td>${row.num_bad_peaks}</td>
                    <td>${row.has_crystal}</td>
                </tr>`;
            });
            html += '</table>';
            document.getElementById('table').innerHTML = html;
        }

        async function runQuery() {
            const sql = document.getElementById('sqlEditor').value;
            try {
                const res = await axios.post('/api/query', { sql });
                document.getElementById('results').innerHTML =
                    `<p>Returned ${res.data.data.length} rows</p>`;
            } catch (err) {
                document.getElementById('results').innerHTML =
                    `<p style="color:red">Error: ${err.response?.data?.detail}</p>`;
            }
        }

        // Load on page load
        loadStats();
        loadData();
    </script>
</body>
</html>
```

---

## 7. Feature Comparison

| Feature | HuggingFace | Streamlit (Ours) | FastAPI+HTML (Ours) |
|---------|-------------|------------------|---------------------|
| Implementation Time | Weeks | 2-4 hours | 1-2 days |
| Code Lines | ~5000+ | ~150 | ~500 |
| SQL Queries | ✅ | ✅ | ✅ |
| Query Templates | ✅ | ✅ | ✅ |
| Data Table | ✅ | ✅ | ✅ |
| Image Preview | ✅ | ✅ | ✅ (with work) |
| AI Query Assistant | ✅ | ❌ (future) | ❌ (future) |
| Community Queries | ✅ | ❌ | ❌ |
| Authentication | ✅ | ❌ | ✅ (add JWT) |
| Monaco Editor | ✅ | ❌ (textarea) | ✅ (can add) |
| Deployment | Complex | Single command | Docker |
| Dependencies | Many | Few | Medium |

---

## 8. Recommended Implementation Plan

### Phase 1: Streamlit Prototype (2-4 hours)

**Goals:**
- Working UI with filters and SQL queries
- Image preview capability
- Export functionality

**Steps:**
1. Create `app.py` with basic layout
2. Add quick filters (good/bad peaks, crystal filter)
3. Add SQL query panel with templates
4. Add image preview section
5. Test with existing metadata

**Deliverable:** Functional UI for exploring 19k samples

### Phase 2: Enhancements (if needed, 1-2 days)

**Optional features:**
- Query history (Streamlit session state)
- Advanced visualizations (matplotlib/plotly charts)
- Multi-sample comparison view
- Peak distribution histograms
- Export to training subset CSV

### Phase 3: Production (if needed, 1 day)

**For wider team use:**
- Containerize with Docker
- Add authentication (Streamlit auth or FastAPI JWT)
- Deploy to shared server
- Add logging and monitoring

---

## 9. Key Differences from HuggingFace

**What We Keep:**
- ✅ SQL query interface (core value)
- ✅ Data table with pagination
- ✅ Query templates
- ✅ Statistics dashboard
- ✅ Domain-specific (not generic)

**What We Simplify:**
- 🔄 2 panels instead of 3 (no left sidebar)
- 🔄 Streamlit instead of React (faster to build)
- 🔄 Text area instead of Monaco editor (simpler)
- 🔄 No AI query assistant (can add later)
- 🔄 No community features (single team)

**What We Add (domain-specific):**
- ✅ Image preview (diffraction images)
- ✅ Peak-specific filters
- ✅ Crystal structure filters
- ✅ Export training subsets
- ✅ Integrated with ZARR data loading

---

## 10. Success Metrics

**Minimal success criteria:**
1. Can filter samples by peak counts
2. Can run custom SQL queries
3. Can preview diffraction images
4. Can export filtered results to CSV
5. Takes <5 minutes to learn for new users

**That's it! Keep it simple.**

---

## 11. Next Steps

1. **Choose approach:** Streamlit (recommended) or FastAPI+HTML
2. **Implement Phase 1:** Basic UI with filters and queries
3. **Test with team:** Get feedback on UX
4. **Iterate:** Add features based on actual usage
5. **Scale:** Deploy if needed for team access

---

## Appendix A: Streamlit Query Templates

```python
# Query templates for X-ray diffraction data
QUERY_TEMPLATES = {
    "High Quality Samples": """
        SELECT sample_id, identifier, num_good_peaks, num_bad_peaks, lattice_type
        FROM samples
        WHERE num_good_peaks > 50 AND num_bad_peaks < 100
        ORDER BY num_good_peaks DESC
        LIMIT 20
    """,

    "Tetragonal Crystals": """
        SELECT sample_id, identifier, num_good_peaks, lattice_type, centering
        FROM samples
        WHERE lattice_type = 'tetragonal' AND has_crystal = true
        LIMIT 20
    """,

    "Peak Statistics by Experiment": """
        SELECT
            experiment,
            COUNT(*) as num_samples,
            AVG(num_good_peaks) as avg_good_peaks,
            AVG(num_bad_peaks) as avg_bad_peaks,
            SUM(has_crystal) as samples_with_crystal
        FROM samples
        GROUP BY experiment
        ORDER BY num_samples DESC
    """,

    "Energy Distribution": """
        SELECT
            photon_energy_eV,
            COUNT(*) as count
        FROM samples
        GROUP BY photon_energy_eV
        ORDER BY photon_energy_eV
    """,

    "Top Samples by Peaks": """
        SELECT
            sample_id,
            identifier,
            num_good_peaks,
            num_bad_peaks,
            experiment
        FROM samples
        ORDER BY num_good_peaks DESC
        LIMIT 50
    """,

    "Training Subset Selection": """
        SELECT sample_id, identifier, num_good_peaks
        FROM samples
        WHERE has_crystal = true
          AND num_good_peaks > 20
          AND num_bad_peaks < 300
        ORDER BY num_good_peaks DESC
    """
}
```

---

## Appendix B: Running Commands

```bash
# Streamlit version
cd data-explorer
streamlit run app.py --server.port 8501

# FastAPI version
cd data-explorer
pip install fastapi uvicorn
uvicorn api_server:app --reload --port 8000

# Access
# Streamlit: http://localhost:8501
# FastAPI: http://localhost:8000
```

---

## Summary: Why This Approach Works

1. **Leverages existing code** - Uses XRayDataset we already built
2. **Minimal complexity** - Streamlit = ~150 lines of Python
3. **Fast to implement** - 2-4 hours for working prototype
4. **Domain-specific** - Tailored to X-ray diffraction workflows
5. **Easy to extend** - Add features incrementally as needed
6. **No build step** - Pure Python, no npm/webpack/babel
7. **Scalable** - DuckDB handles queries on billions of rows

**Trade-off:** Less polished than HuggingFace, but 100x faster to build and maintain.

This is the "poor man's version" that actually gets used, not the fancy version that takes months to build! 🚀

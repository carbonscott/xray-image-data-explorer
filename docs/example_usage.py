#!/usr/bin/env python3
"""
Example usage of XRayDataset for querying and loading X-ray diffraction data.

This demonstrates the HuggingFace-like interface for exploring XFEL datasets.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from xray_dataset import XRayDataset
import numpy as np


def main():
    """Run example queries and data loading."""

    print("=" * 70)
    print("XRayDataset Example Usage")
    print("=" * 70)

    # Initialize dataset
    print("\n1. Loading dataset...")
    dataset = XRayDataset(
        metadata_path='metadata/samples.parquet',
        zarr_root='..'
    )
    print(f"   {dataset}")
    print(f"   Total samples: {len(dataset):,}")

    # Dataset statistics
    print("\n2. Dataset Statistics")
    print("-" * 70)
    stats = dataset.stats()
    print(f"   Total samples: {stats['total_samples']:,}")
    print(f"   Experiments: {stats['experiments']}")
    print(f"   Runs: {stats['runs']}")
    print(f"   Samples with crystal: {stats['samples_with_crystal']:,} ({stats['crystal_percentage']:.1f}%)")
    print(f"\n   Peak statistics:")
    print(f"     Total good peaks: {stats['peak_stats']['total_good_peaks']:,}")
    print(f"     Total bad peaks: {stats['peak_stats']['total_bad_peaks']:,}")
    print(f"     Avg good peaks/image: {stats['peak_stats']['avg_good_peaks_per_image']:.1f}")
    print(f"     Avg bad peaks/image: {stats['peak_stats']['avg_bad_peaks_per_image']:.1f}")

    if 'lattice_types' in stats:
        print(f"\n   Lattice types:")
        for lattice_type, count in list(stats['lattice_types'].items())[:5]:
            print(f"     {lattice_type}: {count}")

    print(f"\n   Top experiments:")
    for exp, count in list(stats['experiments_breakdown'].items())[:5]:
        print(f"     {exp}: {count} samples")

    # Preview samples
    print("\n3. Preview: First 5 samples")
    print("-" * 70)
    preview = dataset.head(5)
    print(preview[['sample_id', 'identifier', 'num_good_peaks', 'num_bad_peaks',
                   'has_crystal', 'lattice_type']].to_string())

    # Example 1: SQL query
    print("\n4. SQL Query: High-quality samples (>50 good peaks, <100 bad peaks)")
    print("-" * 70)
    high_quality = dataset.query("""
        SELECT sample_id, identifier, num_good_peaks, num_bad_peaks, lattice_type
        FROM samples
        WHERE num_good_peaks > 50 AND num_bad_peaks < 100
        ORDER BY num_good_peaks DESC
        LIMIT 10
    """)
    print(f"   Found {len(high_quality)} high-quality samples")
    if len(high_quality) > 0:
        print(high_quality.to_string())

    # Example 2: Pythonic filtering
    print("\n5. Pythonic Filter: Tetragonal crystals")
    print("-" * 70)
    tetragonal = dataset.filter(lattice_type='tetragonal')
    print(f"   Found {len(tetragonal)} tetragonal samples")
    if len(tetragonal) > 0:
        print(tetragonal[['sample_id', 'identifier', 'num_good_peaks', 'lattice_type']].head(10).to_string())

    # Example 3: Complex filtering
    print("\n6. Complex Filter: High-quality tetragonal with many peaks")
    print("-" * 70)
    complex_filter = dataset.filter(
        lattice_type='tetragonal',
        num_good_peaks__gt=30,
        num_bad_peaks__lt=200,
        has_crystal=True
    )
    print(f"   Found {len(complex_filter)} samples matching criteria")
    if len(complex_filter) > 0:
        print(complex_filter[['sample_id', 'identifier', 'num_good_peaks', 'num_bad_peaks']].head(10).to_string())

    # Example 4: Load actual data
    print("\n7. Loading Actual Data: First 3 samples")
    print("-" * 70)
    sample_ids = [0, 1, 2]
    data = dataset.get_samples(sample_ids)

    if 'images' in data:
        print(f"   Images shape: {data['images'].shape}")
        print(f"   Images dtype: {data['images'].dtype}")
        print(f"   Images range: [{data['images'].min():.2f}, {data['images'].max():.2f}]")

    if 'labels' in data:
        print(f"   Labels shape: {data['labels'].shape}")
        print(f"   Labels dtype: {data['labels'].dtype}")
        print(f"   Unique labels: {np.unique(data['labels'])}")

    # Example 5: Query + Load workflow
    print("\n8. Query-then-Load Workflow")
    print("-" * 70)
    print("   Finding samples with 40-60 good peaks...")

    results = dataset.filter(num_good_peaks__gte=40, num_good_peaks__lte=60)
    print(f"   Found {len(results)} samples")

    if len(results) > 0:
        # Load first 5 samples
        sample_ids = results['sample_id'].head(5).tolist()
        print(f"   Loading data for samples: {sample_ids}")

        data = dataset.get_samples(sample_ids, load_images=True, load_labels=True)
        print(f"   Loaded {len(data['images'])} images with shape {data['images'][0].shape}")

    # Example 6: Export subset for training
    print("\n9. Export Subset for Training")
    print("-" * 70)
    training_samples = dataset.filter(
        has_crystal=True,
        num_good_peaks__gt=20
    )
    print(f"   Selected {len(training_samples)} samples for training")
    print(f"   Can export sample_ids to CSV for dataloader:")
    print(f"     sample_ids = {training_samples['sample_id'].tolist()[:10]}...")

    # Save to CSV
    output_csv = 'training_subset.csv'
    training_samples.to_csv(output_csv, index=False)
    print(f"   Saved to {output_csv}")

    print("\n" + "=" * 70)
    print("Example completed!")
    print("=" * 70)
    print("\nNext steps:")
    print("  - Modify queries to explore your data")
    print("  - Create custom training subsets")
    print("  - Integrate with PyTorch DataLoader")
    print("  - Scale to full PB-scale dataset")


if __name__ == '__main__':
    main()

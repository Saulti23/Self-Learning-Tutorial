#!/usr/bin/env python3
"""
Download IU-CXR dataset from Kaggle.

This script downloads the Indiana University Chest X-ray dataset using the Kaggle API.
It requires kaggle.json credentials in the project root.
"""

import os
import sys
import shutil
from pathlib import Path
import kaggle


def download_iu_cxr(output_dir="data/iu_cxr"):
    """
    Download IU-CXR dataset from Kaggle.
    
    Args:
        output_dir: Directory to save the dataset
    """
    # Setup paths
    project_root = Path(__file__).parent.parent
    output_path = project_root / output_dir
    
    print("=" * 60)
    print("Downloading IU-CXR Dataset from Kaggle")
    print("=" * 60)
    
    # Check for Kaggle credentials (try both default location and project root)
    kaggle_json = project_root / "kaggle.json"
    default_kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    
    # Use default location if project root doesn't have it
    if not kaggle_json.exists() and default_kaggle_json.exists():
        print(f"✓ Found Kaggle credentials in default location: {default_kaggle_json}")
        # Kaggle API will automatically find credentials in ~/.kaggle/
    elif kaggle_json.exists():
        print(f"✓ Found Kaggle credentials: {kaggle_json}")
        # Set environment variable to use project root credentials
        os.environ['KAGGLE_CONFIG_DIR'] = str(project_root)
    else:
        print("ERROR: kaggle.json not found!")
        print("Please place your Kaggle API credentials in one of these locations:")
        print(f"  1. {default_kaggle_json}")
        print(f"  2. {kaggle_json}")
        print("\nGet credentials from: https://www.kaggle.com/settings")
        sys.exit(1)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {output_path.absolute()}")
    
    # Download dataset
    dataset_name = "raddar/chest-xrays-indiana-university"
    print(f"\nDownloading dataset: {dataset_name}")
    print("This may take a few minutes...")
    
    try:
        kaggle.api.dataset_download_files(
            dataset_name,
            path=str(output_path / "raw"),
            unzip=True
        )
        print("✓ Download complete!")
        
    except Exception as e:
        print(f"ERROR: Failed to download dataset: {e}")
        sys.exit(1)
    
    # Verify downloaded files
    raw_dir = output_path / "raw"
    if raw_dir.exists():
        print(f"\nDownloaded files to: {raw_dir}")
        files = list(raw_dir.glob("*"))
        print(f"Found {len(files)} files/directories")
        for item in sorted(files)[:10]:  # Show first 10
            print(f"  - {item.name}")
        if len(files) > 10:
            print(f"  ... and {len(files) - 10} more")
    
    # Create subdirectories for organization
    png_dir = output_path / "png"
    reports_dir = output_path / "reports_xml"
    
    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print("1. Run: python scripts/parse_iu_cxr_xml.py")
    print("2. Then run: bash scripts/label_with_chexpert.sh")
    print("3. Finally: python scripts/build_triage_labels.py")
    print("\nData structure:")
    print(f"  {output_path}/")
    print(f"  {raw_dir}/            <- Raw Kaggle download")
    print(f"  {png_dir}/            <- PNG images (will be created)")
    print(f"  {reports_dir}/        <- XML reports (will be created)")


if __name__ == "__main__":
    download_iu_cxr()


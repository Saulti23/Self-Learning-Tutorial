#!/usr/bin/env python3
"""
Parse IU-CXR dataset from CSV files.

This script reads the Kaggle CSV format and creates paired data.
The Kaggle IU-CXR dataset provides:
- indiana_projections.csv: Image filenames and projections
- indiana_reports.csv: Full radiology reports with all sections
"""

import pandas as pd
import os
from pathlib import Path


def clean_text(txt):
    """Clean and normalize text."""
    if pd.isna(txt) or txt is None:
        return ""
    txt = str(txt).strip()
    # Remove "XXX" markers that are redacted text
    txt = txt.replace("XXXX", "")
    return txt


def main():
    """Parse CSV files and create paired dataset."""
    # Setup paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "iu_cxr" / "raw"
    
    print("=" * 60)
    print("Parsing IU-CXR CSV Dataset")
    print("=" * 60)
    
    # Load CSV files
    projections_file = data_dir / "indiana_projections.csv"
    reports_file = data_dir / "indiana_reports.csv"
    
    if not projections_file.exists():
        print(f"ERROR: {projections_file} not found!")
        return
    
    if not reports_file.exists():
        print(f"ERROR: {reports_file} not found!")
        return
    
    print("Loading CSV files...")
    projections_df = pd.read_csv(projections_file)
    reports_df = pd.read_csv(reports_file)
    
    print(f"✓ Loaded {len(projections_df)} projections")
    print(f"✓ Loaded {len(reports_df)} reports")
    
    # Clean report text
    for col in ["indication", "comparison", "findings", "impression"]:
        reports_df[col] = reports_df[col].apply(clean_text)
    
    # Merge projections with reports
    print("\nMerging images with reports...")
    
    # Create pairs
    rows = []
    for idx, proj in projections_df.iterrows():
        uid = proj["uid"]
        filename = proj["filename"]
        projection = proj["projection"]
        
        # Find matching report
        report = reports_df[reports_df["uid"] == uid]
        
        if len(report) == 0:
            continue
        
        report = report.iloc[0]
        
        # Check if image file exists
        img_path = data_dir / "images" / filename
        
        # If not in images/, try normalized images
        if not img_path.exists():
            img_path = data_dir / "images" / "images_normalized" / filename
        
        if not img_path.exists():
            continue
        
        rows.append({
            "report_id": f"{uid}_{filename}",
            "uid": uid,
            "image_path": str(img_path.absolute()),
            "projection": projection,
            "indication": report["indication"],
            "comparison": report["comparison"],
            "findings": report["findings"],
            "impression": report["impression"],
            "original_filename": filename
        })
    
    print(f"✓ Created {len(rows)} image-report pairs")
    
    # Save to CSV
    pairs_df = pd.DataFrame(rows)
    output_file = project_root / "data" / "iu_cxr" / "iu_cxr_pairs.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    pairs_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved to: {output_file}")
    
    # Statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"Total image-report pairs: {len(pairs_df)}")
    print(f"Unique reports: {pairs_df['uid'].nunique()}")
    print(f"Projections per report:")
    print(pairs_df['projection'].value_counts())
    
    print("\nText length statistics:")
    for col in ["indication", "comparison", "findings", "impression"]:
        lengths = pairs_df[col].str.len()
        non_empty = (lengths > 0).sum()
        print(f"  {col:15} - Mean: {lengths.mean():6.1f}, "
              f"Max: {lengths.max():5.0f}, Non-empty: {non_empty:5d}")
    
    print("\n✓ Parsing complete!")
    print("\nNext step: Run CheXpert labeler")
    print("  bash scripts/label_with_chexpert.sh")


if __name__ == "__main__":
    main()


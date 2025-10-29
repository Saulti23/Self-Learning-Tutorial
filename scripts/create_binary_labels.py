#!/usr/bin/env python3
"""
Create binary labels for IU-CXR dataset.

Since we have structured report data, we'll create labels based on:
- Abnormal: Reports with findings indicating pathology
- Normal: Reports with no findings (normal/negative findings)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re


def contains_abnormal(findings, impression):
    """Determine if findings/impression indicate abnormality."""
    text = f"{findings} {impression}".lower()
    
    # Normal indicators (strong negative)
    normal_patterns = [
        r'\bnormal\b',
        r'\bno acute\b',
        r'\bno significant\b',
        r'\bno evidence of\b',
        r'\bwithout\b.*\bevidence',
        r'\bclear\b',
        r'\blungs are clear\b',
        r'\bwithin normal limits\b',
        r'\bwnl\b',
        r'\bunremarkable\b'
    ]
    
    # Abnormal indicators
    abnormal_patterns = [
        r'\bconsolidation\b',
        r'\bopacity\b',
        r'\bopacities\b',
        r'\bpneumonia\b',
        r'\bpleural effusion\b',
        r'\bpneumothorax\b',
        r'\bcardiomegaly\b',
        r'\batelectasis\b',
        r'\bemphysema\b',
        r'\bfibrosis\b',
        r'\bedema\b',
        r'\bcardiomegaly\b',
        r'\bmass\b',
        r'\bnodule\b',
        r'\bnodules\b',
        r'\binfiltrate\b',
        r'\binfiltrates\b',
        r'\bshadowing\b',
        r'\bscarring\b',
        r'\bthickening\b'
    ]
    
    # Check for abnormal patterns
    has_abnormal = any(re.search(pattern, text) for pattern in abnormal_patterns)
    
    # Check for normal patterns (stronger than abnormal for "normal no acute" cases)
    has_normal = any(re.search(pattern, text) for pattern in normal_patterns)
    
    # If text is empty or very short, likely normal
    if len(text.strip()) < 10:
        return 0
    
    # Decision logic: if has both, check context
    if has_abnormal and not has_normal:
        return 1  # Clearly abnormal
    elif has_normal and 'no acute' in text:
        return 0  # Normal
    elif has_abnormal:
        return 1  # Has abnormal findings
    else:
        return 0  # Default to normal if unclear


def main():
    """Create binary labels and splits."""
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "iu_cxr"
    
    print("=" * 60)
    print("Creating Binary Labels")
    print("=" * 60)
    
    # Load pairs
    pairs_file = data_dir / "iu_cxr_pairs.csv"
    if not pairs_file.exists():
        print(f"ERROR: {pairs_file} not found!")
        return
    
    pairs = pd.read_csv(pairs_file)
    print(f"✓ Loaded {len(pairs)} image-report pairs")
    
    # Create binary labels
    print("\nCreating binary labels from findings/impression...")
    
    abnormal = pairs.apply(lambda row: contains_abnormal(row['findings'], row['impression']), axis=1)
    pairs['label_abnormal'] = abnormal.astype(int)
    
    # Statistics
    normal_count = (abnormal == 0).sum()
    abnormal_count = (abnormal == 1).sum()
    print(f"  Normal:  {normal_count:5d} ({normal_count/len(abnormal)*100:.1f}%)")
    print(f"  Abnormal: {abnormal_count:5d} ({abnormal_count/len(abnormal)*100:.1f}%)")
    
    # Create modeling text: Indication + Comparison only (leakage control)
    print("\nCreating modeling text (Indication + Comparison only)...")
    pairs["text_model"] = (pairs["indication"].fillna("") + " " + pairs["comparison"].fillna("")).str.strip()
    
    # Filter out empty text_model samples
    pairs = pairs[pairs["text_model"].str.len() > 0].reset_index(drop=True)
    print(f"✓ After filtering empty text: {len(pairs)} samples")
    
    # Train/val/test split grouped by uid to prevent leakage
    print("\nCreating train/val/test splits (grouped by uid)...")
    
    from sklearn.model_selection import GroupShuffleSplit
    
    # 80% train, 20% temp
    gss1 = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
    train_idx, temp_idx = next(gss1.split(pairs, groups=pairs["uid"]))
    
    train_df = pairs.iloc[train_idx].reset_index(drop=True)
    temp_df = pairs.iloc[temp_idx].reset_index(drop=True)
    
    # 50% val, 50% test from temp
    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=43)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["uid"]))
    
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    
    # Save splits
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        output_file = data_dir / f"{name}.csv"
        df.to_csv(output_file, index=False)
        print(f"\n  {name}.csv: {len(df)} samples")
        
        normal = (df["label_abnormal"] == 0).sum()
        abnormal = (df["label_abnormal"] == 1).sum()
        print(f"    Normal: {normal}, Abnormal: {abnormal}")
    
    # Final summary
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"Total samples:  {len(pairs)}")
    print(f"Train samples:  {len(train_df)} ({len(train_df)/len(pairs)*100:.1f}%)")
    print(f"Val samples:    {len(val_df)} ({len(val_df)/len(pairs)*100:.1f}%)")
    print(f"Test samples:   {len(test_df)} ({len(test_df)/len(pairs)*100:.1f}%)")
    print(f"\nClass distribution:")
    print(f"  Normal:   {normal_count} ({normal_count/len(pairs)*100:.1f}%)")
    print(f"  Abnormal: {abnormal_count} ({abnormal_count/len(pairs)*100:.1f}%)")
    print("\n✓ All splits saved!")
    print("\nNext: Start training with notebooks/02_train_image_baseline.ipynb")


if __name__ == "__main__":
    main()


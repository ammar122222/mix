"""
Download utility for Mixture of Experts 3D Asset Generator.
Downloads all required models from HuggingFace to local cache.

Models:
- stabilityai/TripoSR
- TencentARC/Pixel3D
- microsoft/TRELLIS-2
- tencent/Hunyuan3D-2.1
"""

import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download, login
import argparse


def download_model(model_id, cache_dir, token=None):
    """
    Download a model from HuggingFace.
    
    Args:
        model_id: HuggingFace model ID (e.g., "stabilityai/TripoSR")
        cache_dir: Local directory to store models
        token: HuggingFace API token (optional, for gated models)
    
    Returns:
        Path to downloaded model
    """
    print(f"\n{'='*60}")
    print(f"Downloading: {model_id}")
    print(f"{'='*60}")
    
    try:
        if token:
            login(token=token)
        
        download_path = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            resume_download=True,
            force_download=False,
            local_dir_use_symlinks=False  # Better for Windows
        )
        
        print(f"✓ Successfully downloaded to: {download_path}")
        return download_path
        
    except Exception as e:
        print(f"✗ Error downloading {model_id}: {e}")
        
        # Check if it's an authentication error
        if "401" in str(e) or "Unauthorized" in str(e):
            print("\nThis model may require authentication.")
            print("Please:")
            print("1. Create a HuggingFace account at https://huggingface.co/")
            print("2. Accept the model's terms of service on the model page")
            print("3. Generate an access token at https://huggingface.co/settings/tokens")
            print("4. Run this script with --token YOUR_TOKEN")
        
        return None


def check_model_exists(model_id, cache_dir):
    """Check if a model is already downloaded."""
    model_name = model_id.replace("/", "_")
    model_path = Path(cache_dir) / f"models--{model_name}"
    
    # Also check for alternative naming
    alt_path = Path(cache_dir) / model_name
    
    return model_path.exists() or alt_path.exists()


def main():
    parser = argparse.ArgumentParser(
        description="Download models for 3D Asset Generator"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./models_cache",
        help="Directory to store downloaded models"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace API token (required for some models)"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["all", "tripsr", "pixel3d", "trellis2", "hunyuan3d"],
        default="all",
        help="Which model to download (default: all)"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check which models are downloaded, don't download"
    )
    
    args = parser.parse_args()
    
    # Define models to download
    models = {
        "tripsr": "stabilityai/TripoSR",
        "pixel3d": "TencentARC/Pixel3D",
        "trellis2": "microsoft/TRELLIS-2",
        "hunyuan3d": "tencent/Hunyuan3D-2.1"
    }
    
    # Filter based on argument
    if args.model != "all":
        models = {args.model: models[args.model]}
    
    # Create cache directory
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("3D Asset Generator - Model Downloader")
    print("=" * 60)
    print(f"Cache directory: {cache_dir.absolute()}")
    print(f"Models to download: {list(models.keys())}")
    print()
    
    if args.check_only:
        print("Checking existing models...")
        for name, model_id in models.items():
            exists = check_model_exists(model_id, cache_dir)
            status = "✓ Found" if exists else "✗ Missing"
            print(f"  {status}: {name} ({model_id})")
        return
    
    # Download each model
    failed_downloads = []
    
    for name, model_id in models.items():
        # Check if already exists
        if check_model_exists(model_id, cache_dir):
            print(f"\n⊘ Skipping {name}: Already downloaded")
            continue
        
        # Download
        result = download_model(model_id, cache_dir, args.token)
        
        if result is None:
            failed_downloads.append(name)
    
    # Summary
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    
    if failed_downloads:
        print(f"Failed downloads: {failed_downloads}")
        print("\nTroubleshooting:")
        print("1. Some models require you to accept terms on HuggingFace first")
        print("2. Visit each model's page and click 'Agree' to terms")
        print("3. Use --token with your HuggingFace API token")
        print("\nModel pages:")
        for name in failed_downloads:
            print(f"  - https://huggingface.co/{models[name]}")
        sys.exit(1)
    else:
        print("✓ All models downloaded successfully!")
        print(f"\nModels are stored in: {cache_dir.absolute()}")
        print("\nYou can now run generate_ensemble.py")


if __name__ == "__main__":
    main()

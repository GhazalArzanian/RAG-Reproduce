#!/usr/bin/env python3
"""
Test script to verify wiki_dpr dataset loading with datasets 4.5.0

This script tests the solution for the "Dataset scripts are no longer supported" error.
"""

import sys
import datasets

def test_wiki_dpr_loading():
    """Test loading wiki_dpr dataset with trust_remote_code=True."""

    print("=" * 80)
    print("Wiki-DPR Dataset Loading Test")
    print("=" * 80)
    print(f"datasets version: {datasets.__version__}")
    print()

    # Test 1: Load with trust_remote_code=True
    print("Test 1: Loading wiki_dpr with trust_remote_code=True")
    print("-" * 80)

    try:
        print("Loading first 100 samples from psgs_w100.nq.exact...")
        dataset = datasets.load_dataset(
            "facebook/wiki_dpr",
            "psgs_w100.nq.exact",
            split="train[:100]",  # Load only 100 samples for quick testing
            cache_dir="/tmp/test_wiki_dpr",
            trust_remote_code=True,
        )

        print(f"✓ SUCCESS! Loaded {len(dataset)} samples")
        print(f"  Features: {list(dataset.features.keys())}")
        print(f"  First example keys: {list(dataset[0].keys())}")

        # Verify embeddings
        if 'embeddings' in dataset[0]:
            embedding_dim = len(dataset[0]['embeddings'])
            print(f"  Embedding dimension: {embedding_dim}")
            assert embedding_dim == 768, f"Expected 768-dim embeddings, got {embedding_dim}"
            print("  ✓ Embeddings verified (768-dimensional)")

        # Show sample data
        print("\n  Sample passage:")
        print(f"    Title: {dataset[0]['title']}")
        print(f"    Text (first 100 chars): {dataset[0]['text'][:100]}...")

        print("\n✓ Test 1 PASSED")

    except Exception as e:
        print(f"\n✗ Test 1 FAILED: {e}")
        return False

    print()

    # Test 2: Verify it fails without trust_remote_code
    print("Test 2: Verifying error without trust_remote_code")
    print("-" * 80)

    try:
        print("Attempting to load WITHOUT trust_remote_code (should fail)...")
        dataset = datasets.load_dataset(
            "facebook/wiki_dpr",
            "psgs_w100.nq.exact",
            split="train[:10]",
            cache_dir="/tmp/test_wiki_dpr",
            trust_remote_code=False,  # This should fail
        )

        print("✗ Test 2 FAILED: Expected error but loading succeeded")
        return False

    except RuntimeError as e:
        if "Dataset scripts are no longer supported" in str(e):
            print(f"✓ Got expected error: {str(e)[:100]}...")
            print("✓ Test 2 PASSED")
        else:
            print(f"✗ Test 2 FAILED: Got unexpected error: {e}")
            return False
    except Exception as e:
        print(f"✗ Test 2 FAILED: Got unexpected exception type: {type(e).__name__}: {e}")
        return False

    print()
    print("=" * 80)
    print("ALL TESTS PASSED!")
    print("=" * 80)
    print()
    print("Solution: Add trust_remote_code=True to all load_dataset() calls")
    print()

    return True

if __name__ == "__main__":
    success = test_wiki_dpr_loading()
    sys.exit(0 if success else 1)

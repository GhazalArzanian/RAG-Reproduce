#!/usr/bin/env python3
"""
Patch modal_rag_eval.py to add n_docs parameter for k-value ablation.

This adds the n_docs parameter to evaluate_e2e and run_e2e functions.
"""

import re
from pathlib import Path

def apply_patch():
    """Apply patch to modal_rag_eval.py."""

    file_path = Path("modal_rag_eval.py")
    content = file_path.read_text()

    print("Applying patches to modal_rag_eval.py...")

    # Patch 1: Add n_docs parameter to evaluate_e2e function signature
    pattern1 = r'(def evaluate_e2e\([^)]+?)\):'
    replacement1 = r'\1,\n    n_docs: int = 5,  # Number of documents to retrieve\n):'

    if 'n_docs: int = 5' not in content:
        content = re.sub(pattern1, replacement1, content)
        print("  ✓ Added n_docs to evaluate_e2e signature")
    else:
        print("  ⊘ n_docs already in evaluate_e2e signature")

    # Patch 2: Pass n_docs to retriever initialization in evaluate_e2e
    pattern2 = r'(retriever = RagRetriever\.from_pretrained\(\s+model_name,[^)]+?)\)'
    replacement2 = r'\1,\n        retriever_n_docs=n_docs,\n    )'

    if 'retriever_n_docs=n_docs' not in content:
        content = re.sub(pattern2, replacement2, content, flags=re.DOTALL)
        print("  ✓ Added retriever_n_docs to RagRetriever initialization")
    else:
        print("  ⊘ retriever_n_docs already in RagRetriever")

    # Patch 3: Add n_docs parameter to run_e2e entrypoint
    pattern3 = r'(@app\.local_entrypoint\(\)\ndef run_e2e\([^)]+?)\):'
    replacement3 = r'\1,\n    n_docs: int = 5,  # Number of documents to retrieve\n):'

    if content.count('def run_e2e') > 0:
        # Find the run_e2e function and check if it has n_docs
        run_e2e_match = re.search(r'def run_e2e\(.*?\):', content, re.DOTALL)
        if run_e2e_match and 'n_docs' not in run_e2e_match.group(0):
            content = re.sub(pattern3, replacement3, content, flags=re.DOTALL)
            print("  ✓ Added n_docs to run_e2e signature")
        else:
            print("  ⊘ n_docs already in run_e2e signature")

    # Patch 4: Pass n_docs to evaluate_e2e call in run_e2e
    pattern4 = r'(evaluate_e2e\.remote\([^)]+?)\)'

    # Check if n_docs is already passed
    if 'n_docs=n_docs' not in content:
        # Find the evaluate_e2e.remote call and add n_docs
        def add_n_docs_param(match):
            call = match.group(0)
            if 'n_docs=' in call:
                return call
            return call[:-1] + ',\n        n_docs=n_docs,\n    )'

        content = re.sub(r'evaluate_e2e\.remote\([^)]+\)', add_n_docs_param, content, flags=re.DOTALL)
        print("  ✓ Added n_docs to evaluate_e2e.remote call")
    else:
        print("  ⊘ n_docs already in evaluate_e2e.remote call")

    # Write back
    file_path.write_text(content)
    print("\nPatch complete! modal_rag_eval.py has been updated.")
    print("\nYou can now use:")
    print("  modal run modal_rag_eval.py::run_e2e --model MODEL --dataset DATASET --n-docs K")

if __name__ == '__main__':
    try:
        apply_patch()
    except Exception as e:
        print(f"\n❌ Error applying patch: {e}")
        print("\nManual changes needed:")
        print("1. Add 'n_docs: int = 5' parameter to evaluate_e2e function")
        print("2. Add 'retriever_n_docs=n_docs' to RagRetriever.from_pretrained()")
        print("3. Add 'n_docs: int = 5' parameter to run_e2e function")
        print("4. Add 'n_docs=n_docs' to evaluate_e2e.remote() call")
        exit(1)

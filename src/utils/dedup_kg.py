"""
Deduplicate entity relations extracted into JSONL format.

This script processes raw and inference-stage knowledge graph triplets to
remove duplicate relations. It maintains a global collection of previously
seen relations to ensure consistency across multiple execution runs or
datasets.
"""
# =============================================================================
# Imports & Configuration
# =============================================================================
from typing import List, Dict, Any, Tuple, Set
from pathlib import Path
import json

# =============================================================================
# Global State & File Paths
# =============================================================================

# Maintains a collection of processed relation tuples to prevent duplicates
# across both standard and inference processing workflows.
seen_entries: Set[Tuple[Any]] = set()

current_file = Path(__file__).resolve()
main_dir_path = current_file.parent.parent.parent
kg_dir = main_dir_path / "data/processed/kg"
fin_dir = main_dir_path / "data/final/kg"

# Define input and output paths based on directory structure
input_file = kg_dir / "ent_rel_tri.jsonl"
output_file = fin_dir / "tri.jsonl"
input_infer_file = kg_dir / "ent_rel_tri_inference.jsonl"
output_infer_file = fin_dir / "tri_inference.jsonl"

# =============================================================================
# Core Processing Functions
# =============================================================================

def dedup_tri():
    """
    Read raw triplet relations, remove duplicates, and save unique entries.

    This function parses the initial JSONL dataset, tracks all unique
    relations in the global state, and writes the deduplicated results
    to the designated output directory.
    
    Returns:
        None: Results are written directly to the configured output file.
    
    Note: Populates the global seen_entries set for use by subsequent
    inference processing functions.
    """
    try:
        if not input_file.exists():
            # Inform user when the expected input dataset is missing.
            print(f"Input file not found: {input_file}")
        else:
            print(f"Processing {input_file}...")

            with open(input_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f):
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue

                    try:
                        row = json.loads(stripped_line)

                        # Convert to tuples for hashable storage and efficient lookup.
                        seen_entries.add(tuple(row))

                    except json.JSONDecodeError:
                        print(f"Warning: Invalid JSON at line {line_num + 1}")

            # Report the final count of unique relations identified.
            print(f"Deduplicated {len(seen_entries)} unique entries.")

            with open(output_file, "w", encoding="utf-8") as f:
                for entry in seen_entries:
                    # Serialize tuples back to lists to satisfy JSON formatting requirements.
                    f.write(json.dumps(list(entry)) + "\n")

            print(f"Successfully saved to {output_file}")

    except Exception as e:
        print(f"Error executing script: {e}")


def dedup_infer():
    """
    Deduplicate entity relations across dates, preserving only new relationships.

    This function loads the baseline deduplicated relations, processes new
    inference-stage data, and filters out relations that have already been
    recorded. Only newly discovered relations are written to the output file.
    
    Returns:
        None: Results are written directly to the configured output file.
    
    Note: Mutates the global seen_entries set. Ensure dedup_tri() has been
    executed first to establish the baseline dataset.
    """
    try:
        if not input_file.exists():
            print(f"Input file not found: {input_file}")
        else:
            with open(output_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f):
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue

                    try:
                        row = json.loads(stripped_line)

                        seen_entries.add(tuple(row))

                    except json.JSONDecodeError as e:
                        print(f"Warning: Invalid JSON at line {line_num + 1}: {e}")

            base = len(seen_entries)
            # Log the baseline count before processing inference data.
            print(f"Number of base entries : {base}")

            output_entries: List[Dict[str, Any]] = []

            with open(input_infer_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f):
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue

                    try:
                        row = json.loads(stripped_line)

                        date = row.get("date")
                        relations = row.get("rel")

                        curr_entry = {
                            "date": date,
                            "rel": [],
                        }

                        for rel in relations:
                            rel_t = tuple(rel)
                            if rel_t not in seen_entries:
                                # Track newly discovered relations to prevent future duplicates.
                                seen_entries.add(rel_t)
                                curr_entry["rel"].append(rel)

                        output_entries.append(curr_entry)

                    except json.JSONDecodeError as e:
                        print(f"Warning: Invalid JSON at line {line_num + 1}: {e}")

            # Calculate and report the number of newly discovered relations.
            new = len(seen_entries) - base
            print(f"Found {new} new relations total.")
            print(f"Total relations : {len(seen_entries)}")

            with open(output_infer_file, "w", encoding="utf-8") as f:
                for entry in output_entries:
                    f.write(json.dumps(entry) + "\n")

            print(f"Successfully saved to {output_infer_file}")

    except Exception as e:
        print(f"Error executing script: {type(e).__name__}: {e}")


# =============================================================================
# Execution Entry Points
# =============================================================================
# Uncomment the desired function to execute the deduplication pipeline.
# dedup_tri()
# dedup_infer()
"""Dataset tests configuration."""

import os

# Dataset tests run only with RUN_DATASET_TESTS=true (CI sets it with the "Datasets" label)
RUN_DATASET_TESTS = os.getenv("RUN_DATASET_TESTS", "true").lower() == "true"
collect_ignore_glob = [] if RUN_DATASET_TESTS else ["test_*.py"]

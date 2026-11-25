#!/bin/bash
set -e

echo "=== Pushing ShareChat RecSys Champion Kernel to Kaggle ==="
/Users/pranaysb/.local/bin/uv tool run --with six kaggle kernels push -p sharechat_recsys/kaggle_kernel/

echo "=== Checking Kernel Status ==="
/Users/pranaysb/.local/bin/uv tool run --with six kaggle kernels status pranaysb/sharechat-recsys-champion-pipeline

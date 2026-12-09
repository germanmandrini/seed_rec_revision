#!/bin/bash
# Create or update the project conda env.
#
# Usage:
#   bash create_environment.sh            # create the env if missing, then install/update packages
#   bash create_environment.sh --dry-run  # show what pip would install, change nothing
#
# Safe to re-run: an existing env is updated in place, never recreated.
set -euo pipefail

ENV_PATH=/depot/ciampitti/apps/envs/mandrini_seed_rec_article
DRY_RUN=""
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN="--dry-run"
fi

# `module` is only defined in interactive shells
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
fi
module load anaconda

# This hook allows conda activate to work inside a bash script
eval "$(conda shell.bash hook)"

# Create the environment in the shared Depot apps folder (only if missing)
if [[ ! -d "$ENV_PATH" ]]; then
    if [[ -n "$DRY_RUN" ]]; then
        echo "[dry-run] would create $ENV_PATH with python=3.11"
        exit 0
    fi
    conda create --prefix "$ENV_PATH" python=3.11 -y
fi

conda activate "$ENV_PATH"
echo "Python: $(which python) ($(python --version))"

# Data science stack
pip install $DRY_RUN \
    numpy pandas geopandas pyarrow pyreadr plotnine openpyxl seaborn \
    scikit-learn scikit-misc pygsheets ipykernel jupyterlab python-dotenv \
    rasterio pyyaml

# Modeling and statistics
#   versions pinned to those already validated in the collaborator env
pip install $DRY_RUN \
    catboost==1.2.10 lightgbm==4.6.0 xgboost==3.2.0 \
    statsmodels==0.14.6 optuna==4.8.0

# PyTorch for FT-Transformer / LSTM-weather / TabNet (CUDA 12.1 build; also runs on CPU nodes)
pip install $DRY_RUN torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install $DRY_RUN pytorch-tabnet==4.1.0

# Formatting
pip install $DRY_RUN black

if [[ -z "$DRY_RUN" ]]; then
    python - <<'EOF'
import catboost, lightgbm, optuna, sklearn, statsmodels, torch, xgboost
import pytorch_tabnet
from importlib.metadata import version
for m in (catboost, lightgbm, xgboost, sklearn, statsmodels, optuna, torch):
    print(f"{m.__name__:12s} {m.__version__}")
print(f"{'pytorch-tabnet':12s} {version('pytorch-tabnet')}")
print("CUDA available:", torch.cuda.is_available())
EOF
fi

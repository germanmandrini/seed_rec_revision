# Source this file (don't execute) to activate the project conda env.
# Usage:  source activate.sh
#         . activate.sh

ENV_PATH=/depot/ciampitti/apps/envs/mandrini_seed_rec_article

# Make `module` available even in non-interactive shells
# (the `module` shell function is only defined in interactive shells)
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
fi

module load anaconda
eval "$(conda shell.bash hook)"
conda activate "$ENV_PATH"

# dagtools needs these to find shared resources (boundaries, fonts).
# Mirrors /home/mandrini/repositories/dagtools/.env so scripts run from any cwd.
export DAGTOOLS_SHARED_DIR=/depot/ciampitti/apps/dagtools

echo "Activated: $ENV_PATH"
echo "Python:    $(which python)"

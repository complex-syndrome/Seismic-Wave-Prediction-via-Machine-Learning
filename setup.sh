#!/bin/bash
uv sync
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
mkdir -p assets
pushd assets
uv run kaggle competitions download -c LANL-Earthquake-Prediction
unzip LANL-Earthquake-Prediction.zip
popd assets
echo "Setup done! Here is the help page (Run \`uv run -m mlt\` to start)".
uv run -m mlt
# TODO: Test this script

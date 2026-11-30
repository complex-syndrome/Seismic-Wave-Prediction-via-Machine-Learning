#!/usr/bin/env bash
uv sync
mkdir -p assets
pushd assets
uv run kaggle competitions download -c LANL-Earthquake-Prediction
echo "Unzipping downloaded dataset..."
unzip LANL-Earthquake-Prediction.zip
popd
echo "Setup done! Here is the help page (Running \`uv run -m mlt --help\`)".
uv run -m mlt --help

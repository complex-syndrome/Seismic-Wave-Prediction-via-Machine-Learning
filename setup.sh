#!/bin/bash
pushd assets
uv run kaggle competitions download -c LANL-Earthquake-Prediction
unzip LANL-Earthquake-Prediction.zip
popd assets

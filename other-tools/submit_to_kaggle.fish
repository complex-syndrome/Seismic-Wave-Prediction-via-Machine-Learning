#!/usr/bin/env fish

for f in real_submissions/*
    kaggle competitions submit -c LANL-Earthquake-Prediction -f $f -m $f
end

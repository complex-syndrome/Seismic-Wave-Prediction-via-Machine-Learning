#!/usr/bin/env fish

# Demonstration purposes only
# Check the code before you run this

set ff v1 v2 v3 v4
set ll identity sqrt tfrac tmod

for f in $ff
    for l in $ll
        uv run -m mlt --all-models --profile $l-$f --process-ttf $l --feature-processing $f
    end
end

#!/usr/bin/env fish

# Demonstration purposes only
# Check the code before you run this

set ff even_more_features solution2ndplace solution1stplace
set ll identity sqrt tfrac tmod

for f in $ff
    for l in $ll
        uv run -m mlt -a --profile $l-$f --process-ttf $l --feature-processing $f
    end
end

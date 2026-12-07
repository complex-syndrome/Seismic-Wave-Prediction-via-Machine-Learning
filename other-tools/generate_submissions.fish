#!/usr/bin/env fish

mkdir -p real_submissions

for f in out/submission/*/*
    set s (string replace "out/submission/" "" $f | string replace -a "/" "_" | string replace -a "submission_" "" | string replace -a "Model" "")
    cp $f real_submissions/$s
end

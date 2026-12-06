#!/bin/bash

source ${HOME}/miniconda3/etc/profile.d/conda.sh ; conda activate ml

mkdir -p output ; for i in input/* ; do j=$(basename "${i}" .txt) ; echo ${j} ; python md2tex_ja.py ${i} -o output/${j}.tex --pdf ; done

conda deactivate

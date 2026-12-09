#!/bin/bash
PY=/usr/local/miniconda3/envs/py312/bin/python
$PY -c "import matplotlib; print('mpl', matplotlib.__version__)" 2>&1 | tail -1
$PY -c "import PIL; print('pil', PIL.__version__)" 2>&1 | tail -1

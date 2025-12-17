#!/usr/bin/env bash

#rsync  -av --relative "sx79uvis@export02.sc.uni-leipzig.de:BA_APP/*/output*" ~

#rsync  -av --relative "sx79uvis@export02.sc.uni-leipzig.de:BA_OCR_EVAL/*/RES_DBG_*" ~
##

# only get output json files
#rsync  -av --relative "sx79uvis@export02.sc.uni-leipzig.de:BA_OCR_EVAL/*/output.json*" ~

# onefile
rsync -v --info=progress2 sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/dist/main.bin .

#rsync -v --info=progress2 --recursive sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/dist/main.dist/ ./main.dist/

#rsync -v --info=progress2 sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/nuitka-report.xml .
#rsync -v --info=progress2 sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/nuitka-verbose.txt .

# standalone
#rsync -v --info=progress2 sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/dist/main.dist/ .

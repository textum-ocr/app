#!/usr/bin/env bash
echo "SYNCING"

rsync -ru -av --delete --exclude '__pycache__' --exclude '**/output*' --exclude 'dist' --exclude='venv' --exclude='.venv-linux' --exclude='.venv-windows' --exclude '*.log' --exclude='*.bin' --exclude='*/.venv/' --exclude='*/.cache/' --exclude='*/__pycache__/' --exclude='.git/' . sx79uvis@export02.sc.uni-leipzig.de:~/BA_APP/
echo -e "\nRUNNING\n"
ssh sx79uvis@login02.sc.uni-leipzig.de "cd && ./submit.sh BA_APP build.slurm"

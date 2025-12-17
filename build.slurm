#!/bin/bash
#SBATCH --job-name=NUITKA
#SBATCH --output=/home/sc.uni-leipzig.de/sx79uvis/SLURM_%x.%j.log
#SBATCH --time=25:00:00                   # Time limit hh:mm:ss
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=clara
#SBATCH --mail-type=END
#SBATCH --mail-user=sx79uvis@studserv.uni-leipzig.de

# real    368m34.521s. on 26cpu, 32ram


# salloc --time=25:00:00 --ntasks=2 --cpus-per-task=16 --mem=20G --partition=clara
# srun --pty /bin/bash 

PYTHONUNBUFFERED=1

module load Python/3.12.3-GCCcore-13.3.0
module load patchelf/0.18.0-GCCcore-13.3.0
module load GCC/14.2.0


# gcc compilation takes longer
#module load ccache/4.6.3-GCCcore-11.3.0
#module load CUDA/12.6.0
#module load Clang/13.0.1-GCCcore-12.2.0

echo -e "\n\nUSING:"
which python
python --version
echo "MODULES:"
module list
echo -e "\n\n"

cd ~/BA_APP/

echo "CREATING VENV"
python -m venv .venv-linux
source .venv-linux/bin/activate

echo "INSTALLING PIP 25.0.1"
pip install pip==25.0.1

# sync venv to match requirements.txt exactly
echo "SYNCING VENV"
pip install -q pip-tools
pip-sync requirements.txt
echo "venv synced"

echo "BUILDING"
bash build.sh

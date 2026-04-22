#!/bin/bash

#SBATCH --job-name=sirene
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/sirene_%j.out
#SBATCH --error=logs/sirene_%j.err
#--mail-type=END
#--mail-user=hadi.hassan@unistra.fr


module load python

source ~/myenv/bin/activate

cd ~/Bureau/live/densityPop

python step_2_preprocessing/run_preprocessing.py
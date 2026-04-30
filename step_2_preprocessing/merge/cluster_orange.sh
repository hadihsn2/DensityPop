#!/bin/bash

#SBATCH --job-name=merge
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=logs/merge_%j.out
#SBATCH --error=logs/merge_%j.err


module load pdal/pdal-2.7.1.gcc11
activate deep-learning

cd ~/densityPop

python step_2_preprocessing/merge/run_preprocessing.py

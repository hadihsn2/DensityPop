#!/bin/bash

#SBATCH --job-name=sirene
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=logs/sirene_%j.out
#SBATCH --error=logs/sirene_%j.err


module load pdal/pdal-2.7.1.gcc11
activate deep-learning

cd ~/densityPop

python step_2_preprocessing/sirene/run_preprocessing.py

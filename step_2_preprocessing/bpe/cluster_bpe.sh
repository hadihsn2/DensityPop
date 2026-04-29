#!/bin/bash

#SBATCH --job-name=bpe
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=logs/bpe_%j.out
#SBATCH --error=logs/bpe_%j.err


module load pdal/pdal-2.7.1.gcc11
activate deep-learning

cd ~/densityPop

python step_2_preprocessing/bpe/run_preprocessing.py

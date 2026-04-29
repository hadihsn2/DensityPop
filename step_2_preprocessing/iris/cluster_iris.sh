#!/bin/bash

#SBATCH --job-name=iris
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=logs/iris_%j.out
#SBATCH --error=logs/iris_%j.err


module load pdal/pdal-2.7.1.gcc11
activate deep-learning

cd ~/densityPop

python step_2_preprocessing/iris/run_preprocessing.py

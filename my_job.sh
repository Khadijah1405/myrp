#!/bin/bash
#SBATCH --nodes=2              # request 2 nodes
#SBATCH --mincpus=1            # allocate one task per node...
#SBATCH --ntasks=2             # ...which means 2 tasks in total (see note below)
#SBATCH --cpus-per-task=6      # use 6 threads per task
#SBATCH --gres=gpu:1           # use 1 GPU per node (i.e. use one GPU per task)
#SBATCH --time=03:00:00        # run for 3 hour
#SBATCH --account=p_number_crunch      # account CPU time to project p_number_crunch

conda deactivate
conda activate rp
nohup python llamasetup.py > my_output.log 2>&1 &
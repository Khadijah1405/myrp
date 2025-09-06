
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --account=p_number_crunch
#SBATCH --output=job_output.log
#SBATCH --error=job_error.log

# Activate your environment
conda deactivate
conda activate rp

# Start Ollama server in background
# Ensure ollama binary is in PATH or give full path
OLLAMA_PORT=11434
OLLAMA_MODEL=llama3

# Launch Ollama server
echo "🚀 Starting Ollama server..."
OLLAMA_LOG="ollama_server.log"
ollama serve > $OLLAMA_LOG 2>&1 &

# Wait a few seconds for Ollama to initialize
sleep 15

# Optional: Pull model if not present (safe to rerun)
ollama pull $OLLAMA_MODEL

# Run your RAG system
echo "🤖 Running Medical RAG Pipeline..."
python medical_rag_pipeline.py > medical_rag_output.log 2>&1 &



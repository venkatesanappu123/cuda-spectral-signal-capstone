#!/usr/bin/env bash
set -e

mkdir -p bin data logs
make clean && make build

LOG_FILE="logs/execution_log.txt"
SUMMARY_CSV="data/benchmark_summary.csv"

echo "Batch_ID,Num_Signals,Signal_Length,Total_Samples,Cutoff_Ratio,GPU_Time_ms,Throughput_MSamples_s,Max_Verification_Error,Status" > "$SUMMARY_CSV"
echo "CUDA Batch Spectral Signal Processing Execution Log" > "$LOG_FILE"
echo "Timestamp: $(date -u)" >> "$LOG_FILE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$LOG_FILE" 2>/dev/null || echo "GPU Telemetry: Standard CUDA Runtime" >> "$LOG_FILE"
echo "------------------------------------------------------------" >> "$LOG_FILE"

./bin/signal_processor.exe --num-signals 256 --signal-length 1024 --cutoff-ratio 0.20 --output-dir data --batch-tag batch1_256x1024 --verify | tee -a "$LOG_FILE"
./bin/signal_processor.exe --num-signals 1024 --signal-length 2048 --cutoff-ratio 0.25 --output-dir data --batch-tag batch2_1024x2048 --verify | tee -a "$LOG_FILE"
./bin/signal_processor.exe --num-signals 4096 --signal-length 4096 --cutoff-ratio 0.30 --output-dir data --batch-tag batch3_4096x4096 --verify | tee -a "$LOG_FILE"

tar -czf proof_of_execution.tar.gz data/ logs/
echo "STEP 3 DONE"

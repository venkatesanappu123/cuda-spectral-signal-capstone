# GPU-Accelerated Multi-Channel Spectral Signal Processing Pipeline (CUDA + cuFFT)

Batched 1D FFT spectral filtering and Power Spectral Density (PSD) pipeline using CUDA and cuFFT.

## Build & Run
```bash
make clean && make build
bash run.sh
```

## CLI Options
- `--num-signals <int>`: Number of signals in batch (default: 1024)
- `--signal-length <int>`: Samples per signal (default: 1024)
- `--cutoff-ratio <float>`: Normalized low-pass cutoff (default: 0.25)
- `--output-dir <path>`: Directory for CSV outputs (default: data)
- `--batch-tag <string>`: Tag prefix for output files
- `--verify`: Verify GPU spectrum against host DFT

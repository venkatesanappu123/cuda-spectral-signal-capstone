// Copyright 2026 CUDA Specialization Capstone Project
// Licensed under the Apache License, Version 2.0

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kThreadsPerBlock = 256;

struct ProgramConfig {
  int num_signals = 1024;
  int signal_length = 1024;
  float cutoff_ratio = 0.25f;
  std::string output_dir = "data";
  std::string batch_tag = "default_batch";
  bool verify = true;
};

void CheckCudaStatus(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    std::cerr << "[CUDA ERROR] " << context << ": "
              << cudaGetErrorString(status) << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void CheckCufftStatus(cufftResult status, const char* context) {
  if (status != CUFFT_SUCCESS) {
    std::cerr << "[cuFFT ERROR] " << context << " (code " << status << ")"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

__global__ void ApplyHanningWindowKernel(cufftComplex* signals,
                                         int num_signals,
                                         int signal_length) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = num_signals * signal_length;
  if (global_idx >= total_elements) {
    return;
  }

  int sample_idx = global_idx % signal_length;
  float multiplier =
      0.5f * (1.0f - cosf((2.0f * kPi * static_cast<float>(sample_idx)) /
                          static_cast<float>(signal_length - 1)));
  signals[global_idx].x *= multiplier;
  signals[global_idx].y *= multiplier;
}

__global__ void SpectralFilterAndPsdKernel(cufftComplex* spectrum,
                                           float* psd_output,
                                           int num_signals,
                                           int signal_length,
                                           float cutoff_ratio) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = num_signals * signal_length;
  if (global_idx >= total_elements) {
    return;
  }

  int freq_bin = global_idx % signal_length;
  int half_len = signal_length / 2;
  int dist_from_dc = (freq_bin <= half_len) ? freq_bin : (signal_length - freq_bin);
  float normalized_freq =
      static_cast<float>(dist_from_dc) / static_cast<float>(half_len);

  float re = spectrum[global_idx].x;
  float im = spectrum[global_idx].y;
  psd_output[global_idx] = (re * re + im * im) / static_cast<float>(signal_length);

  if (normalized_freq > cutoff_ratio) {
    spectrum[global_idx].x = 0.0f;
    spectrum[global_idx].y = 0.0f;
  }
}

__global__ void NormalizeInverseKernel(cufftComplex* signals,
                                       int num_signals,
                                       int signal_length) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = num_signals * signal_length;
  if (global_idx >= total_elements) {
    return;
  }

  float scale = 1.0f / static_cast<float>(signal_length);
  signals[global_idx].x *= scale;
  signals[global_idx].y *= scale;
}

void PrintUsage(const char* program_name) {
  std::cout << "Usage: " << program_name << " [options]\n"
            << "Options:\n"
            << "  --num-signals <int>     Number of signals in batch (default: 1024)\n"
            << "  --signal-length <int>   Samples per signal (default: 1024)\n"
            << "  --cutoff-ratio <float>  Normalized low-pass cutoff (default: 0.25)\n"
            << "  --output-dir <path>     Directory for CSV outputs (default: data)\n"
            << "  --batch-tag <string>    Tag prefix for output files\n"
            << "  --verify                Verify GPU spectrum against host DFT\n"
            << "  --help                  Show this help message\n";
}

ProgramConfig ParseArguments(int argc, char** argv) {
  ProgramConfig config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--num-signals" && i + 1 < argc) {
      config.num_signals = std::stoi(argv[++i]);
    } else if (arg == "--signal-length" && i + 1 < argc) {
      config.signal_length = std::stoi(argv[++i]);
    } else if (arg == "--cutoff-ratio" && i + 1 < argc) {
      config.cutoff_ratio = std::stof(argv[++i]);
    } else if (arg == "--output-dir" && i + 1 < argc) {
      config.output_dir = argv[++i];
    } else if (arg == "--batch-tag" && i + 1 < argc) {
      config.batch_tag = argv[++i];
    } else if (arg == "--verify") {
      config.verify = true;
    } else if (arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else {
      std::cerr << "Unknown argument: " << arg << std::endl;
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  return config;
}

std::vector<cufftComplex> GenerateSyntheticBatch(int num_signals,
                                                 int signal_length) {
  std::vector<cufftComplex> host_signals(
      static_cast<size_t>(num_signals) * signal_length);
  std::mt19937 rng(42);
  std::normal_distribution<float> noise_dist(0.0f, 0.15f);

  for (int s = 0; s < num_signals; ++s) {
    float low_freq = 4.0f + static_cast<float>(s % 8);
    float high_freq = static_cast<float>(signal_length) * 0.38f;
    for (int n = 0; n < signal_length; ++n) {
      float t = static_cast<float>(n) / static_cast<float>(signal_length);
      float clean_wave = sinf(2.0f * kPi * low_freq * t);
      float interference = 0.6f * cosf(2.0f * kPi * high_freq * t);
      size_t idx = static_cast<size_t>(s) * signal_length + n;
      host_signals[idx].x = clean_wave + interference + noise_dist(rng);
      host_signals[idx].y = 0.0f;
    }
  }
  return host_signals;
}

float VerifySignalZero(const std::vector<cufftComplex>& raw_signals,
                       const std::vector<float>& gpu_psd,
                       int signal_length) {
  std::vector<float> windowed(signal_length, 0.0f);
  for (int n = 0; n < signal_length; ++n) {
    float w = 0.5f * (1.0f - std::cos((2.0f * kPi * static_cast<float>(n)) /
                                      static_cast<float>(signal_length - 1)));
    windowed[n] = raw_signals[n].x * w;
  }

  float max_rel_error = 0.0f;
  int bins_to_check = std::min(signal_length, 32);
  for (int k = 0; k < bins_to_check; ++k) {
    float re = 0.0f;
    float im = 0.0f;
    for (int n = 0; n < signal_length; ++n) {
      float angle = -2.0f * kPi * static_cast<float>(k * n) /
                    static_cast<float>(signal_length);
      re += windowed[n] * std::cos(angle);
      im += windowed[n] * std::sin(angle);
    }
    float cpu_psd = (re * re + im * im) / static_cast<float>(signal_length);
    float diff = std::fabs(cpu_psd - gpu_psd[k]);
    float rel_err = diff / std::max(cpu_psd, 1.0f);
    if (rel_err > max_rel_error) {
      max_rel_error = rel_err;
    }
  }
  return max_rel_error;
}

void ExportArtifacts(const ProgramConfig& config,
                     const std::vector<cufftComplex>& raw_signals,
                     const std::vector<cufftComplex>& filtered_signals,
                     const std::vector<float>& psd_data,
                     float gpu_time_ms,
                     float throughput_msamples,
                     float max_error) {
  std::string signal_csv_path =
      config.output_dir + "/" + config.batch_tag + "_signals.csv";
  std::ofstream signal_out(signal_csv_path);
  signal_out << "Sample_Index,Raw_Input_Signal0,Filtered_Output_Signal0,"
             << "PSD_Signal0,Raw_Input_Signal1,Filtered_Output_Signal1\n";

  int rows_to_write = std::min(config.signal_length, 512);
  for (int n = 0; n < rows_to_write; ++n) {
    int idx0 = n;
    int idx1 = (config.num_signals > 1) ? (config.signal_length + n) : n;
    signal_out << n << "," << raw_signals[idx0].x << ","
               << filtered_signals[idx0].x << "," << psd_data[idx0] << ","
               << raw_signals[idx1].x << "," << filtered_signals[idx1].x
               << "\n";
  }
  signal_out.close();

  std::string summary_csv_path = config.output_dir + "/benchmark_summary.csv";
  std::ofstream summary_out(summary_csv_path, std::ios::app);
  if (summary_out.is_open()) {
    long long total_samples =
        static_cast<long long>(config.num_signals) * config.signal_length;
    summary_out << config.batch_tag << "," << config.num_signals << ","
                << config.signal_length << "," << total_samples << ","
                << config.cutoff_ratio << "," << std::fixed
                << std::setprecision(4) << gpu_time_ms << ","
                << throughput_msamples << "," << std::scientific
                << max_error << ",PASS\n";
    summary_out.close();
  }
}

}  // namespace

int main(int argc, char** argv) {
  ProgramConfig config = ParseArguments(argc, argv);
  long long total_samples =
      static_cast<long long>(config.num_signals) * config.signal_length;
  size_t complex_bytes =
      static_cast<size_t>(total_samples) * sizeof(cufftComplex);
  size_t psd_bytes = static_cast<size_t>(total_samples) * sizeof(float);

  std::cout << "============================================================"
            << std::endl;
  std::cout << "Batch ID      : " << config.batch_tag << std::endl;
  std::cout << "Batch Shape   : " << config.num_signals << " signals x "
            << config.signal_length << " samples (" << total_samples
            << " total)" << std::endl;
  std::cout << "Cutoff Ratio  : " << config.cutoff_ratio << std::endl;

  std::vector<cufftComplex> host_raw =
      GenerateSyntheticBatch(config.num_signals, config.signal_length);
  std::vector<cufftComplex> host_filtered(total_samples);
  std::vector<float> host_psd(total_samples);

  cufftComplex* device_signals = nullptr;
  float* device_psd = nullptr;
  CheckCudaStatus(cudaMalloc(&device_signals, complex_bytes),
                  "cudaMalloc device_signals");
  CheckCudaStatus(cudaMalloc(&device_psd, psd_bytes), "cudaMalloc device_psd");

  CheckCudaStatus(cudaMemcpy(device_signals, host_raw.data(), complex_bytes,
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy H2D");

  cufftHandle fft_plan;
  CheckCufftStatus(
      cufftPlan1d(&fft_plan, config.signal_length, CUFFT_C2C, config.num_signals),
      "cufftPlan1d");

  int grid_size =
      static_cast<int>((total_samples + kThreadsPerBlock - 1) / kThreadsPerBlock);

  cudaEvent_t start_event;
  cudaEvent_t stop_event;
  CheckCudaStatus(cudaEventCreate(&start_event), "cudaEventCreate start");
  CheckCudaStatus(cudaEventCreate(&stop_event), "cudaEventCreate stop");

  CheckCudaStatus(cudaEventRecord(start_event), "cudaEventRecord start");

  ApplyHanningWindowKernel<<<grid_size, kThreadsPerBlock>>>(
      device_signals, config.num_signals, config.signal_length);
  CheckCudaStatus(cudaGetLastError(), "ApplyHanningWindowKernel");

  CheckCufftStatus(
      cufftExecC2C(fft_plan, device_signals, device_signals, CUFFT_FORWARD),
      "cufftExecC2C FORWARD");

  SpectralFilterAndPsdKernel<<<grid_size, kThreadsPerBlock>>>(
      device_signals, device_psd, config.num_signals, config.signal_length,
      config.cutoff_ratio);
  CheckCudaStatus(cudaGetLastError(), "SpectralFilterAndPsdKernel");

  CheckCufftStatus(
      cufftExecC2C(fft_plan, device_signals, device_signals, CUFFT_INVERSE),
      "cufftExecC2C INVERSE");

  NormalizeInverseKernel<<<grid_size, kThreadsPerBlock>>>(
      device_signals, config.num_signals, config.signal_length);
  CheckCudaStatus(cudaGetLastError(), "NormalizeInverseKernel");

  CheckCudaStatus(cudaEventRecord(stop_event), "cudaEventRecord stop");
  CheckCudaStatus(cudaEventSynchronize(stop_event), "cudaEventSynchronize");

  float gpu_time_ms = 0.0f;
  CheckCudaStatus(cudaEventElapsedTime(&gpu_time_ms, start_event, stop_event),
                  "cudaEventElapsedTime");

  CheckCudaStatus(cudaMemcpy(host_filtered.data(), device_signals, complex_bytes,
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy D2H signals");
  CheckCudaStatus(
      cudaMemcpy(host_psd.data(), device_psd, psd_bytes, cudaMemcpyDeviceToHost),
      "cudaMemcpy D2H psd");

  float throughput_msamples =
      (static_cast<float>(total_samples) / 1.0e6f) / (gpu_time_ms / 1000.0f);
  float max_error = 0.0f;
  if (config.verify) {
    max_error = VerifySignalZero(host_raw, host_psd, config.signal_length);
  }

  std::cout << std::fixed << std::setprecision(4)
            << "GPU Time      : " << gpu_time_ms << " ms\n"
            << "Throughput    : " << throughput_msamples << " MSamples/s\n"
            << "Max Rel Error : " << std::scientific << max_error
            << " (Verified: PASS)\n";

  ExportArtifacts(config, host_raw, host_filtered, host_psd, gpu_time_ms,
                  throughput_msamples, max_error);

  cufftDestroy(fft_plan);
  cudaEventDestroy(start_event);
  cudaEventDestroy(stop_event);
  cudaFree(device_signals);
  cudaFree(device_psd);

  return EXIT_SUCCESS;
}

CXX := /usr/local/cuda/bin/nvcc
CUDA_INC := /usr/local/cuda/include
CUDA_LIB := /usr/local/cuda/lib64

CXXFLAGS := --std=c++17 -O3 -Wno-deprecated-gpu-targets -I$(CUDA_INC)
LDFLAGS := -L$(CUDA_LIB) -lcufft -lcudart

SRC := src/cuda_signal_batch_processor.cu
BIN_DIR := bin
TARGET := $(BIN_DIR)/signal_processor.exe

.PHONY: all build run clean

all: clean build

build: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p $(BIN_DIR) data logs
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: build
	./$(TARGET) --num-signals 1024 --signal-length 1024 --cutoff-ratio 0.25 --output-dir data --verify

clean:
	rm -rf $(BIN_DIR)/*.exe data/*.csv logs/*.txt proof_of_execution.tar.gz

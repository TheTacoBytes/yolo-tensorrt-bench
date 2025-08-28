# Makefile for YOLO TRT Inference (Jetson + x86_64 friendly, robust OpenCV detection)

UNAME_M := $(shell uname -m)
CXX ?= g++

# CUDA/TRT
CUDA_PREFIX ?= /usr/local/cuda-12.6
CUDA_INC    := $(CUDA_PREFIX)/include
ifeq ($(UNAME_M),aarch64)
  CUDA_LIB  := $(CUDA_PREFIX)/targets/aarch64-linux/lib
  TRT_INC   := /usr/include/aarch64-linux-gnu
  TRT_LIB   := /usr/lib/aarch64-linux-gnu
else
  CUDA_LIB  := $(CUDA_PREFIX)/targets/x86_64-linux/lib
  TRT_INC   := /usr/include/x86_64-linux-gnu
  TRT_LIB   := /usr/lib/x86_64-linux-gnu
endif

# --- OpenCV detection ---
# Try pkg-config first
OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null)
OPENCV_LIBS   := $(shell pkg-config --libs   opencv4 2>/dev/null)

# Fallback (APT layout on Jetson)
ifeq ($(strip $(OPENCV_CFLAGS)),)
  OPENCV_CFLAGS := -I/usr/include/opencv4
endif
ifeq ($(strip $(OPENCV_LIBS)),)
  OPENCV_LIBS := -L/usr/lib/$(UNAME_M)-linux-gnu \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_highgui -lopencv_videoio -lopencv_dnn
endif

# Flags
CXXFLAGS ?= -std=c++17 -O3 -pipe -I$(CUDA_INC) -I$(TRT_INC) $(OPENCV_CFLAGS)
ifeq ($(UNAME_M),aarch64)
  CXXFLAGS += -march=armv8.2-a+fp16+dotprod
endif

LDFLAGS  ?= -L$(CUDA_LIB) -L$(TRT_LIB) -lnvinfer -lnvinfer_plugin -lcudart $(OPENCV_LIBS) -pthread

# Target
TARGET := yolo_trt_infer
SRC    := yolo_trt_inference.cpp

.PHONY: all clean info
all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

info:
	@echo "Arch:     $(UNAME_M)"
	@echo "CUDA_INC: $(CUDA_INC)"
	@echo "CUDA_LIB: $(CUDA_LIB)"
	@echo "TRT_INC:  $(TRT_INC)"
	@echo "TRT_LIB:  $(TRT_LIB)"
	@echo "OPENCV_CFLAGS: $(OPENCV_CFLAGS)"
	@echo "OPENCV_LIBS:   $(OPENCV_LIBS)"

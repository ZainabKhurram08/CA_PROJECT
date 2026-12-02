# CA_PROJECT
# Comparing CPUs, GPUs and TPUs for AI Workloads

A Computer Architecture project investigating how different hardware
architectures perform on AI workloads. The experiments compare a CPU, an
NVIDIA Tesla T4 GPU, and a Google TPU v5e using Google Colab and JAX.

## Project Overview

The project evaluates the performance of CPU, GPU, and TPU architectures
through microbenchmarks and AI workloads. It studies computation speed,
memory behaviour, data-transfer overhead, model training, and inference
performance.

The project includes:

-   Matrix multiplication benchmarks.
-   Memory-bandwidth measurements.
-   Numeric-precision experiments.
-   Host-to-device data-transfer measurements.
-   CPU thread-scaling and stage-profiling experiments.
-   Model statistics, including parameter counts, weight sizes, FLOPs,
    and arithmetic intensity.
-   Training and inference benchmarks.
-   A research experiment measuring transformer latency at different
    sequence lengths.
-   Performance analysis using concepts such as the Roofline Model,
    Amdahl's Law, and the Iron Law of Performance.

## Hardware Used

The experiments were conducted on the following hardware available
through Google Colab:

-   **CPU:** Intel Xeon @ 2.20 GHz, 1 physical core / 2 hardware threads
    (2 vCPUs).
-   **GPU:** NVIDIA Tesla T4, 16 GB.
-   **TPU:** Google TPU v5e, one device (shown as TPU v5 lite in Colab).

**NPU:** An NPU was not available in the environment used for this
project, so no NPU experiments or results are included.

## Models and Datasets

Three AI models were used to study different types of workloads:

  -----------------------------------------------------------------------
  Model                   Workload                Dataset
  ----------------------- ----------------------- -----------------------
  ResNet-20               Convolutional neural    CIFAR-10
                          network                 

  Two-layer Transformer   Transformer / sequence  IMDB movie reviews
  Encoder                 processing              

  LSTM                    Recurrent neural        IMDB movie reviews
                          network                 
  -----------------------------------------------------------------------

The models were trained from random initialisation using seed `0`. The
trained weights were then reused for the experiments across the
available devices.

## Software and Tools

-   Google Colab
-   Python
-   JAX
-   Optax
-   NumPy
-   pandas
-   Matplotlib

The project used JAX 0.11.1 on the CPU and GPU runtimes and JAX 0.11.2
on the TPU runtime.

## Experimental Methodology

The project was divided into hardware-level benchmarks and AI workload
experiments.

### Hardware-Level Benchmarks

The hardware experiments include:

-   **Matrix multiplication:** Measures computation performance for
    matrix operations.
-   **Memory bandwidth:** Evaluates memory read/write performance.
-   **Numeric precision:** Compares performance under different
    numerical precision settings.
-   **Data transfer:** Measures host-to-device transfer overhead.
-   **CPU thread scaling:** Studies how CPU performance changes with
    thread configuration.
-   **CPU stage profiling:** Measures the execution time of different
    ResNet-20 stages.

### AI Workload Benchmarks

The AI experiments include:

-   **Model statistics:** Analyses model parameters, weight memory,
    FLOPs, traffic, and arithmetic intensity.
-   **Training:** Measures compilation time, training-step performance,
    total training time, peak memory, and test accuracy.
-   **Inference:** Measures model latency and performance across
    precision settings, batch sizes, and execution scopes.
-   **Transformer sequence-length experiment:** Studies how transformer
    inference latency changes as sequence length increases.

## Reproducing the Experiments

The experiments were designed to run in Google Colab. CPU, GPU, and TPU
experiments should be run in their corresponding Colab runtimes, where
available.

### Environment Setup

Create a Google Drive folder named `CA_Project`. The project workflow
uses this folder to store the data archive, model-weight archive, shared
Python module, and experiment results.

Mount Google Drive in each Colab runtime:

``` python
from google.colab import drive
drive.mount("/content/drive")
```

### Data Preparation

Run the data-preparation cell on the T4 GPU runtime. It downloads
CIFAR-10 and IMDB from the Hugging Face Hub, prepares the datasets and
vocabulary, and creates the data archive `ca_data.zip`.

### Model Training

Run the training cell to train ResNet-20, the Transformer, and the LSTM
using seed `0`. The workflow saves the model weights and a weights
summary, then creates `ca_weights.zip`.

### Loading the Shared Code

In each runtime, load the shared project module:

``` python
import sys

sys.path.insert(0, "/content/drive/MyDrive/CA_Project")
from ca_common import *
```

The shared module loads the data and weights, defines the models and
FLOP counts, and reports the device and model test accuracies.

The report gives these reference FP32 test accuracies:

-   ResNet-20: `0.8954`
-   Transformer: `0.8518`
-   LSTM: `0.8436`

The TPU may show slightly different values for the first two models
because its default matrix-multiplication precision differs.

### Running the Benchmarks

Run the relevant benchmark cells in the notebooks for each available
device. The workflow includes training, model-statistics, inference,
transformer sequence-length, matrix-multiplication, bandwidth,
precision, transfer, and CPU thread-scaling experiments.

The experiments generate CSV and NPZ files containing raw measurements
and model outputs. Preserve these generated files so the reported
results can be checked.

### Regenerating Figures and Tables

The project includes a script for regenerating figures and derived
tables from the collected CSV files:

``` bash
python make_figures_tables.py <folder_with_csv_files> <output_folder>
```

Replace the placeholders with the actual input and output folder paths
used in your environment.

## Results and Analysis

The project report presents the measured results, figures, tables,
calculations, and discussion. The analysis considers:

-   Achieved performance compared with theoretical peak performance.
-   Compute-bound and memory-bound behaviour.
-   The impact of batch size on latency and throughput.
-   Performance and accuracy under different numerical precisions.
-   Compilation, transfer, and end-to-end execution time.
-   Transformer latency as sequence length changes.
-   CPU profiling results and the limitations of the available
    virtualised environment.

Refer to the project report for the complete experimental results and
detailed interpretation.

## Reproducibility and Limitations

-   The CPU and GPU runtimes used JAX 0.11.1; the TPU runtime used JAX
    0.11.2.
-   Google Colab hardware availability and runtime configurations may
    change.
-   An NPU was not available and was not tested.
-   Hardware performance counters were not exposed by the Colab CPU
    virtual machine; the project report discusses the profiling approach
    used instead.
-   Timing results can vary with compilation, runtime load, hardware
    allocation, and software versions.
-   The TPU may produce small accuracy differences due to its default
    matrix-multiplication precision.

## Author

**Zainab Khurram**\
BS Computer Science\
FAST-NUCES, Chiniot-Faisalabad Campus

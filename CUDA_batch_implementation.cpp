%%writefile gaussian_cuda_mmap.cu
#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

using namespace std;

#define checkCudaError(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error at line " << __LINE__ << ": " \
             << cudaGetErrorString(err) << endl; \
        exit(EXIT_FAILURE); \
    } \
}

// ---------------- CONFIG ----------------
const int    MATRIX_SIZE   = 45000;   // 45000^2 * 8 = 16.2 GB (> T4's 16 GB)
const double GPU_BUDGET_GB = 0.0;     // 0 = use all free GPU memory
const char*  MATRIX_FILE   = "/content/matrix.bin";   // lives on Colab disk
// ----------------------------------------

__global__ void computeFactorsKernel(const double* P, const double* rhsP,
                                     double* W, double* rhsW, double* factors,
                                     int ld, int rows, int p, int firstRow) {
    int row = firstRow + blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        double pivotElement = P[(size_t)p * ld + p];
        double f = W[(size_t)row * ld + p] / pivotElement;
        factors[row] = f;
        rhsW[row] -= f * rhsP[p];
    }
}

__global__ void eliminateKernel(const double* P, double* W, const double* factors,
                                int ld, int rows, int p, int firstRow) {
    int col = p + blockIdx.x * blockDim.x + threadIdx.x;
    int row = firstRow + blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < ld) {
        W[(size_t)row * ld + col] -= factors[row] * P[(size_t)p * ld + col];
    }
}

void applyPivots(const double* dP, const double* dRhsP,
                 double* dW, double* dRhsW, double* dFactors,
                 int ld, int rowsW, int numPivots, bool sameBatch) {
    dim3 block2D(16, 16);
    int threads1D = 256;
    for (int p = 0; p < numPivots; p++) {
        int firstRow = sameBatch ? p + 1 : 0;
        int rowsToUpdate = rowsW - firstRow;
        if (rowsToUpdate <= 0) continue;

        int blocks1D = (rowsToUpdate + threads1D - 1) / threads1D;
        computeFactorsKernel<<<blocks1D, threads1D>>>(
            dP, dRhsP, dW, dRhsW, dFactors, ld, rowsW, p, firstRow);

        dim3 grid2D((ld - p + block2D.x - 1) / block2D.x,
                    (rowsToUpdate + block2D.y - 1) / block2D.y);
        eliminateKernel<<<grid2D, block2D>>>(
            dP, dW, dFactors, ld, rowsW, p, firstRow);
    }
}

struct GpuTimer {
    cudaEvent_t s, e;
    GpuTimer()  { cudaEventCreate(&s); cudaEventCreate(&e); }
    ~GpuTimer() { cudaEventDestroy(s); cudaEventDestroy(e); }
    void start() { cudaEventRecord(s); }
    float stop() {
        cudaEventRecord(e);
        cudaEventSynchronize(e);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, s, e);
        return ms;
    }
};

// Flush a range of the mapped file to disk and drop it from RAM,
// so host memory never fills up. Data stays safe in the file.
static void flushAndDrop(void* base, size_t offsetBytes, size_t lenBytes) {
    static const size_t PAGE = sysconf(_SC_PAGESIZE);
    size_t start = (offsetBytes / PAGE) * PAGE;
    size_t end   = ((offsetBytes + lenBytes + PAGE - 1) / PAGE) * PAGE;
    char* addr = (char*)base + start;
    msync(addr, end - start, MS_SYNC);
    madvise(addr, end - start, MADV_DONTNEED);
}

int main() {
    const int N = MATRIX_SIZE;
    size_t matrixBytes = (size_t)N * N * sizeof(double);

    // ---- 1. Create the file-backed matrix ----
    cout << "Creating matrix file (" << matrixBytes / 1e9 << " GB) on disk..." << endl;
    int fd = open(MATRIX_FILE, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open"); return EXIT_FAILURE; }
    if (ftruncate(fd, matrixBytes) != 0) {
        perror("ftruncate (not enough disk space?)");
        return EXIT_FAILURE;
    }
    void* mapped = mmap(nullptr, matrixBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) { perror("mmap"); return EXIT_FAILURE; }
    double* hostMatrix = (double*)mapped;
    vector<double> hostRhs(N, (double)(2 * N));

    // Fill: all 1.0, diagonal N+1. Flush every 200 rows to keep RAM low.
    for (int i = 0; i < N; i++) {
        double* row = hostMatrix + (size_t)i * N;
        for (int j = 0; j < N; j++) row[j] = 1.0;
        row[i] = (double)N + 1.0;
        if ((i + 1) % 200 == 0 || i == N - 1) {
            int from = (i / 200) * 200;
            flushAndDrop(mapped, (size_t)from * N * 8, (size_t)(i - from + 1) * N * 8);
        }
    }
    cout << "Matrix initialized." << endl;

    // ---- 2. Batch size from free GPU memory ----
    size_t freeMem = 0, totalMem = 0;
    checkCudaError(cudaMemGetInfo(&freeMem, &totalMem));
    size_t budget = (GPU_BUDGET_GB > 0.0) ? (size_t)(GPU_BUDGET_GB * 1e9) : (size_t)(freeMem * 0.90);
    budget = min(budget, freeMem);

    size_t bytesPerRow = (size_t)N * sizeof(double) + 3 * sizeof(double);
    int batchRows = (int)(budget / (2 * bytesPerRow));
    batchRows = max(1, min(batchRows, N));
    int numBatches = (N + batchRows - 1) / batchRows;

    cout << "GPU total memory:   " << totalMem / 1e9 << " GB" << endl;
    cout << "GPU free memory:    " << freeMem / 1e9 << " GB" << endl;
    cout << "Matrix size:        " << N << " x " << N << " (" << matrixBytes / 1e9 << " GB)" << endl;
    cout << "Rows per batch:     " << batchRows << " (" << (double)batchRows * N * 8 / 1e9 << " GB each)" << endl;
    cout << "Number of batches:  " << numBatches << endl;

    // ---- 3. Device memory ----
    double *dP = nullptr, *dW = nullptr;
    double *dRhsP = nullptr, *dRhsW = nullptr, *dFactors = nullptr;
    size_t batchBytes = (size_t)batchRows * N * sizeof(double);
    size_t batchVecBytes = (size_t)batchRows * sizeof(double);
    checkCudaError(cudaMalloc(&dP, batchBytes));
    checkCudaError(cudaMalloc(&dW, batchBytes));
    checkCudaError(cudaMalloc(&dRhsP, batchVecBytes));
    checkCudaError(cudaMalloc(&dRhsW, batchVecBytes));
    checkCudaError(cudaMalloc(&dFactors, batchVecBytes));

    GpuTimer timer;
    double h2dMs = 0, kernelMs = 0, d2hMs = 0;
    auto wallStart = chrono::steady_clock::now();

    auto copyToDevice = [&](double* dMat, double* dRhs, int rowStart, int rows, int colStart) {
        int ld = N - colStart;
        timer.start();
        checkCudaError(cudaMemcpy2D(dMat, (size_t)ld * sizeof(double),
                                    hostMatrix + (size_t)rowStart * N + colStart, (size_t)N * sizeof(double),
                                    (size_t)ld * sizeof(double), rows, cudaMemcpyHostToDevice));
        checkCudaError(cudaMemcpy(dRhs, &hostRhs[rowStart], (size_t)rows * sizeof(double), cudaMemcpyHostToDevice));
        h2dMs += timer.stop();
        flushAndDrop(mapped, (size_t)rowStart * N * 8, (size_t)rows * N * 8);  // free page cache
    };

    auto copyToHost = [&](const double* dMat, const double* dRhs, int rowStart, int rows, int colStart) {
        int ld = N - colStart;
        timer.start();
        checkCudaError(cudaMemcpy2D(hostMatrix + (size_t)rowStart * N + colStart, (size_t)N * sizeof(double),
                                    dMat, (size_t)ld * sizeof(double),
                                    (size_t)ld * sizeof(double), rows, cudaMemcpyDeviceToHost));
        checkCudaError(cudaMemcpy(&hostRhs[rowStart], dRhs, (size_t)rows * sizeof(double), cudaMemcpyDeviceToHost));
        d2hMs += timer.stop();
        flushAndDrop(mapped, (size_t)rowStart * N * 8, (size_t)rows * N * 8);
    };

    // ---- 4. Batched forward elimination ----
    for (int pb = 0; pb < numBatches; pb++) {
        int pivotStart = pb * batchRows;
        int pivotRows = min(batchRows, N - pivotStart);
        int colStart = pivotStart;
        int ld = N - colStart;

        cout << "Pivot batch " << pb + 1 << "/" << numBatches
             << " (rows " << pivotStart << " - " << pivotStart + pivotRows - 1 << ")" << endl;

        copyToDevice(dP, dRhsP, pivotStart, pivotRows, colStart);

        timer.start();
        applyPivots(dP, dRhsP, dP, dRhsP, dFactors, ld, pivotRows, pivotRows, true);
        checkCudaError(cudaGetLastError());
        kernelMs += timer.stop();

        copyToHost(dP, dRhsP, pivotStart, pivotRows, colStart);

        for (int wb = pb + 1; wb < numBatches; wb++) {
            int workStart = wb * batchRows;
            int workRows = min(batchRows, N - workStart);

            copyToDevice(dW, dRhsW, workStart, workRows, colStart);

            timer.start();
            applyPivots(dP, dRhsP, dW, dRhsW, dFactors, ld, workRows, pivotRows, false);
            checkCudaError(cudaGetLastError());
            kernelMs += timer.stop();

            copyToHost(dW, dRhsW, workStart, workRows, colStart);
        }
    }

    // ---- 5. Back substitution (reads the mapped file row by row) ----
    vector<double> solution(N, 0.0);
    for (int row = N - 1; row >= 0; row--) {
        const double* rowPtr = hostMatrix + (size_t)row * N;
        double sum = 0.0;
        for (int col = row + 1; col < N; col++) sum += rowPtr[col] * solution[col];
        solution[row] = (hostRhs[row] - sum) / rowPtr[row];
        if (row % 200 == 0) flushAndDrop(mapped, (size_t)row * N * 8, (size_t)200 * N * 8);
    }

    double wallSec = chrono::duration<double>(chrono::steady_clock::now() - wallStart).count();
    double totalGpuMs = h2dMs + kernelMs + d2hMs;

    double maxErr = 0.0;
    for (int i = 0; i < N; i++) maxErr = max(maxErr, fabs(solution[i] - 1.0));

    // ---- 6. Results ----
    cout << fixed << setprecision(3);
    cout << "------------------------------------------" << endl;
    cout << "Matrix Size:              " << N << " x " << N << endl;
    cout << "Matrix Space:             " << setprecision(1) << matrixBytes / 1e6 << " MB" << endl;
    cout << "Batches:                  " << numBatches << " (" << batchRows << " rows each)" << endl;
    cout << "------------------------------------------" << endl;
    cout << setprecision(3);
    cout << "cudaMemcpy (H2D) Time:    " << h2dMs << " ms" << endl;
    cout << "Kernel Execution Time:    " << kernelMs << " ms" << endl;
    cout << "cudaMemcpy (D2H) Time:    " << d2hMs << " ms" << endl;
    cout << "Total GPU Time:           " << totalGpuMs << " ms (" << totalGpuMs / 1000.0 << " s)" << endl;
    cout << "Wall Time (incl. CPU):    " << wallSec << " s" << endl;
    cout << "------------------------------------------" << endl;
    cout << "Verification (first 5 values, expected 1.000): ";
    for (int i = 0; i < 5; i++) cout << solution[i] << " ";
    cout << endl;
    cout << "Max error over all values: " << scientific << maxErr << endl;

    // ---- 7. Cleanup ----
    cudaFree(dP); cudaFree(dW);
    cudaFree(dRhsP); cudaFree(dRhsW); cudaFree(dFactors);
    munmap(mapped, matrixBytes);
    close(fd);
    unlink(MATRIX_FILE);   // delete the 16 GB file
    return 0;
}

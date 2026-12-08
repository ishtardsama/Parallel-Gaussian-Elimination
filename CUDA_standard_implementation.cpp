%%writefile gaussian_cuda.cu
#include <iostream>
#include <vector>
#include <iomanip>
#include <cuda_runtime.h>

using namespace std;

// Helper macro to catch CUDA errors
#define checkCudaError(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error at line " << __LINE__ << ": " \
             << cudaGetErrorString(err) << endl; \
        exit(EXIT_FAILURE); \
    } \
}

// Kernel 1: Compute elimination factors for each row below pivot k and update RHS
__global__ void computeFactorsKernel(double* deviceMatrix, double* deviceRhs, double* deviceFactors, int matrixSize, int pivotRow) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row > pivotRow && row < matrixSize) {
        double pivotElement = deviceMatrix[pivotRow * matrixSize + pivotRow];
        double elementToEliminate = deviceMatrix[row * matrixSize + pivotRow];
        double eliminationFactor = elementToEliminate / pivotElement;

        deviceFactors[row] = eliminationFactor;
        deviceRhs[row] -= eliminationFactor * deviceRhs[pivotRow];
    }
}

// Kernel 2: Eliminate elements below the diagonal in parallel across a 2D grid
__global__ void eliminateSubmatrixKernel(double* deviceMatrix, const double* deviceFactors, int matrixSize, int pivotRow) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row > pivotRow && row < matrixSize && col >= pivotRow && col < matrixSize) {
        deviceMatrix[row * matrixSize + col] -= deviceFactors[row] * deviceMatrix[pivotRow * matrixSize + col];
    }
}

// Generates the same diagonally dominant 2250 x 2250 system (flattened to 1D)
void buildLargeSystem(int matrixSize, vector<double>& hostMatrix, vector<double>& hostRhs) {
    hostMatrix.assign(static_cast<size_t>(matrixSize) * matrixSize, 1.0);
    hostRhs.assign(matrixSize, static_cast<double>(2 * matrixSize));

    for (int i = 0; i < matrixSize; i++) {
        hostMatrix[static_cast<size_t>(i) * matrixSize + i] = static_cast<double>(matrixSize) + 1.0;
    }
}

// Back substitution on the CPU (O(n^2), takes < 2 ms for 2250 x 2250)
vector<double> backSubstitution(const vector<double>& matrix, const vector<double>& rhs, int matrixSize) {
    vector<double> solution(matrixSize, 0.0);

    for (int currentRow = matrixSize - 1; currentRow >= 0; currentRow--) {
        double knownTermsSum = 0.0;
        for (int column = currentRow + 1; column < matrixSize; column++) {
            knownTermsSum += matrix[static_cast<size_t>(currentRow) * matrixSize + column] * solution[column];
        }
        double diagonalCoefficient = matrix[static_cast<size_t>(currentRow) * matrixSize + currentRow];
        solution[currentRow] = (rhs[currentRow] - knownTermsSum) / diagonalCoefficient;
    }

    return solution;
}

int main() {
    const int matrixSize = 2250;
    size_t matrixBytes = static_cast<size_t>(matrixSize) * matrixSize * sizeof(double);
    size_t vectorBytes = static_cast<size_t>(matrixSize) * sizeof(double);

    // 1. Allocate and initialize host memory
    vector<double> hostMatrix;
    vector<double> hostRhs;
    buildLargeSystem(matrixSize, hostMatrix, hostRhs);

    // 2. Allocate device (GPU) memory
    double* deviceMatrix = nullptr;
    double* deviceRhs = nullptr;
    double* deviceFactors = nullptr;

    checkCudaError(cudaMalloc(&deviceMatrix, matrixBytes));
    checkCudaError(cudaMalloc(&deviceRhs, vectorBytes));
    checkCudaError(cudaMalloc(&deviceFactors, vectorBytes));

    // Setup CUDA events for accurate GPU timing
    cudaEvent_t startH2D, stopH2D;
    cudaEvent_t startKernel, stopKernel;
    cudaEvent_t startD2H, stopD2H;

    cudaEventCreate(&startH2D);   cudaEventCreate(&stopH2D);
    cudaEventCreate(&startKernel); cudaEventCreate(&stopKernel);
    cudaEventCreate(&startD2H);   cudaEventCreate(&stopD2H);

    // 3. cudaMemcpy: Host-to-Device
    cudaEventRecord(startH2D);
    checkCudaError(cudaMemcpy(deviceMatrix, hostMatrix.data(), matrixBytes, cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(deviceRhs, hostRhs.data(), vectorBytes, cudaMemcpyHostToDevice));
    cudaEventRecord(stopH2D);
    cudaEventSynchronize(stopH2D);

    // 4. Kernel Launches: Forward Elimination
    int threadsPerBlock1D = 256;
    int blocksPerGrid1D = (matrixSize + threadsPerBlock1D - 1) / threadsPerBlock1D;

    dim3 threadsPerBlock2D(16, 16);
    dim3 blocksPerGrid2D(
        (matrixSize + threadsPerBlock2D.x - 1) / threadsPerBlock2D.x,
        (matrixSize + threadsPerBlock2D.y - 1) / threadsPerBlock2D.y
    );

    cudaEventRecord(startKernel);
    for (int pivotRow = 0; pivotRow < matrixSize - 1; pivotRow++) {
        computeFactorsKernel<<<blocksPerGrid1D, threadsPerBlock1D>>>(
            deviceMatrix, deviceRhs, deviceFactors, matrixSize, pivotRow
        );
        eliminateSubmatrixKernel<<<blocksPerGrid2D, threadsPerBlock2D>>>(
            deviceMatrix, deviceFactors, matrixSize, pivotRow
        );
    }
    cudaEventRecord(stopKernel);
    cudaEventSynchronize(stopKernel);
    checkCudaError(cudaGetLastError());

    // 5. cudaMemcpy: Device-to-Host
    cudaEventRecord(startD2H);
    checkCudaError(cudaMemcpy(hostMatrix.data(), deviceMatrix, matrixBytes, cudaMemcpyDeviceToHost));
    checkCudaError(cudaMemcpy(hostRhs.data(), deviceRhs, vectorBytes, cudaMemcpyDeviceToHost));
    cudaEventRecord(stopD2H);
    cudaEventSynchronize(stopD2H);

    // 6. Back substitution on CPU
    vector<double> solution = backSubstitution(hostMatrix, hostRhs, matrixSize);

    // Calculate elapsed times (in milliseconds)
    float h2dTimeMs = 0.0f, kernelTimeMs = 0.0f, d2hTimeMs = 0.0f;
    cudaEventElapsedTime(&h2dTimeMs, startH2D, stopH2D);
    cudaEventElapsedTime(&kernelTimeMs, startKernel, stopKernel);
    cudaEventElapsedTime(&d2hTimeMs, startD2H, stopD2H);
    float totalGpuTimeMs = h2dTimeMs + kernelTimeMs + d2hTimeMs;

    // Print results
    double matrixSpaceMB = static_cast<double>(matrixBytes) / 1000000.0;
    cout << fixed << setprecision(3);
    cout << "Matrix Size:              " << matrixSize << " x " << matrixSize << endl;
    cout << "Matrix Space:             " << setprecision(1) << matrixSpaceMB << " MB" << endl;
    cout << "------------------------------------------" << endl;
    cout << setprecision(3);
    cout << "cudaMemcpy (H2D) Time:    " << h2dTimeMs << " ms" << endl;
    cout << "Kernel Execution Time:    " << kernelTimeMs << " ms" << endl;
    cout << "cudaMemcpy (D2H) Time:    " << d2hTimeMs << " ms" << endl;
    cout << "Total GPU Time:           " << totalGpuTimeMs << " ms (" << totalGpuTimeMs / 1000.0f << " s)" << endl;
    cout << "------------------------------------------" << endl;
    cout << "Verification (first 5 values, expected 1.000): ";
    for (int i = 0; i < 5; i++) {
        cout << solution[i] << " ";
    }
    cout << endl;

    // 7. Cleanup GPU memory and events
    cudaFree(deviceMatrix);
    cudaFree(deviceRhs);
    cudaFree(deviceFactors);
    cudaEventDestroy(startH2D);   cudaEventDestroy(stopH2D);
    cudaEventDestroy(startKernel); cudaEventDestroy(stopKernel);
    cudaEventDestroy(startD2H);   cudaEventDestroy(stopD2H);

    return 0;
}

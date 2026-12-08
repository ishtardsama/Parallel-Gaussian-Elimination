#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <string>
#include <mpi.h>

using namespace std;

const int TRIALS = 5;

// Generate the same matrix as sequential version
void generateMatrix(vector<double>& A, int n)
{
    int cols = n + 1;

    for (int i = 0; i < n; i++)
    {
        double rowSum = 0.0;

        for (int j = 0; j < n; j++)
        {
            double value =
                (double)((i * 7 + j * 3) % 11 - 5);

            if (i == j)
                value = 0.0;

            A[i * cols + j] = value;
            rowSum += fabs(value);
        }

        A[i * cols + i] = rowSum + 10.0;

        double rhs = 0.0;

        for (int j = 0; j < n; j++)
        {
            rhs += A[i * cols + j] * ((j % 5) + 1);
        }

        A[i * cols + n] = rhs;
    }
}

// Identify the process that owns a global row
int findOwner(
    int row,
    const vector<int>& rows,
    const vector<int>& offsets)
{
    for (int p = 0; p < (int)rows.size(); p++)
    {
        if (row >= offsets[p] &&
            row < offsets[p] + rows[p])
        {
            return p;
        }
    }

    return -1;
}

// Parallel Gaussian Elimination
bool gaussianMPI(
    vector<double>& localA,
    vector<double>& pivotRow,
    int n,
    int rank,
    const vector<int>& rows,
    const vector<int>& offsets)
{
    int cols = n + 1;
    int localRows = rows[rank];
    int startRow = offsets[rank];

    for (int k = 0; k < n - 1; k++)
    {
        // Find local maximum pivot
        struct
        {
            double value;
            int index;
        } localPivot, globalPivot;

        localPivot.value = -1.0;
        localPivot.index = n;

        for (int i = 0; i < localRows; i++)
        {
            int globalRow = startRow + i;

            if (globalRow >= k)
            {
                double value =
                    fabs(localA[i * cols + k]);

                if (value > localPivot.value)
                {
                    localPivot.value = value;
                    localPivot.index = globalRow;
                }
            }
        }

        // Find global maximum pivot
        MPI_Allreduce(
            &localPivot,
            &globalPivot,
            1,
            MPI_DOUBLE_INT,
            MPI_MAXLOC,
            MPI_COMM_WORLD
        );

        if (globalPivot.value < 1e-12)
            return false;

        int pivot = globalPivot.index;

        int ownerK = findOwner(k, rows, offsets);
        int ownerPivot =
            findOwner(pivot, rows, offsets);

        // Swap pivot rows
        if (pivot != k)
        {
            if (ownerK == ownerPivot)
            {
                if (rank == ownerK)
                {
                    int row1 = k - startRow;
                    int row2 = pivot - startRow;

                    for (int j = 0; j < cols; j++)
                    {
                        swap(
                            localA[row1 * cols + j],
                            localA[row2 * cols + j]
                        );
                    }
                }
            }
            else
            {
                if (rank == ownerK ||
                    rank == ownerPivot)
                {
                    int localIndex =
                        (rank == ownerK)
                        ? k - startRow
                        : pivot - startRow;

                    int partner =
                        (rank == ownerK)
                        ? ownerPivot
                        : ownerK;

                    MPI_Sendrecv_replace(
                        &localA[localIndex * cols],
                        cols,
                        MPI_DOUBLE,
                        partner, 0,
                        partner, 0,
                        MPI_COMM_WORLD,
                        MPI_STATUS_IGNORE
                    );
                }
            }
        }

        // Copy pivot row
        if (rank == ownerK)
        {
            int localIndex = k - startRow;

            for (int j = k; j < cols; j++)
            {
                pivotRow[j] =
                    localA[localIndex * cols + j];
            }
        }

        // Broadcast pivot row to all processes
        MPI_Bcast(
            pivotRow.data() + k,
            cols - k,
            MPI_DOUBLE,
            ownerK,
            MPI_COMM_WORLD
        );

        // Parallel forward elimination
        for (int i = 0; i < localRows; i++)
        {
            int globalRow = startRow + i;

            if (globalRow > k)
            {
                double* row =
                    localA.data() + i * cols;

                double factor =
                    row[k] / pivotRow[k];

                row[k] = 0.0;

                for (int j = k + 1; j < cols; j++)
                {
                    row[j] -= factor * pivotRow[j];
                }
            }
        }
    }

    return true;
}

// Back substitution on process 0
bool backSubstitution(
    const vector<double>& A,
    vector<double>& x,
    int n)
{
    int cols = n + 1;

    for (int i = n - 1; i >= 0; i--)
    {
        double sum = A[i * cols + n];

        for (int j = i + 1; j < n; j++)
        {
            sum -= A[i * cols + j] * x[j];
        }

        if (fabs(A[i * cols + i]) < 1e-12)
            return false;

        x[i] = sum / A[i * cols + i];
    }

    return true;
}

// Store final benchmark results
struct BenchmarkResult
{
    string matrixSize;
    double memory;
    double median;
    double average;
    double best;
    double scatter;
    double gather;
    double maxError;
    bool passed;
};

// Main program
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int sizes[] =
    {
        3, 500, 750, 1000, 1250,
        1500, 1750, 2000, 2250
    };

    vector<BenchmarkResult> results;

    if (rank == 0)
    {
        cout << "\n";
        cout << "========================================\n";
        cout << "       MPI GAUSSIAN ELIMINATION\n";
        cout << "========================================\n";

        cout << "Number of processes : "
            << size << "\n";

        cout << "Number of trials    : "
            << TRIALS << "\n";

        cout << "Configuration       : MPI\n";
        cout << "========================================\n";
    }

    for (int n : sizes)
    {
        int cols = n + 1;

        vector<int> rows(size);
        vector<int> offsets(size);
        vector<int> counts(size);
        vector<int> displacements(size);

        int offset = 0;

        // Divide rows among MPI processes
        for (int p = 0; p < size; p++)
        {
            rows[p] = n / size
                + (p < n % size ? 1 : 0);

            offsets[p] = offset;

            counts[p] = rows[p] * cols;
            displacements[p] = offset * cols;

            offset += rows[p];
        }

        int localRows = rows[rank];

        vector<double> originalA;
        vector<double> finalA;
        vector<double> x(n, 0.0);

        vector<double> localA(
            (size_t)localRows * cols
        );

        vector<double> pivotRow(cols);

        // Store timing results
        vector<double> times;
        vector<double> scatterTimes;
        vector<double> gatherTimes;

        double maxError = 0.0;
        bool correct = true;

        // Calculate matrix memory
        double memory;

        if (n == 3)
        {
            memory = 3.0 * 4 * sizeof(double)
                / 1000000.0;
        }
        else
        {
            memory = (double)n * n
                * sizeof(double) / 1000000.0;
        }

        string matrixSize;

        if (n == 3)
        {
            matrixSize = "3 x 4";
        }
        else
        {
            matrixSize = to_string(n)
                + " x " + to_string(n);
        }

        // Generate matrix on process 0
        if (rank == 0)
        {
            originalA.resize((size_t)n * cols);
            finalA.resize((size_t)n * cols);

            generateMatrix(originalA, n);

            cout << fixed << setprecision(6);

            cout << "\n";
            cout << "========================================\n";
            cout << "Matrix Size : " << matrixSize << "\n";
            cout << "Memory      : " << memory << " MB\n";
            cout << "Processes   : " << size << "\n";
            cout << "Trials      : " << TRIALS << "\n";
            cout << "----------------------------------------\n";
        }

        // Execute five trials
        for (int trial = 0; trial < TRIALS; trial++)
        {
            fill(x.begin(), x.end(), 0.0);

            MPI_Barrier(MPI_COMM_WORLD);

            // Start total MPI timer
            double start = MPI_Wtime();

            // Start Scatter timer
            double scatterStart = MPI_Wtime();

            // Distribute matrix rows
            MPI_Scatterv(
                originalA.data(),
                counts.data(),
                displacements.data(),
                MPI_DOUBLE,
                localA.data(),
                counts[rank],
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD
            );

            double scatterElapsed =
                (MPI_Wtime() - scatterStart)
                * 1000.0;

            // Parallel forward elimination
            bool success = gaussianMPI(
                localA,
                pivotRow,
                n,
                rank,
                rows,
                offsets
            );

            if (!success)
            {
                correct = false;
                break;
            }

            // Start Gather timer
            double gatherStart = MPI_Wtime();

            // Gather processed rows
            MPI_Gatherv(
                localA.data(),
                counts[rank],
                MPI_DOUBLE,
                finalA.data(),
                counts.data(),
                displacements.data(),
                MPI_DOUBLE,
                0,
                MPI_COMM_WORLD
            );

            double gatherElapsed =
                (MPI_Wtime() - gatherStart)
                * 1000.0;

            int status = 1;

            // Perform back substitution
            if (rank == 0)
            {
                status =
                    backSubstitution(finalA, x, n)
                    ? 1 : 0;
            }

            MPI_Bcast(
                &status,
                1,
                MPI_INT,
                0,
                MPI_COMM_WORLD
            );

            MPI_Barrier(MPI_COMM_WORLD);

            // End total MPI timer
            double end = MPI_Wtime();

            double elapsed =
                (end - start) * 1000.0;

            double parallelTime = 0.0;
            double scatterMax = 0.0;
            double gatherMax = 0.0;

            // Obtain maximum elapsed process time
            MPI_Reduce(
                &elapsed,
                &parallelTime,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                0,
                MPI_COMM_WORLD
            );

            // Obtain maximum Scatter time
            MPI_Reduce(
                &scatterElapsed,
                &scatterMax,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                0,
                MPI_COMM_WORLD
            );

            // Obtain maximum Gather time
            MPI_Reduce(
                &gatherElapsed,
                &gatherMax,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                0,
                MPI_COMM_WORLD
            );

            if (status == 0)
            {
                correct = false;
                break;
            }

            if (rank == 0)
            {
                times.push_back(parallelTime);
                scatterTimes.push_back(scatterMax);
                gatherTimes.push_back(gatherMax);

                // Display individual trial time
                cout << fixed << setprecision(6);

                cout << "Run " << trial + 1
                    << "       : "
                    << parallelTime
                    << " ms\n";

                // Verify solution accuracy
                for (int i = 0; i < n; i++)
                {
                    double expected = (i % 5) + 1;

                    double error =
                        fabs(x[i] - expected);

                    if (!isfinite(x[i]))
                    {
                        correct = false;
                    }

                    maxError = max(maxError, error);
                }
            }
        }

        // Calculate and display results
        if (rank == 0)
        {
            if (!correct || times.size() != TRIALS)
            {
                cout << "Status      : FAIL\n";
                continue;
            }

            // Preserve original trial order
            vector<double> sortedTimes = times;

            sort(
                sortedTimes.begin(),
                sortedTimes.end()
            );

            // Calculate median execution time
            double median =
                sortedTimes[TRIALS / 2];

            // Calculate average execution time
            double average = accumulate(
                times.begin(),
                times.end(),
                0.0
            ) / TRIALS;

            // Calculate best execution time
            double best = sortedTimes.front();

            // Calculate average Scatter time
            double avgScatter = accumulate(
                scatterTimes.begin(),
                scatterTimes.end(),
                0.0
            ) / TRIALS;

            // Calculate average Gather time
            double avgGather = accumulate(
                gatherTimes.begin(),
                gatherTimes.end(),
                0.0
            ) / TRIALS;

            bool passed =
                correct && maxError < 1e-8;

            cout << "----------------------------------------\n";

            cout << fixed << setprecision(6);

            cout << "Average     : "
                << average << " ms\n";

            cout << "Median      : "
                << median << " ms\n";

            cout << "Best        : "
                << best << " ms\n";

            cout << "Avg Scatter : "
                << avgScatter << " ms\n";

            cout << "Avg Gather  : "
                << avgGather << " ms\n";

            cout << scientific << setprecision(3);

            cout << "Max Error   : "
                << maxError << "\n";

            cout << "Status      : "
                << (passed ? "PASS" : "FAIL")
                << "\n";

            cout << "========================================\n";

            // Store result for final summary
            BenchmarkResult result;

            result.matrixSize = matrixSize;
            result.memory = memory;
            result.median = median;
            result.average = average;
            result.best = best;
            result.scatter = avgScatter;
            result.gather = avgGather;
            result.maxError = maxError;
            result.passed = passed;

            results.push_back(result);
        }
    }

    // Display final benchmark summary
    if (rank == 0)
    {
        cout << "\n\n";

        cout << "========================================\n";
        cout << "        FINAL BENCHMARK SUMMARY\n";
        cout << "========================================\n";

        cout << "Number of processes: "
            << size << "\n";

        cout << "Number of trials: "
            << TRIALS << "\n\n";

        cout << left
            << setw(18) << "Matrix Size"
            << setw(16) << "Memory (MB)"
            << setw(20) << "Median Tp (ms)"
            << setw(16) << "Max Error"
            << "Status\n";

        cout << string(82, '-') << "\n";

        for (const auto& result : results)
        {
            cout << fixed << setprecision(6)
                << left
                << setw(18) << result.matrixSize
                << setw(16) << result.memory
                << setw(20) << result.median
                << scientific << setprecision(3)
                << setw(16) << result.maxError
                << (result.passed ? "PASS" : "FAIL")
                << endl;
        }

        cout << "\nBenchmark completed.\n";
    }

    MPI_Finalize();

    return 0;
}
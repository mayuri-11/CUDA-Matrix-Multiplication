#include <iostream>
#include <vector>
#include <chrono>

using namespace std;
using namespace std::chrono;

#define N 512

int main()
{
    vector<vector<int>> A(N, vector<int>(N));
    vector<vector<int>> B(N, vector<int>(N));
    vector<vector<int>> C(N, vector<int>(N, 0));

    // Initialize matrices
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
        {
            A[i][j] = 1;
            B[i][j] = 2;
        }
    }

    auto start = high_resolution_clock::now();

    // Matrix Multiplication
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
        {
            for(int k = 0; k < N; k++)
            {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);

    cout << "CPU Matrix Multiplication Completed\n";
    cout << "Execution Time : " << duration.count() << " ms\n";
    cout << "Sample Output C[0][0] = " << C[0][0] << endl;

    return 0;
}
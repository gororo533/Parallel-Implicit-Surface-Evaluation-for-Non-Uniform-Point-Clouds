// Keep the visible GPU busy for WARM_MS milliseconds (default 1000) so that the driver raises it from the idle
// P-state to its full compute clocks before a timed benchmark process starts. Prints nothing on success.
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void spin(float* out, int iters){
    float x = threadIdx.x * 1e-3f;
    for(int i = 0; i < iters; i++) x = x * 0.999f + 1e-4f;
    if(x == -1.f) out[0] = x;  // never true; keeps the loop from being removed
}
int main(){
    const char* env = std::getenv("WARM_MS");
    const double ms = env ? std::atof(env) : 1000.0;
    float* d = nullptr;
    if(cudaMalloc(&d, sizeof(float)) != cudaSuccess){ std::fprintf(stderr, "gpu_warm: no CUDA device\n"); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    while(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < ms){
        spin<<<1024, 256>>>(d, 20000);
        cudaDeviceSynchronize();
    }
    cudaFree(d);
    return 0;
}

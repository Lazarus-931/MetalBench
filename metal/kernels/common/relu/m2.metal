// relu: out = max(x, 0). 1024 thr/tg, scalar, grid-stride.
// Removed float4 vectorization to avoid misaligned access overhead.
#include <metal_stdlib>
using namespace metal;

kernel void relu_f32(
    device const float*  x         [[buffer(0)]],
    device       float*  y         [[buffer(1)]],
    constant     uint&   N         [[buffer(2)]],
    constant     uint&   grid_size [[buffer(3)]],
    uint  tid                     [[thread_position_in_grid]])
{
    for (uint i = tid; i < N; i += grid_size) {
        y[i] = fmax(x[i], 0.0f);
    }
}

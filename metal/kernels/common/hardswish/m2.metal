// hardswish: x * clamp(x+3, 0, 6) / 6. Single-element grid-stride loop with correct tail handling.
#include <metal_stdlib>
using namespace metal;

kernel void hardswish_f32(
    device const float*  x         [[buffer(0)]],
    device       float*  y         [[buffer(1)]],
    constant     uint&   N         [[buffer(2)]],
    uint  tid                     [[thread_position_in_grid]])
{
    const uint grid_size = 64 * 1024;
    for (uint i = tid; i < N; i += grid_size) {
        float xi = x[i];
        y[i] = xi * clamp(xi + 3.0f, 0.0f, 6.0f) / 6.0f;
    }
}

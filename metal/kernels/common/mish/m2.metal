// mish: x * tanh(softplus(x)). Stable softplus = max(x,0) + log1p(exp(-|x|)).
// Optimized: reduce register pressure by computing scalar mish per element in a single loop.
#include <metal_stdlib>
using namespace metal;

kernel void mish_f32(
    device const float*  x         [[buffer(0)]],
    device       float*  y         [[buffer(1)]],
    constant     uint&   N         [[buffer(2)]],
    constant     uint&   grid_size [[buffer(3)]],
    uint  tid                     [[thread_position_in_grid]])
{
    // Process one element per thread per iteration to reduce register pressure
    // and avoid float4 alignment issues. This also eliminates the tail loop.
    for (uint i = tid; i < N; i += grid_size) {
        float v = x[i];
        float ax = fabs(v);
        float mx = fmax(v, 0.0f);
        float sp = mx + log(1.0f + exp(-ax));
        y[i] = v * tanh(sp);
    }
}

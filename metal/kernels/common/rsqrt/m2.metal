// rsqrt: y = 1/sqrt(|x|). Single-element-per-thread grid-stride loop.
// Each thread processes one float per iteration, avoiding float4 alignment issues
// that caused accuracy failures in prior attempts. The kernel is latency-dominated,
// so we minimize per-thread work and maximize thread count.
#include <metal_stdlib>
using namespace metal;

[[max_total_threads_per_threadgroup(1024)]]
kernel void rsqrt_f32(
    device const float*  x         [[buffer(0)]],
    device       float*  y         [[buffer(1)]],
    constant     uint&   N         [[buffer(2)]],
    constant     uint&   grid_size [[buffer(3)]],
    uint  tid                     [[thread_position_in_grid]])
{
    // Single-element grid-stride loop
    for (uint i = tid; i < N; i += grid_size) {
        y[i] = fast::rsqrt(fabs(x[i]));
    }
}

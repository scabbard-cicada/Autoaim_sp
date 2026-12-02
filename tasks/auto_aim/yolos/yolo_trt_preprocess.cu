#include "yolo_trt_preprocess.hpp"

#include <cuda_fp16.h>

namespace auto_aim
{
namespace
{

template <typename OutT>
__device__ __forceinline__ OutT cast_out(float v);

template <>
__device__ __forceinline__ __half cast_out<__half>(float v)
{
  return __float2half(v);
}

template <>
__device__ __forceinline__ float cast_out<float>(float v)
{
  return v;
}

template <typename OutT>
__global__ void bgr_letterbox_to_nchw_kernel(
  const uint8_t * __restrict__ src, int src_w, int src_h, int src_step,
  OutT * __restrict__ dst, int dst_w, int dst_h,
  int new_w, int new_h, int pad_x, int pad_y,
  float inv_scale_x, float inv_scale_y)
{
  const int dx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dy = blockIdx.y * blockDim.y + threadIdx.y;
  if (dx >= dst_w || dy >= dst_h) return;

  const int plane_size = dst_w * dst_h;
  const int dst_idx = dy * dst_w + dx;

  const int rx = dx - pad_x;
  const int ry = dy - pad_y;

  constexpr float kInv255 = 1.0f / 255.0f;
  constexpr float kPadNorm = 114.0f / 255.0f;

  float r = kPadNorm;
  float g = kPadNorm;
  float b = kPadNorm;

  if (rx >= 0 && rx < new_w && ry >= 0 && ry < new_h) {
    // 与 OpenCV cv::resize(INTER_LINEAR) 一致的像素中心对齐双线性插值
    float sx = (static_cast<float>(rx) + 0.5f) * inv_scale_x - 0.5f;
    float sy = (static_cast<float>(ry) + 0.5f) * inv_scale_y - 0.5f;

    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(src_w - 1));
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(src_h - 1));

    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = min(x0 + 1, src_w - 1);
    const int y1 = min(y0 + 1, src_h - 1);

    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const uint8_t * row0 = src + y0 * src_step;
    const uint8_t * row1 = src + y1 * src_step;
    const uint8_t * p00 = row0 + x0 * 3;
    const uint8_t * p10 = row0 + x1 * 3;
    const uint8_t * p01 = row1 + x0 * 3;
    const uint8_t * p11 = row1 + x1 * 3;

    // BGR -> RGB 同时归一化到 [0, 1]
    b = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * kInv255;
    g = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * kInv255;
    r = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * kInv255;
  }

  // NCHW 连续写入（warp 内相邻线程写相邻地址，合并访存）
  dst[dst_idx] = cast_out<OutT>(r);
  dst[plane_size + dst_idx] = cast_out<OutT>(g);
  dst[2 * plane_size + dst_idx] = cast_out<OutT>(b);
}

}  // namespace

cudaError_t launch_bgr_letterbox_to_nchw_fp16(
  const uint8_t * d_src, int src_w, int src_h, int src_step,
  void * d_dst_fp16, int dst_w, int dst_h,
  int new_w, int new_h, int pad_x, int pad_y,
  cudaStream_t stream)
{
  const dim3 block(32, 8);
  const dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
  const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
  const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);

  bgr_letterbox_to_nchw_kernel<__half><<<grid, block, 0, stream>>>(
    d_src, src_w, src_h, src_step, static_cast<__half *>(d_dst_fp16), dst_w, dst_h,
    new_w, new_h, pad_x, pad_y, inv_scale_x, inv_scale_y);
  return cudaGetLastError();
}

cudaError_t launch_bgr_letterbox_to_nchw_fp32(
  const uint8_t * d_src, int src_w, int src_h, int src_step,
  float * d_dst_fp32, int dst_w, int dst_h,
  int new_w, int new_h, int pad_x, int pad_y,
  cudaStream_t stream)
{
  const dim3 block(32, 8);
  const dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
  const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
  const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);

  bgr_letterbox_to_nchw_kernel<float><<<grid, block, 0, stream>>>(
    d_src, src_w, src_h, src_step, d_dst_fp32, dst_w, dst_h,
    new_w, new_h, pad_x, pad_y, inv_scale_x, inv_scale_y);
  return cudaGetLastError();
}

}  // namespace auto_aim

#ifndef AUTO_AIM__YOLO_TRT_PREPROCESS_HPP
#define AUTO_AIM__YOLO_TRT_PREPROCESS_HPP

#include <cuda_runtime_api.h>

#include <cstdint>

namespace auto_aim
{

// 融合 CUDA 预处理：BGR8 (HWC) -> 居中 Letterbox (pad=114) + 双线性缩放 + BGR->RGB + /255 + NCHW FP16
cudaError_t launch_bgr_letterbox_to_nchw_fp16(
  const uint8_t * d_src, int src_w, int src_h, int src_step,
  void * d_dst_fp16, int dst_w, int dst_h,
  int new_w, int new_h, int pad_x, int pad_y,
  cudaStream_t stream);

// 同上，输出 NCHW FP32（用于 FP32 输入 engine 兜底）
cudaError_t launch_bgr_letterbox_to_nchw_fp32(
  const uint8_t * d_src, int src_w, int src_h, int src_step,
  float * d_dst_fp32, int dst_w, int dst_h,
  int new_w, int new_h, int pad_x, int pad_y,
  cudaStream_t stream);

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_TRT_PREPROCESS_HPP

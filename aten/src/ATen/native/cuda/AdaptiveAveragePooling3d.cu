#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorUtils.h>
#include <ATen/Utils.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <ATen/ceil_div.h>
#include <c10/util/Exception.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/adaptive_avg_pool3d_backward_native.h>
#include <ATen/ops/adaptive_avg_pool3d_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#endif

#include <ATen/native/AdaptivePooling.h>

#include <algorithm>
#include <limits>
#include <cfloat>
#include <cmath>


namespace at::native {

namespace {

__device__ inline int64_t start_index(int64_t a, int64_t b, int64_t c) {
  return (a / b) * c + ((a % b) * c) / b;
}

__device__ inline int64_t end_index(int64_t a, int64_t b, int64_t c) {
  return 1 + ((a + 1) * c - 1) / b;
}

// 5d tensor B x D x T x H x W
// All kernels view batch dim B and dim D as collapsed.

/*
 * Description:
 *    this function adaptively average pools an input 5D tensor along dimensions
 * 2, 3, and 4 5D input, 5D output
 *
 *    gridDim.y blocks work together on a single 2D output plane specified by
 *    (blockIdx.x + offsetZ).
 */
template <typename scalar_t, typename accscalar_t>
__global__ void adaptiveaveragepool(
    const scalar_t *input, scalar_t *output,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW,
    int64_t sizeD, int64_t istrideB, int64_t istrideD,
    int64_t istrideT, int64_t istrideH, int64_t istrideW,
    int64_t offsetZ) {
  // iterates on output pixels
  int ot, oh, ow;

  // compute offsets based on thread/block ID
  int ostartH = blockIdx.y * blockDim.y + threadIdx.y;
  int oendH = osizeH;
  int ostepH = gridDim.y * blockDim.y;
  int ostartW = threadIdx.x;
  int oendW = osizeW;
  int ostepW = blockDim.x;

  // select output plane
  int64_t o_plane = blockIdx.x + offsetZ;
  ot = o_plane % osizeT; // output frame/time
  int d = o_plane / osizeT; // flattened (batch, channel) index

  // Decompose d into batch and channel indices
  int batch_idx = d / sizeD;
  int channel_idx = d % sizeD;

  // input frame/time range is fixed.
  int istartT = start_index(ot, osizeT, isizeT);
  int iendT = end_index(ot, osizeT, isizeT);
  int kT = iendT - istartT;

  // output offset by slice/feature and frame/time
  scalar_t *output_dt = output + o_plane*osizeH*osizeW;

  // For all output pixels...
  for (oh = ostartH; oh < oendH; oh += ostepH) {
    int istartH = start_index(oh, osizeH, isizeH);
    int iendH = end_index(oh, osizeH, isizeH);
    int kH = iendH - istartH;

    for (ow = ostartW; ow < oendW; ow += ostepW) {
      int istartW = start_index(ow, osizeW, isizeW);
      int iendW = end_index(ow, osizeW, isizeW);
      int kW = iendW - istartW;

      scalar_t *ptr_output = output_dt + oh*osizeW + ow;
      accscalar_t sum = static_cast<accscalar_t>(0);

      int it, ih, iw;
      for (it = 0; it < kT; ++it) {
        for (ih = 0; ih < kH; ++ih) {
          for (iw = 0; iw < kW; ++iw) {
            int64_t input_offset = batch_idx * istrideB + channel_idx * istrideD +
                                   (istartT + it) * istrideT +
                                   (istartH + ih) * istrideH + (istartW + iw) * istrideW;
            scalar_t val = input[input_offset];
            sum += static_cast<accscalar_t>(val);
          }
        }
      }
      // Update output
      const accscalar_t divide_factor = static_cast<accscalar_t>(kT * kH * kW);
      *ptr_output = static_cast<scalar_t>(sum / divide_factor);
    }
  }
}

template <typename scalar_t, typename accscalar_t>
void adaptiveaveragepool_loop(
    const scalar_t *input_data, scalar_t *output_data,
    int64_t totalZ,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW,
    int64_t sizeD, int64_t istrideB, int64_t istrideD, int64_t istrideT, int64_t istrideH, int64_t istrideW) {
  int64_t offsetZ = 0;
  dim3 threads(32, 8);
  // each H*W plane is processed by blocksH thread blocks
  int blocksH = std::max((int)(16L / totalZ), 1);
  while (totalZ > 0) {
    dim3 blocks(totalZ > 65535 ? 65535 : totalZ, blocksH);
    adaptiveaveragepool<scalar_t, accscalar_t>
      <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input_data, output_data,
        isizeT, isizeH, isizeW,
        osizeT, osizeH, osizeW,
        sizeD, istrideB, istrideD,
        istrideT, istrideH, istrideW,
        offsetZ);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    totalZ -= 65535;
    offsetZ += 65535;
  }
}

/*
 * Description:
 *    This function computes the gradInput from gradOutput.
 *
 *    gridDim.y blocks work together on a single 2D output plane specified by
 *    (blockIdx.x + offsetZ).
 */
template <typename scalar_t, typename accscalar_t>
__global__ void adaptiveaveragegradinput(
    scalar_t *gradInput, const scalar_t *gradOutput,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW,
    int64_t offsetZ)
{
  // iterators on input pixels
  int it, ih, iw;

  // compute offsets based on thread/block ID
  int istartH = blockIdx.y * blockDim.y + threadIdx.y;
  int iendH = isizeH;
  int istepH = gridDim.y * blockDim.y;
  int istartW = threadIdx.x;
  int iendW = isizeW;
  int istepW = blockDim.x;

  // select input plane
  int64_t i_plane = blockIdx.x + offsetZ;
  it = i_plane % isizeT; // input frame/time
  int64_t d = i_plane / isizeT; // slice/feature

  // Input pixel i is covered by exactly the output pixels
  // [start_index(i, isize, osize), end_index(i, isize, osize)) for every isize
  // and osize, divisible or not, so each gradInput element can gather its
  // gradient in a fixed order without atomics.
  int ostartT = start_index(it, isizeT, osizeT);
  int oendT = end_index(it, isizeT, osizeT);

  // gradInput offset by slice/feature and frame/time.
  scalar_t *gradInput_dt = gradInput + i_plane*isizeH*isizeW;
  // gradOutput offset by slice/feature and earliest relevant frame/time
  const scalar_t *gradOutput_dt =
      gradOutput + (d*osizeT + ostartT)*static_cast<int64_t>(osizeH)*osizeW;

  // For all input pixels...
  for (ih = istartH; ih < iendH; ih += istepH) {
    int ostartH = start_index(ih, isizeH, osizeH);
    int oendH = end_index(ih, isizeH, osizeH);

    for (iw = istartW; iw < iendW; iw += istepW) {
      int ostartW = start_index(iw, isizeW, osizeW);
      int oendW = end_index(iw, isizeW, osizeW);

      // Compute the gradients from corresponding output pixels
      const scalar_t *ptr_gradOutput = gradOutput_dt;
      accscalar_t sum = 0;

      // for all relevant output pixels
      int ot, oh, ow;
      for (ot = ostartT; ot < oendT; ++ot) {
        int kT = end_index(ot, osizeT, isizeT) - start_index(ot, osizeT, isizeT);
        for (oh = ostartH; oh < oendH; ++oh) {
          int kH = end_index(oh, osizeH, isizeH) - start_index(oh, osizeH, isizeH);
          for (ow = ostartW; ow < oendW; ++ow) {
            int kW = end_index(ow, osizeW, isizeW) - start_index(ow, osizeW, isizeW);
            const accscalar_t divide_factor = kW * kH * kT;
            sum += static_cast<accscalar_t>(ptr_gradOutput[oh*osizeW + ow]) / divide_factor;
          }
        }
        ptr_gradOutput += osizeH*osizeW; // next output frame
      }
      gradInput_dt[ih*isizeW + iw] = static_cast<scalar_t>(sum);
    }
  }
}

template <typename scalar_t, typename accscalar_t>
void adaptiveaveragegradinput_loop(
    scalar_t *gradInput_data, const scalar_t *gradOutput_data,
    int64_t totalZ,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW) {
  int64_t offsetZ = 0;
  dim3 threads(32, 8);
  // each H*W plane is processed by blocksH thread blocks
  int blocksH = std::max((int)(16L / totalZ), 1);
  while (totalZ > 0) {
    dim3 blocks(totalZ > 65535 ? 65535 : totalZ, blocksH);
    adaptiveaveragegradinput<scalar_t, accscalar_t>
      <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        gradInput_data, gradOutput_data,
        isizeT, isizeH, isizeW,
        osizeT, osizeH, osizeW,
        offsetZ);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    totalZ -= 65535;
    offsetZ += 65535;
  }
}

constexpr int kAdaptiveAvgPool3dGatherVec = 4;  // gradInput elements per thread, along W

// Fast backward (32-bit indexing): each thread gathers kAdaptiveAvgPool3dGatherVec
// consecutive gradInput elements of one row in a fixed order (bitwise
// reproducible, no atomics). With 0 <= a < b and a * c < 2^31,
// start_index(a, b, c) = (a * c) / b and end_index(a, b, c) = ((a + 1) * c - 1) / b + 1.
template <typename scalar_t, typename accscalar_t, bool DIVISIBLE>
C10_LAUNCH_BOUNDS_1(256)
__global__ void adaptiveaveragegradinput_fast(
    scalar_t* __restrict__ gradInput, const scalar_t* __restrict__ gradOutput,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW,
    at::cuda::detail::IntDivider<uint32_t> divIsizeT,
    at::cuda::detail::IntDivider<uint32_t> divIsizeH,
    at::cuda::detail::IntDivider<uint32_t> divIsizeW,
    at::cuda::detail::IntDivider<uint32_t> divOsizeT,
    at::cuda::detail::IntDivider<uint32_t> divOsizeH,
    at::cuda::detail::IntDivider<uint32_t> divOsizeW,
    at::cuda::detail::IntDivider<uint32_t> divGroupsW,
    int total, accscalar_t inv_window)
{
  constexpr int VEC = kAdaptiveAvgPool3dGatherVec;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  // index = ((plane * isizeH) + ih) * groupsW + group
  const auto qr = divGroupsW.divmod(index);
  const auto pr = divIsizeH.divmod(qr.div);
  const auto st = divIsizeT.divmod(pr.div);
  const int iw0 = static_cast<int>(qr.mod) * VEC;
  const int ih = pr.mod;
  const int plane = pr.div;
  const int d = st.div;
  const int it = st.mod;

  accscalar_t sum[VEC];
  if constexpr (DIVISIBLE) {
    // isize % osize == 0 in every dimension: one covering output, window
    // isize / osize. divOsize* hold the window sizes here.
    const int ot = divOsizeT.div(it), oh = divOsizeH.div(ih);
    const scalar_t* row = gradOutput + ((d * osizeT + ot) * osizeH + oh) * osizeW;
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      sum[v] = static_cast<accscalar_t>(row[divOsizeW.div(::min(iw0 + v, isizeW - 1))]) * inv_window;
    }
  } else {
    auto start = [](int a, int c, const at::cuda::detail::IntDivider<uint32_t>& b) {
      return static_cast<int>(b.div(a * c));
    };
    auto end = [](int a, int c, const at::cuda::detail::IntDivider<uint32_t>& b) {
      return static_cast<int>(b.div((a + 1) * c - 1)) + 1;
    };
    const int oT0 = start(it, osizeT, divIsizeT), oT1 = end(it, osizeT, divIsizeT);
    const int oH0 = start(ih, osizeH, divIsizeH), oH1 = end(ih, osizeH, divIsizeH);
    int oW0[VEC], oW1[VEC];
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      const int iw = ::min(iw0 + v, isizeW - 1);
      oW0[v] = start(iw, osizeW, divIsizeW);
      oW1[v] = end(iw, osizeW, divIsizeW);
      sum[v] = 0;
    }
    const scalar_t* gradOutputPlane = gradOutput + d * osizeT * osizeH * osizeW;
    for (int ot = oT0; ot < oT1; ++ot) {
      const accscalar_t wT = accscalar_t(1) /
          (end(ot, isizeT, divOsizeT) - start(ot, isizeT, divOsizeT));
      accscalar_t frameSum[VEC];
#pragma unroll
      for (int v = 0; v < VEC; ++v) {
        frameSum[v] = 0;
      }
      for (int oh = oH0; oh < oH1; ++oh) {
        const accscalar_t wH = accscalar_t(1) /
            (end(oh, isizeH, divOsizeH) - start(oh, isizeH, divOsizeH));
        const scalar_t* row = gradOutputPlane + (ot * osizeH + oh) * osizeW;
        accscalar_t rowSum[VEC];
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          rowSum[v] = 0;
        }
        for (int ow = oW0[0]; ow < oW1[VEC - 1]; ++ow) {
          const accscalar_t g = static_cast<accscalar_t>(row[ow]) /
              (end(ow, isizeW, divOsizeW) - start(ow, isizeW, divOsizeW));
#pragma unroll
          for (int v = 0; v < VEC; ++v) {
            if (ow >= oW0[v] && ow < oW1[v]) {
              rowSum[v] += g;
            }
          }
        }
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          frameSum[v] += rowSum[v] * wH;
        }
      }
#pragma unroll
      for (int v = 0; v < VEC; ++v) {
        sum[v] += frameSum[v] * wT;
      }
    }
  }

  scalar_t* out = gradInput + (plane * isizeH + ih) * isizeW + iw0;
#pragma unroll
  for (int v = 0; v < VEC; ++v) {
    if (iw0 + v < isizeW) {
      out[v] = static_cast<scalar_t>(sum[v]);
    }
  }
}

// 5D tensor B x D x T x H x w

void adaptive_avg_pool3d_out_cuda_template(
    Tensor& output,
    const Tensor& input_,
    IntArrayRef& output_size) {
  TensorArg output_arg{output, "output", 1};
  TensorArg input_arg{input_, "input_", 2};

  checkAllSameGPU("adaptive_avg_pool3d_cuda", {output_arg, input_arg});

  adaptive_avg_pool_check(input_, output, output_size, /*pooling_dims=*/3, "adaptive_avg_pool3d()");

  int64_t osizeT = output_size[0];
  int64_t osizeH = output_size[1];
  int64_t osizeW = output_size[2];

  int64_t sizeD, isizeT, isizeH, isizeW;
  int64_t istrideB, istrideD, istrideT, istrideH, istrideW;
  int64_t totalZ;

  const Tensor& input = input_.ndimension() == 4 ? input_ : input_.contiguous();

  if (input.ndimension() == 4) {
    sizeD = input.size(0);
    isizeT = input.size(1);
    isizeH = input.size(2);
    isizeW = input.size(3);

    istrideB = 0;
    istrideD = input.stride(0);
    istrideT = input.stride(1);
    istrideH = input.stride(2);
    istrideW = input.stride(3);

    output.resize_({sizeD, osizeT, osizeH, osizeW});

    totalZ = sizeD * osizeT;
  } else {
    int64_t sizeB = input.size(0);
    sizeD = input.size(1);
    isizeT = input.size(2);
    isizeH = input.size(3);
    isizeW = input.size(4);

    istrideB = input.stride(0);
    istrideD = input.stride(1);
    istrideT = input.stride(2);
    istrideH = input.stride(3);
    istrideW = input.stride(4);

    output.resize_({sizeB, sizeD, osizeT, osizeH, osizeW});

    totalZ = sizeB * sizeD * osizeT;
  }

  if (output.numel() == 0) {
    return;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
      input.scalar_type(), "adaptive_avg_pool3d_cuda", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;
        const scalar_t* input_data = input.const_data_ptr<scalar_t>();
        scalar_t* output_data = output.mutable_data_ptr<scalar_t>();

        adaptiveaveragepool_loop<scalar_t, accscalar_t>(
            input_data, output_data,
            totalZ,
            isizeT, isizeH, isizeW,
            osizeT, osizeH, osizeW,
            sizeD, istrideB, istrideD, istrideT, istrideH, istrideW);
      });
}

void adaptive_avg_pool3d_backward_out_cuda_template(
    Tensor& gradInput,
    const Tensor& gradOutput_,
    const Tensor& input) {
  TensorArg grad_input_arg{gradInput, "gradInput", 1};
  TensorArg grad_output_arg{gradOutput_, "gradOutput_", 2};
  TensorArg input_arg{input, "input", 3};

  adaptive_avg_pool_backward_check(
      gradInput, gradOutput_, input, /*pooling_dims=*/3, "adaptive_avg_pool3d_backward()");

  checkAllSameGPU(
      "adaptive_avg_pool3d_out_cuda",
      {grad_input_arg, grad_output_arg, input_arg});

  const Tensor gradOutput = gradOutput_.contiguous();

  gradInput.resize_as_(input);
  if (gradInput.numel() == 0) {
    return;
  }

  int64_t sizeD, isizeT, isizeH, isizeW;
  int64_t osizeT, osizeH, osizeW;
  int64_t totalZ;

  if (input.ndimension() == 4) {
    sizeD = input.size(0);
    isizeT = input.size(1);
    isizeH = input.size(2);
    isizeW = input.size(3);

    osizeT = gradOutput.size(1);
    osizeH = gradOutput.size(2);
    osizeW = gradOutput.size(3);
  } else {
    sizeD = input.size(1);
    isizeT = input.size(2);
    isizeH = input.size(3);
    isizeW = input.size(4);

    osizeT = gradOutput.size(2);
    osizeH = gradOutput.size(3);
    osizeW = gradOutput.size(4);
  }

  if (input.ndimension() == 4) {
    totalZ = sizeD * isizeT;
  } else {
    totalZ = input.size(0) * sizeD * isizeT;
  }

  // Every input pixel gathers its gradient from the outputs that cover it, in
  // a fixed order: deterministic, no atomics, for divisible and non-divisible
  // sizes alike.
  constexpr int VEC = kAdaptiveAvgPool3dGatherVec;
  const int64_t groupsW = (isizeW + VEC - 1) / VEC;
  const int64_t total = totalZ * isizeH * groupsW;
  const int64_t int_max = std::numeric_limits<int32_t>::max();
  const bool divisible = isizeT % osizeT == 0 && isizeH % osizeH == 0 && isizeW % osizeW == 0;
  const bool use_32bit = gradInput.numel() <= int_max && gradOutput.numel() <= int_max &&
      isizeT * osizeT <= int_max && isizeH * osizeH <= int_max && isizeW * osizeW <= int_max;

  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
      input.scalar_type(), "adaptive_avg_pool3d_backward_cuda", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        scalar_t* gradInput_data = gradInput.mutable_data_ptr<scalar_t>();
        const scalar_t* gradOutput_data = gradOutput.const_data_ptr<scalar_t>();

        if (!use_32bit) {
          adaptiveaveragegradinput_loop<scalar_t, accscalar_t>(
              gradInput_data, gradOutput_data,
              totalZ,
              isizeT, isizeH, isizeW,
              osizeT, osizeH, osizeW);
          return;
        }
        using at::cuda::detail::IntDivider;
        const dim3 grid(ceil_div(total, int64_t(256)));
        if (divisible) {
          adaptiveaveragegradinput_fast<scalar_t, accscalar_t, true>
            <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
              gradInput_data, gradOutput_data,
              isizeT, isizeH, isizeW, osizeT, osizeH, osizeW,
              IntDivider<uint32_t>(isizeT), IntDivider<uint32_t>(isizeH),
              IntDivider<uint32_t>(isizeW),
              IntDivider<uint32_t>(isizeT / osizeT), IntDivider<uint32_t>(isizeH / osizeH),
              IntDivider<uint32_t>(isizeW / osizeW),
              IntDivider<uint32_t>(groupsW), static_cast<int>(total),
              accscalar_t(1) / ((isizeT / osizeT) * (isizeH / osizeH) * (isizeW / osizeW)));
        } else {
          adaptiveaveragegradinput_fast<scalar_t, accscalar_t, false>
            <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
              gradInput_data, gradOutput_data,
              isizeT, isizeH, isizeW, osizeT, osizeH, osizeW,
              IntDivider<uint32_t>(isizeT), IntDivider<uint32_t>(isizeH),
              IntDivider<uint32_t>(isizeW),
              IntDivider<uint32_t>(osizeT), IntDivider<uint32_t>(osizeH),
              IntDivider<uint32_t>(osizeW),
              IntDivider<uint32_t>(groupsW), static_cast<int>(total), accscalar_t(0));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

} // namespace

Tensor& adaptive_avg_pool3d_out_cuda(const Tensor& input,
    IntArrayRef output_size,
    Tensor& output) {
  adaptive_avg_pool3d_out_cuda_template(output, input, output_size);
  return output;
}

Tensor adaptive_avg_pool3d_cuda(
    const Tensor& input,
    IntArrayRef output_size) {
  auto output = at::empty({0}, input.options());
  adaptive_avg_pool3d_out_cuda_template(output, input, output_size);
  return output;
}

Tensor& adaptive_avg_pool3d_backward_out_cuda(const Tensor& gradOutput_,
    const Tensor& input,
    Tensor& gradInput) {
  adaptive_avg_pool3d_backward_out_cuda_template(gradInput, gradOutput_, input);
  return gradInput;
}

Tensor adaptive_avg_pool3d_backward_cuda(
    const Tensor& gradOutput_,
    const Tensor& input) {
  auto gradInput = at::empty_like(input, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  adaptive_avg_pool3d_backward_out_cuda_template(gradInput, gradOutput_, input);
  return gradInput;
}

} // namespace at::native

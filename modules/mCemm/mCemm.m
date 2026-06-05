#include "mCemm.h"

@implementation GEMMEpilogueConfig

+ (instancetype)defaultConfig {
  GEMMEpilogueConfig *c = [[self alloc] init];
  c.features = EpilogueNone;
  c.activation = GEMMActivationNone;
  c.residualScale = 1.0f;
  c.clampMin = -FLT_MAX;
  c.clampMax = FLT_MAX;
  c.quantScale = 1.0f;
  c.quantZeroPoint = 0;
  c.quantOutputType = GEMMDataTypeINT32;
  c.roundingMode = RoundingNearestEven;
  c.reduceOp = GEMMReduceNone;
  c.layerNormEpsilon = 1e-5f;
  return c;
}

- (NSString *)featureTag {
  NSMutableArray *tags = [NSMutableArray array];
  if (self.hasAlpha)
    [tags addObject:@"a"];
  if (self.hasBeta)
    [tags addObject:@"b"];
  if (self.hasPerRowBias)
    [tags addObject:@"br"];
  if (self.hasResidual)
    [tags addObject:@"res"];
  if (self.hasClamp)
    [tags addObject:@"cl"];
  if (self.hasQuantize)
    [tags addObject:@"q"];
  if (self.reduceOp != GEMMReduceNone) {
    if (self.reduceOp == GEMMReduceSum)
      [tags addObject:@"sum"];
    else if (self.reduceOp == GEMMReduceMax)
      [tags addObject:@"max"];
  }
  if (self.hasLayerNorm)
    [tags addObject:@"ln"];
  if (self.activation != GEMMActivationNone) {
    if (self.activation == GEMMActivationReLU)
      [tags addObject:@"relu"];
    else if (self.activation == GEMMActivationGELU)
      [tags addObject:@"gelu"];
    else if (self.activation == GEMMActulationSiLU)
      [tags addObject:@"silu"];
  }
  return tags.count
             ? [NSString stringWithFormat:@"_%@",
                                          [tags componentsJoinedByString:@"_"]]
             : @"";
}

- (id)copyWithZone:(NSZone *)zone {
  GEMMEpilogueConfig *c = [[GEMMEpilogueConfig allocWithZone:zone] init];
  c.features = self.features;
  c.activation = self.activation;
  c.hasAlpha = self.hasAlpha;
  c.hasBeta = self.hasBeta;
  c.hasPerRowBias = self.hasPerRowBias;
  c.hasResidual = self.hasResidual;
  c.residualScale = self.residualScale;
  c.hasClamp = self.hasClamp;
  c.clampMin = self.clampMin;
  c.clampMax = self.clampMax;
  c.hasQuantize = self.hasQuantize;
  c.quantScale = self.quantScale;
  c.quantZeroPoint = self.quantZeroPoint;
  c.quantOutputType = self.quantOutputType;
  c.roundingMode = self.roundingMode;
  c.reduceOp = self.reduceOp;
  c.hasLayerNorm = self.hasLayerNorm;
  c.layerNormEpsilon = self.layerNormEpsilon;
  return c;
}
@end

@implementation GEMMBatchedConfig
- (id)copyWithZone:(NSZone *)zone {
  GEMMBatchedConfig *c = [[GEMMBatchedConfig allocWithZone:zone] init];
  c.isBatched = self.isBatched;
  c.batchSize = self.batchSize;
  c.isGrouped = self.isGrouped;
  c.interleavedBatch = self.interleavedBatch;
  return c;
}
@end

@implementation GEMMConvConfig
- (id)copyWithZone:(NSZone *)zone {
  GEMMConvConfig *c = [[GEMMConvConfig allocWithZone:zone] init];
  c.isImplicitConv = self.isImplicitConv;
  c.kernelHeight = self.kernelHeight;
  c.kernelWidth = self.kernelWidth;
  c.strideHeight = self.strideHeight;
  c.strideWidth = self.strideWidth;
  c.paddingHeight = self.paddingHeight;
  c.paddingWidth = self.paddingWidth;
  c.dilationHeight = self.dilationHeight;
  c.dilationWidth = self.dilationWidth;
  c.inputHeight = self.inputHeight;
  c.inputWidth = self.inputWidth;
  c.inputChannels = self.inputChannels;
  return c;
}
@end

@implementation GEMMKernelConfig

+ (instancetype)configWithType:(GEMMDataType)t
                     transpose:(GEMMTranspose)tr
                         tileM:(NSUInteger)bm
                         tileN:(NSUInteger)bn
                         tileK:(NSUInteger)bk
                         warpM:(NSUInteger)wm
                         warpN:(NSUInteger)wn {
  GEMMKernelConfig *c = [[self alloc] init];
  c.dataType = t;
  c.accumType = GEMMDataTypeFP32;
  c.transpose = tr;
  c.tileM = bm;
  c.tileN = bn;
  c.tileK = bk;
  c.warpM = wm;
  c.warpN = wn;
  c.epilogue = [GEMMEpilogueConfig defaultConfig];
  c.batched = [[GEMMBatchedConfig alloc] init];
  c.conv = [[GEMMConvConfig alloc] init];
  c.splitKFactor = 1;
  c.enableSwizzle = NO;
  return c;
}

- (NSUInteger)simdgroupsM {
  return self.tileM / self.warpM;
}
- (NSUInteger)simdgroupsN {
  return self.tileN / self.warpN;
}
- (NSUInteger)threadsPerThreadgroup {
  return [self simdgroupsM] * [self simdgroupsN] * 32;
}

- (id)copyWithZone:(NSZone *)zone {
  GEMMKernelConfig *c = [[GEMMKernelConfig allocWithZone:zone] init];
  c.dataType = self.dataType;
  c.accumType = self.accumType;
  c.transpose = self.transpose;
  c.tileM = self.tileM;
  c.tileN = self.tileN;
  c.tileK = self.tileK;
  c.warpM = self.warpM;
  c.warpN = self.warpN;
  c.epilogue = [self.epilogue copy];
  c.batched = [self.batched copy];
  c.conv = [self.conv copy];
  c.splitKFactor = self.splitKFactor;
  c.enableSwizzle = self.enableSwizzle;
  return c;
}
@end

static const NSUInteger kPad = 8;
static const NSUInteger kSwizzleLog = 3;

static NSString *MSLType(GEMMDataType t) {
  switch (t) {
  case GEMMDataTypeFP16:
    return @"half";
  case GEMMDataTypeFP32:
    return @"float";
  case GEMMDataTypeINT32:
    return @"int";
  default:
    return @"float";
  }
}

static NSString *TypeTag(GEMMDataType t) {
  switch (t) {
  case GEMMDataTypeFP16:
    return @"f16";
  case GEMMDataTypeFP32:
    return @"f32";
  case GEMMDataTypeINT32:
    return @"i32";
  default:
    return @"f32";
  }
}

@interface EpilogueGenerator : NSObject
+ (void)emitPrelude:(NSMutableString *)s;
+ (void)emitEpilogue:(NSMutableString *)s
              config:(GEMMKernelConfig *)c
           valueName:(NSString *)valName
             dstType:(NSString *)dstType
           hasOutput:(BOOL)hasOutput;
@end

static void E(NSMutableString *, NSString *);

@implementation EpilogueGenerator

+ (void)emitPrelude:(NSMutableString *)s {
  E(s, @"template<typename T, typename U>");
  E(s, @"U quantize_value(T val, float scale, int32_t zero_point, int "
       @"rounding_mode) {");
  E(s, @"  float scaled = val * scale;");
  E(s, @"  if (rounding_mode == 0) return (U)round(scaled);");
  E(s, @"  else if (rounding_mode == 1) return (U)round(scaled);");
  E(s, @"  else if (rounding_mode == 2) return (U)trunc(scaled);");
  E(s, @"  else if (rounding_mode == 3) return (U)ceil(scaled);");
  E(s, @"  else return (U)floor(scaled);");
  E(s, @"}");
  E(s, @"");

  E(s, @"template<typename T>");
  E(s, @"T layer_norm(T x, T mean, T var, T gamma, T beta, float eps) {");
  E(s, @"  return gamma * (x - mean) * rsqrt(var + (T)eps) + beta;");
  E(s, @"}");
  E(s, @"");
}

+ (void)emitEpilogue:(NSMutableString *)s
              config:(GEMMKernelConfig *)c
           valueName:(NSString *)valName
             dstType:(NSString *)dstType
           hasOutput:(BOOL)hasOutput {
  GEMMEpilogueConfig *ep = c.epilogue;
  NSString *U = MSLType(c.accumType);
  NSString *T = MSLType(c.dataType);

  E(s, @"      // Apply epilogue");
  E(s, [NSString stringWithFormat:@"      %@ val = %@;", U, valName]);

  if (ep.hasAlpha) {
    E(s, @"      val = (U)alpha * val;");
  }

  if (ep.hasBeta) {
    if (ep.hasPerRowBias) {
      E(s, @"      val += (U)beta * bias_row[gm];");
    } else if (ep.features & EpilogueBiasScalar) {
      E(s, @"      val += (U)beta * bias_scalar;");
    }
  }

  if (ep.hasResidual) {
    if (ep.residualScale != 1.0f) {
      E(s,
        [NSString
            stringWithFormat:@"      val += (U)%f * residual[gm * ldc + gn];",
                             ep.residualScale]);
    } else {
      E(s, @"      val += (U)residual[gm * ldc + gn];");
    }
  }

  if (ep.activation != GEMMActivationNone) {
    switch (ep.activation) {
    case GEMMActivationReLU:
      E(s, @"      val = max((U)0, val);");
      break;
    case GEMMActivationGELU:
      E(s, @"      U gk = (U)0.7978845608028654;");
      E(s, @"      U gc = (U)0.044715;");
      E(s, @"      U gi = gk * (val + gc * val * val * val);");
      E(s, @"      val = (U)0.5 * val * ((U)1 + tanh(gi));");
      break;
    case GEMMActulationSiLU:
      E(s, @"      val = val / ((U)1 + exp(-val));");
      break;
    case GEMMActivationHardSwish:
      E(s, @"      val = val * max((U)0, min((U)6, val + (U)3)) / (U)6;");
      break;
    default:
      break;
    }
  }

  if (ep.hasClamp) {
    E(s, [NSString stringWithFormat:@"      val = clamp(val, (U)%f, (U)%f);",
                                    ep.clampMin, ep.clampMax]);
  }

  if (ep.reduceOp != GEMMReduceNone) {
    E(s, @"      atomic_add_to_reduction(val, gm, gn);");
  }

  if (ep.hasLayerNorm) {
    E(s, @"      atomic_add_to_sum(val, gm);");
    E(s, @"      atomic_add_to_sq_sum(val * val, gm);");
  }

  if (ep.hasQuantize) {
    NSString *outType = MSLType(ep.quantOutputType);
    E(s, [NSString stringWithFormat:@"      %@ qval = quantize_value<float, "
                                    @"%@>(val, quant_scale, quant_zp, %d);",
                                    outType, outType, (int)ep.roundingMode]);
    if (hasOutput) {
      E(s, @"      C[gm * ldc + gn] = qval;");
    }
  } else if (hasOutput) {
    if (hasOutput) {
      E(s, [NSString stringWithFormat:@"      C[gm * ldc + gn] = (%@)val;", T]);
    }
  }
}

@end

static void E(NSMutableString *s, NSString *line) {
  [s appendString:line];
  [s appendString:@"\n"];
}

static NSString *TransTag(GEMMTranspose t) {
  switch (t) {
  case GEMMTransposeNN:
    return @"nn";
  case GEMMTransposeNT:
    return @"nt";
  case GEMMTransposeTN:
    return @"tn";
  case GEMMTransposeTT:
    return @"tt";
  default:
    return @"nn";
  }
}

static BOOL TransA(GEMMTranspose t) {
  return t == GEMMTransposeTN || t == GEMMTransposeTT;
}

static BOOL TransB(GEMMTranspose t) {
  return t == GEMMTransposeNT || t == GEMMTransposeTT;
}

@implementation GEMMKernelGenerator

+ (NSString *)functionNameForConfig:(GEMMKernelConfig *)c {
  NSMutableString *name = [NSMutableString string];
  [name appendFormat:@"gemm_%@_%@_%lux%lux%lu_w%lux%lu", TypeTag(c.dataType),
                     TransTag(c.transpose), (unsigned long)c.tileM,
                     (unsigned long)c.tileN, (unsigned long)c.tileK,
                     (unsigned long)c.warpM, (unsigned long)c.warpN];

  if (c.splitKFactor > 1) {
    [name appendFormat:@"_splitk%lu", (unsigned long)c.splitKFactor];
  }
  if (c.enableSwizzle) {
    [name appendString:@"_swizzle"];
  }
  if (c.batched.isBatched) {
    [name appendFormat:@"_batch%lu", (unsigned long)c.batched.batchSize];
    if (c.batched.isGrouped)
      [name appendString:@"g"];
    else if (c.batched.interleavedBatch)
      [name appendString:@"i"];
  }
  if (c.conv.isImplicitConv) {
    [name appendFormat:@"_conv%lux%lu", (unsigned long)c.conv.kernelHeight,
                       (unsigned long)c.conv.kernelWidth];
  }
  [name appendString:c.epilogue.featureTag];
  return name;
}

+ (void)emitPreludeInto:(NSMutableString *)s {
  E(s, @"#include <metal_stdlib>");
  E(s, @"#include <metal_simdgroup_matrix>");
  E(s, @"using namespace metal;");
  E(s, @"");
  [EpilogueGenerator emitPrelude:s];

  E(s, @"// Threadblock swizzle function for L2 locality");
  E(s, @"uint2 swizzle_tile(uint2 tile_id, uint grid_dim_x, uint "
       @"swizzle_log) {");
  E(s, @"  uint swizzle_mask = (1u << swizzle_log) - 1u;");
  E(s, @"  uint swizzle_bits = tile_id.x & swizzle_mask;");
  E(s, @"  uint base_x = tile_id.x & ~swizzle_mask;");
  E(s, @"  uint new_y = (tile_id.y << swizzle_log) | swizzle_bits;");
  E(s, @"  uint new_x = base_x;");
  E(s, @"  return uint2(new_x, new_y);");
  E(s, @"}");
  E(s, @"");

  E(s, @"// Im2col for implicit GEMM convolution");
  E(s, @"template<typename T>");
  E(s, @"T im2col_load(device const T* input, uint n, uint c, uint h, uint w,");
  E(s, @"            uint input_h, uint input_w, uint input_c,");
  E(s, @"            uint kernel_h, uint kernel_w, "
       @"uint stride_h, uint stride_w,");
  E(s, @"            uint pad_h, uint pad_w, "
       @"uint dilation_h, uint dilation_w) {");
  E(s, @"  uint out_h = h;");
  E(s, @"  uint out_w = w;");
  E(s, @"  uint in_h = out_h * stride_h - pad_h + kernel_h * dilation_h;");
  E(s, @"  uint in_w = out_w * stride_w - pad_w + kernel_w * dilation_w;");
  E(s, @"  if (in_h < input_h && in_w < input_w && c < input_c) {");
  E(s, @"    return input[((n * input_h + in_h) * input_w + in_w) "
       @"* input_c + c];");
  E(s, @"  }");
  E(s, @"  return (T)0;");
  E(s, @"}");
  E(s, @"");
}

/*
 * Emits the batch-index + pointer setup at the top of a batched kernel.
 * For grouped GEMM each batch entry has its own M/N/K and pointer;
 * for interleaved the batch dimension strides A but not B;
 * for strided (default) all three matrices stride uniformly.
 */
+ (void)emitBatchedPrologue:(NSMutableString *)s config:(GEMMKernelConfig *)c {
  if (!c.batched.isBatched)
    return;

  if (c.batched.isGrouped) {
    E(s, @"  uint batch_idx = tgid.z;");
    E(s, @"  uint M = batch_M[batch_idx];");
    E(s, @"  uint N = batch_N[batch_idx];");
    E(s, @"  uint K = batch_K[batch_idx];");
    E(s, @"  uint lda = batch_lda[batch_idx];");
    E(s, @"  uint ldb = batch_ldb[batch_idx];");
    E(s, @"  uint ldc = batch_ldc[batch_idx];");
    E(s, @"  device const T* A = A_ptrs[batch_idx];");
    E(s, @"  device const T* B = B_ptrs[batch_idx];");
    E(s, @"  device U* C = C_ptrs[batch_idx];");
  } else if (c.batched.interleavedBatch) {
    E(s, @"  uint batch_idx = tgid.z;");
    E(s, @"  uint batch_offset = batch_idx * M * K;");
    E(s, @"  A += batch_offset;");
    E(s, @"  B += batch_idx * K * N;");
    E(s, @"  C += batch_idx * M * N;");
  } else {
    E(s, @"  uint batch_idx = tgid.z;");
    E(s, @"  uint batch_stride_A = M * K;");
    E(s, @"  uint batch_stride_B = K * N;");
    E(s, @"  uint batch_stride_C = M * N;");
    E(s, @"  A = A + batch_idx * batch_stride_A;");
    E(s, @"  B = B + batch_idx * batch_stride_B;");
    E(s, @"  C = C + batch_idx * batch_stride_C;");
  }
}

/*
 * Emits the conv parameter block at the top of a conv kernel.
 * M = N_out * H_out * W_out, K = C_in * kH * kW.
 * We derive the im2col coordinates from the flat k_block index
 * so the rest of the tiling loop stays unchanged.
 */
+ (void)emitConvPrologue:(NSMutableString *)s config:(GEMMKernelConfig *)c {
  if (!c.conv.isImplicitConv)
    return;

  E(s, @"  // Conv spatial dims derived from constant buffers");
  E(s, @"  uint conv_n = tgid.z;");
  E(s, @"  uint out_pixels = M;");
}

+ (void)emitKernelSignature:(NSMutableString *)s
                     config:(GEMMKernelConfig *)c
                   funcName:(NSString *)fn {
  NSString *T = MSLType(c.dataType);
  NSString *U = MSLType(c.accumType);

  [s appendFormat:@"kernel void %@(\n", fn];

  if (c.conv.isImplicitConv) {
    /*
     * Conv kernels take the raw input tensor instead of a pre-packed A matrix;
     * im2col_load virtualises the A access in the tile loop below.
     */
    [s appendFormat:@"    device const %@* input [[buffer(0)]],\n", T];
  } else {
    [s appendFormat:@"    device const %@* A [[buffer(0)]],\n", T];
  }
  [s appendFormat:@"    device const %@* B [[buffer(1)]],\n", T];
  [s appendFormat:@"    device %@* C [[buffer(2)]],\n", T];
  E(s, @"    constant uint& M [[buffer(3)]],");
  E(s, @"    constant uint& N [[buffer(4)]],");
  E(s, @"    constant uint& K [[buffer(5)]],");
  E(s, @"    constant uint& lda [[buffer(6)]],");
  E(s, @"    constant uint& ldb [[buffer(7)]],");
  E(s, @"    constant uint& ldc [[buffer(8)]],");

  int bufIdx = 9;
  GEMMEpilogueConfig *ep = c.epilogue;
  if (ep.hasAlpha) {
    [s appendFormat:@"    constant float& alpha [[buffer(%d)]],\n", bufIdx++];
  }
  if (ep.hasBeta) {
    [s appendFormat:@"    constant float& beta [[buffer(%d)]],\n", bufIdx++];
    if (ep.hasPerRowBias) {
      [s appendFormat:@"    device const float* bias_row [[buffer(%d)]],\n",
                      bufIdx++];
    } else if (ep.features & EpilogueBiasScalar) {
      [s appendFormat:@"    device const float* bias_scalar [[buffer(%d)]],\n",
                      bufIdx++];
    } else {
      [s appendFormat:@"    device const float* bias_col [[buffer(%d)]],\n",
                      bufIdx++];
    }
  }
  if (ep.hasResidual) {
    [s appendFormat:@"    device const %@* residual [[buffer(%d)]],\n", T,
                    bufIdx++];
  }
  if (ep.hasQuantize) {
    [s appendFormat:@"    constant float& quant_scale [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant int& quant_zp [[buffer(%d)]],\n", bufIdx++];
  }
  if (ep.reduceOp != GEMMReduceNone) {
    [s appendFormat:@"    device float* reduction_out [[buffer(%d)]],\n",
                    bufIdx++];
  }
  if (ep.hasClamp) {
    [s appendFormat:@"    constant float& clamp_min [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant float& clamp_max [[buffer(%d)]],\n",
                    bufIdx++];
  }
  if (ep.hasLayerNorm) {
    [s appendFormat:@"    constant float& ln_mean [[buffer(%d)]],\n", bufIdx++];
    [s appendFormat:@"    constant float& ln_var [[buffer(%d)]],\n", bufIdx++];
    [s appendFormat:@"    constant float& ln_gamma [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant float& ln_beta [[buffer(%d)]],\n", bufIdx++];
    [s appendFormat:@"    constant float& ln_eps [[buffer(%d)]],\n", bufIdx++];
    [s appendFormat:@"    device const float* gamma [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    device const float* beta [[buffer(%d)]],\n",
                    bufIdx++];
  }

  if (c.splitKFactor > 1) {
    [s appendFormat:@"    device %@* splitK_accum [[buffer(%d)]],\n", U,
                    bufIdx++];
    [s appendFormat:@"    constant uint& splitK_stride [[buffer(%d)]],\n",
                    bufIdx++];
  }

  if (c.batched.isBatched) {
    if (c.batched.isGrouped) {
      [s appendFormat:@"    device const uint* batch_M [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const uint* batch_N [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const uint* batch_K [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const uint* batch_lda [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const uint* batch_ldb [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const uint* batch_ldc [[buffer(%d)]],\n",
                      bufIdx++];
      /*
       * Pointer arrays for grouped GEMM, each entry is a device pointer.
       * Metal doesn't allow device** directly so we use a flat buffer of
       * uint64_t and reinterpret; declare as opaque byte buffers here.
       */
      [s appendFormat:@"    device const ulong* A_ptrs [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device const ulong* B_ptrs [[buffer(%d)]],\n",
                      bufIdx++];
      [s appendFormat:@"    device ulong* C_ptrs [[buffer(%d)]],\n", bufIdx++];
    } else {
      /* strided and interleaved share the same signature */
      [s appendFormat:@"    constant uint& batch_count [[buffer(%d)]],\n",
                      bufIdx++];
    }
  }

  if (c.conv.isImplicitConv) {
    [s appendFormat:@"    constant uint& conv_input_h [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_input_w [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_input_c [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_kernel_h [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_kernel_w [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_stride_h [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_stride_w [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_pad_h [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_pad_w [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_dilation_h [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_dilation_w [[buffer(%d)]],\n",
                    bufIdx++];
    [s appendFormat:@"    constant uint& conv_out_w [[buffer(%d)]],\n",
                    bufIdx++];
  }

  E(s, @"    uint3 tgid [[threadgroup_position_in_grid]],");
  E(s, @"    uint sgid [[simdgroup_index_in_threadgroup]],");
  E(s, @"    uint tidx [[thread_index_in_threadgroup]]) {");
}

+ (void)emitKernelInto:(NSMutableString *)s config:(GEMMKernelConfig *)c {
  NSAssert(c.tileM % c.warpM == 0, @"tileM must be multiple of warpM");
  NSAssert(c.tileN % c.warpN == 0, @"tileN must be multiple of warpN");
  NSAssert(c.warpM % 8 == 0, @"warpM multiple of 8");
  NSAssert(c.warpN % 8 == 0, @"warpN multiple of 8");

  NSString *T = MSLType(c.dataType);
  NSString *U = MSLType(c.accumType);
  NSString *fn = [self functionNameForConfig:c];

  NSUInteger sgN = [c simdgroupsN];
  NSUInteger nThreads = [c threadsPerThreadgroup];
  NSUInteger nfragM = c.warpM / 8;
  NSUInteger nfragN = c.warpN / 8;
  NSUInteger sA = c.tileK + kPad;
  NSUInteger sB = c.tileN + kPad;

  E(s, @"/*");
  E(s, @" * GEMM kernel with Split-K and threadblock swizzle");
  E(s, @" */");

  [self emitKernelSignature:s config:c funcName:fn];
  E(s, @"");

  [s appendFormat:@"  const uint BM = %lu;\n", (unsigned long)c.tileM];
  [s appendFormat:@"  const uint BN = %lu;\n", (unsigned long)c.tileN];
  [s appendFormat:@"  const uint BK = %lu;\n", (unsigned long)c.tileK];
  [s appendFormat:@"  const uint WM = %lu;\n", (unsigned long)c.warpM];
  [s appendFormat:@"  const uint WN = %lu;\n", (unsigned long)c.warpN];
  [s appendFormat:@"  const uint SG_N = %lu;\n", (unsigned long)sgN];
  [s appendFormat:@"  const uint NFM = %lu;\n", (unsigned long)nfragM];
  [s appendFormat:@"  const uint NFN = %lu;\n", (unsigned long)nfragN];
  [s appendFormat:@"  const uint SA = %lu;\n", (unsigned long)sA];
  [s appendFormat:@"  const uint SB = %lu;\n", (unsigned long)sB];
  [s appendFormat:@"  const uint NTHREADS = %lu;\n", (unsigned long)nThreads];
  [s appendFormat:@"  using T = %@;\n", T];
  [s appendFormat:@"  using U = %@;\n", U];
  E(s, @"");

  [s appendFormat:@"  threadgroup %@ As[2 * BM * SA];\n", T];
  [s appendFormat:@"  threadgroup %@ Bs[2 * BK * SB];\n", T];
  [s appendFormat:@"  threadgroup %@ Cs[BM * BN];\n", U];

  GEMMEpilogueConfig *ep = c.epilogue;
  if (ep.reduceOp != GEMMReduceNone) {
    E(s, @"  threadgroup float reduce_local[BM * BN];");
  }

  E(s, @"");

  if (c.batched.isBatched) {
    [self emitBatchedPrologue:s config:c];
    E(s, @"");
  }

  if (c.conv.isImplicitConv) {
    [self emitConvPrologue:s config:c];
    E(s, @"");
  }

  if (c.enableSwizzle) {
    E(s, @"  // Apply threadblock swizzle for L2 locality");
    E(s, [NSString stringWithFormat:@"  uint2 swizzled = swizzle_tile("
                                    @"uint2(tgid.x, tgid.y), "
                                    @"(N + BN - 1) / BN, %lu);",
                                    (unsigned long)kSwizzleLog]);
    E(s, @"  uint blockN_swizzled = swizzled.x;");
    E(s, @"  uint blockM_swizzled = swizzled.y;");
    E(s, @"  uint blockM = blockM_swizzled * BM;");
    E(s, @"  uint blockN = blockN_swizzled * BN;");
  } else {
    E(s, @"  uint blockM = tgid.y * BM;");
    E(s, @"  uint blockN = tgid.x * BN;");
  }

  E(s, @"  uint sg_m = sgid / SG_N;");
  E(s, @"  uint sg_n = sgid % SG_N;");

  if (c.splitKFactor > 1) {
    E(s, @"  // Split-K: each threadgroup processes a slice of K");
    [s appendFormat:@"  const uint SPLIT_K = %lu;\n",
                    (unsigned long)c.splitKFactor];
    E(s, @"  const uint K_per_split = (K + SPLIT_K - 1) / SPLIT_K;");
    E(s, @"  const uint k_start = tgid.z * K_per_split;");
    E(s, @"  const uint k_end = min(K, k_start + K_per_split);");
    E(s, @"");
  }

  [s appendFormat:@"  simdgroup_matrix<%@,8,8> acc[NFM][NFN];\n", U];
  E(s, @"  for (uint i = 0; i < NFM; i++)");
  E(s, @"    for (uint j = 0; j < NFN; j++)");
  [s appendFormat:@"      acc[i][j] = "
                  @"make_filled_simdgroup_matrix<%@,8,8>((%@)0);\n",
                  U, U];
  E(s, @"");

  if (c.splitKFactor > 1) {
    E(s, @"  // Split-K main loop");
    E(s, @"  for (uint k_block = k_start; k_block < k_end; k_block += BK) {");
    E(s, @"    uint k_remain = min(BK, k_end - k_block);");
  } else {
    E(s, @"  for (uint k_block = 0; k_block < K; k_block += BK) {");
    E(s, @"    uint k_remain = min(BK, K - k_block);");
  }

  E(s, @"    // Cooperative load A tile");
  E(s, @"    threadgroup_barrier(mem_flags::mem_threadgroup);");
  E(s, @"    for (uint idx = tidx; idx < BM * BK; idx += NTHREADS) {");
  E(s, @"      uint row = idx / BK;");
  E(s, @"      uint col = idx % BK;");
  E(s, @"      uint g_row = blockM + row;");
  E(s, @"      uint g_col = k_block + col;");

  if (c.conv.isImplicitConv) {
    /*
     * For implicit conv the K axis encodes (kh, kw, c_in) jointly.
     * We decompose g_col back into those three coordinates and delegate
     * to im2col_load; g_row is the flat output pixel index (n, oh, ow).
     */
    E(s, @"      uint kw_idx = g_col % conv_kernel_w;");
    E(s, @"      uint kh_idx = (g_col / conv_kernel_w) % conv_kernel_h;");
    E(s, @"      uint c_idx  = g_col / (conv_kernel_h * conv_kernel_w);");
    E(s, @"      uint pix    = g_row;");
    E(s, @"      uint p_w    = pix % conv_out_w;");
    E(s, @"      uint p_h    = pix / conv_out_w;");
    E(s, @"      As[row * SA + col] = im2col_load<T>(");
    E(s, @"          input, conv_n, c_idx, p_h, p_w,");
    E(s, @"          conv_input_h, conv_input_w, conv_input_c,");
    E(s, @"          kh_idx, kw_idx,");
    E(s, @"          conv_stride_h, conv_stride_w,");
    E(s, @"          conv_pad_h, conv_pad_w,");
    E(s, @"          conv_dilation_h, conv_dilation_w);");
  } else if (TransA(c.transpose)) {
    E(s, @"      As[row * SA + col] = (g_row < M && g_col < K) "
         @"? A[g_col * lda + g_row] : (T)0;");
  } else {
    E(s, @"      As[row * SA + col] = (g_row < M && g_col < K) "
         @"? A[g_row * lda + g_col] : (T)0;");
  }
  E(s, @"    }");

  E(s, @"    // Cooperative load B tile");
  E(s, @"    for (uint idx = tidx; idx < BK * BN; idx += NTHREADS) {");
  E(s, @"      uint row = idx / BN;");
  E(s, @"      uint col = idx % BN;");
  E(s, @"      uint g_row = k_block + row;");
  E(s, @"      uint g_col = blockN + col;");

  if (TransB(c.transpose)) {
    E(s, @"      Bs[row * SB + col] = (g_row < K && g_col < N) "
         @"? B[g_col * ldb + g_row] : (T)0;");
  } else {
    E(s, @"      Bs[row * SB + col] = (g_row < K && g_col < N) "
         @"? B[g_row * ldb + g_col] : (T)0;");
  }
  E(s, @"    }");
  E(s, @"    threadgroup_barrier(mem_flags::mem_threadgroup);");

  E(s, @"    // Compute using simdgroup_matrix");
  E(s, @"    for (uint k = 0; k < BK; k += 8) {");
  for (NSUInteger i = 0; i < nfragM; i++) {
    for (NSUInteger j = 0; j < nfragN; j++) {
      [s appendFormat:@"      simdgroup_matrix<%@,8,8> a_frag%lu_%lu;\n", T,
                      (unsigned long)i, (unsigned long)j];
      [s appendFormat:@"      simdgroup_matrix<%@,8,8> b_frag%lu_%lu;\n", T,
                      (unsigned long)i, (unsigned long)j];
    }
  }

  for (NSUInteger i = 0; i < nfragM; i++) {
    for (NSUInteger j = 0; j < nfragN; j++) {
      [s appendFormat:@"      simdgroup_load(a_frag%lu_%lu, "
                      @"As + (sg_m * WM + %lu) * SA + k, SA);\n",
                      (unsigned long)i, (unsigned long)j,
                      (unsigned long)(i * 8)];
      [s appendFormat:@"      simdgroup_load(b_frag%lu_%lu, "
                      @"Bs + k * SB + (sg_n * WN + %lu), SB);\n",
                      (unsigned long)i, (unsigned long)j,
                      (unsigned long)(j * 8)];
      [s appendFormat:@"      simdgroup_multiply_accumulate(acc[%lu][%lu], "
                      @"a_frag%lu_%lu, b_frag%lu_%lu, acc[%lu][%lu]);\n",
                      (unsigned long)i, (unsigned long)j, (unsigned long)i,
                      (unsigned long)j, (unsigned long)i, (unsigned long)j,
                      (unsigned long)i, (unsigned long)j];
    }
  }
  E(s, @"    }");
  E(s, @"  }");
  E(s, @"");

  E(s, @"  // Store results to shared memory");
  E(s, @"  for (uint i = 0; i < NFM; i++) {");
  E(s, @"    for (uint j = 0; j < NFN; j++) {");
  E(s, @"      uint sm = sg_m * WM + i * 8;");
  E(s, @"      uint sn = sg_n * WN + j * 8;");
  E(s, @"      simdgroup_store(acc[i][j], Cs, BN, ulong2(sn, sm), false);");
  E(s, @"    }");
  E(s, @"  }");
  E(s, @"  threadgroup_barrier(mem_flags::mem_threadgroup);");
  E(s, @"");

  if (c.splitKFactor > 1) {
    E(s, @"  // Split-K: accumulate to global split-K buffer");
    E(s, @"  for (uint idx = tidx; idx < BM * BN; idx += NTHREADS) {");
    E(s, @"    uint m = idx / BN;");
    E(s, @"    uint n = idx % BN;");
    E(s, @"    uint gm = blockM + m;");
    E(s, @"    uint gn = blockN + n;");
    E(s, @"    if (gm < M && gn < N) {");
    E(s, @"      uint split_idx = tgid.z;");
    E(s, @"      uint global_idx = split_idx * splitK_stride + gm * N + gn;");
    E(s, @"      splitK_accum[global_idx] = Cs[m * BN + n];");
    E(s, @"    }");
    E(s, @"  }");
  } else {
    E(s, @"  // Write output with epilogue");
    E(s, @"  for (uint idx = tidx; idx < BM * BN; idx += NTHREADS) {");
    E(s, @"    uint m = idx / BN;");
    E(s, @"    uint n = idx % BN;");
    E(s, @"    uint gm = blockM + m;");
    E(s, @"    uint gn = blockN + n;");
    E(s, @"    if (gm < M && gn < N) {");

    [EpilogueGenerator emitEpilogue:s
                             config:c
                          valueName:@"Cs[m * BN + n]"
                            dstType:T
                          hasOutput:YES];

    E(s, @"    }");
    E(s, @"  }");
  }

  if (ep.reduceOp != GEMMReduceNone) {
    E(s, @"  threadgroup_barrier(mem_flags::mem_threadgroup);");
    E(s, @"  if (tidx == 0) {");
    if (ep.reduceOp == GEMMReduceSum) {
      E(s, @"    float sum = 0.0f;");
      E(s, @"    for (uint i = 0; i < BM * BN; i++) "
           @"sum += reduce_local[i];");
      E(s, @"    reduction_out[tgid.y * grid.x + tgid.x] = sum;");
    } else if (ep.reduceOp == GEMMReduceMax) {
      E(s, @"    float max_val = -INFINITY;");
      E(s, @"    for (uint i = 0; i < BM * BN; i++) "
           @"max_val = max(max_val, reduce_local[i]);");
      E(s, @"    reduction_out[tgid.y * grid.x + tgid.x] = max_val;");
    }
    E(s, @"  }");
  }

  E(s, @"}");
  E(s, @"");
}

+ (void)emitSplitKReduceKernel:(NSMutableString *)s
                        config:(GEMMKernelConfig *)c {
  if (c.splitKFactor <= 1)
    return;

  NSString *T = MSLType(c.dataType);
  NSString *U = MSLType(c.accumType);

  E(s, @"// Split-K reduction kernel");
  [s appendFormat:@"kernel void gemm_splitK_reduce_%@(\n", TypeTag(c.dataType)];
  [s appendFormat:@"    device const %@* splitK_accum [[buffer(0)]],\n", U];
  [s appendFormat:@"    device %@* C [[buffer(1)]],\n", T];
  E(s, @"    constant uint& M [[buffer(2)]],");
  E(s, @"    constant uint& N [[buffer(3)]],");
  E(s,
    [NSString stringWithFormat:@"    constant uint& SPLIT_K [[buffer(4)]],"]);
  E(s, @"    constant uint& ldc [[buffer(5)]],");

  int bufIdx = 6;
  GEMMEpilogueConfig *ep = c.epilogue;
  if (ep.hasAlpha) {
    [s appendFormat:@"    constant float& alpha [[buffer(%d)]],\n", bufIdx++];
  }
  if (ep.hasBeta) {
    [s appendFormat:@"    constant float& beta [[buffer(%d)]],\n", bufIdx++];
    if (ep.hasPerRowBias) {
      [s appendFormat:@"    device const float* bias_row [[buffer(%d)]],\n",
                      bufIdx++];
    } else if (ep.features & EpilogueBiasScalar) {
      [s appendFormat:@"    device const float* bias_scalar [[buffer(%d)]],\n",
                      bufIdx++];
    } else {
      [s appendFormat:@"    device const float* bias_col [[buffer(%d)]],\n",
                      bufIdx++];
    }
  }

  E(s, @"    uint2 gid [[thread_position_in_grid]]) {");
  E(s, @"  uint row = gid.y;");
  E(s, @"  uint col = gid.x;");
  E(s, @"  if (row >= M || col >= N) return;");
  [s appendFormat:@"  using T = %@;\n", T];
  [s appendFormat:@"  using U = %@;\n", U];
  E(s, @"");
  E(s, @"  float sum = 0.0f;");
  E(s, @"  for (uint k = 0; k < SPLIT_K; k++) {");
  E(s, @"    sum += splitK_accum[k * M * N + row * N + col];");
  E(s, @"  }");

  [EpilogueGenerator emitEpilogue:s
                           config:c
                        valueName:@"sum"
                          dstType:T
                        hasOutput:YES];

  E(s, @"}");
  E(s, @"");
}

+ (NSString *)sourceForConfig:(GEMMKernelConfig *)c {
  NSMutableString *s = [NSMutableString string];
  [self emitPreludeInto:s];
  [self emitKernelInto:s config:c];
  if (c.splitKFactor > 1) {
    [self emitSplitKReduceKernel:s config:c];
  }
  return s;
}

+ (NSString *)libraryForConfigs:(NSArray<GEMMKernelConfig *> *)cs {
  NSMutableString *s = [NSMutableString string];
  [self emitPreludeInto:s];
  for (GEMMKernelConfig *c in cs) {
    [self emitKernelInto:s config:c];
    if (c.splitKFactor > 1) {
      [self emitSplitKReduceKernel:s config:c];
    }
  }
  return s;
}
@end

// MARK: - Config.json helpers

GEMMDataType DataTypeFromString(NSString *str) {
  if ([str isEqualToString:@"f16"])
    return GEMMDataTypeFP16;
  if ([str isEqualToString:@"f32"])
    return GEMMDataTypeFP32;
  if ([str isEqualToString:@"i32"])
    return GEMMDataTypeINT32;
  return GEMMDataTypeFP32;
}

GEMMTranspose TransposeFromString(NSString *str) {
  if ([str isEqualToString:@"nn"])
    return GEMMTransposeNN;
  if ([str isEqualToString:@"nt"])
    return GEMMTransposeNT;
  if ([str isEqualToString:@"tn"])
    return GEMMTransposeTN;
  if ([str isEqualToString:@"tt"])
    return GEMMTransposeTT;
  return GEMMTransposeNN;
}

GEMMActivation ActivationFromString(NSString *str) {
  if ([str isEqualToString:@"none"])
    return GEMMActivationNone;
  if ([str isEqualToString:@"relu"])
    return GEMMActivationReLU;
  if ([str isEqualToString:@"gelu"])
    return GEMMActivationGELU;
  if ([str isEqualToString:@"silu"])
    return GEMMActulationSiLU;
  if ([str isEqualToString:@"hardswish"])
    return GEMMActivationHardSwish;
  return GEMMActivationNone;
}

NSUInteger FeatureBitsForEpilogue(GEMMEpilogueConfig *ep) {
  NSUInteger bits = EpilogueNone;
  if (ep.hasAlpha)
    bits |= EpilogueAlpha;
  if (ep.hasBeta)
    bits |= EpilogueBeta;
  if (ep.hasPerRowBias)
    bits |= EpilogueBiasPerRow;
  if (ep.hasResidual)
    bits |= EpilogueResidual;
  if (ep.hasClamp)
    bits |= EpilogueClamp;
  if (ep.hasQuantize)
    bits |= EpilogueQuantize;
  if (ep.reduceOp != GEMMReduceNone)
    bits |= EpilogueReduce;
  if (ep.hasLayerNorm)
    bits |= EpilogueLayerNorm;
  if (ep.activation != GEMMActivationNone)
    bits |= EpilogueActivation;
  return bits;
}

void ApplyDictToConfig(GEMMKernelConfig *c, NSDictionary *dict) {
  if (!dict)
    return;

  if (dict[@"tileM"])
    c.tileM = [dict[@"tileM"] unsignedIntegerValue];
  if (dict[@"tileN"])
    c.tileN = [dict[@"tileN"] unsignedIntegerValue];
  if (dict[@"tileK"])
    c.tileK = [dict[@"tileK"] unsignedIntegerValue];
  if (dict[@"warpM"])
    c.warpM = [dict[@"warpM"] unsignedIntegerValue];
  if (dict[@"warpN"])
    c.warpN = [dict[@"warpN"] unsignedIntegerValue];

  if (dict[@"activation"])
    c.epilogue.activation = ActivationFromString(dict[@"activation"]);

  if (dict[@"alpha"])
    c.epilogue.hasAlpha = [dict[@"alpha"] boolValue];
  if (dict[@"beta"])
    c.epilogue.hasBeta = [dict[@"beta"] boolValue];
  if (dict[@"bias"])
    c.epilogue.hasPerRowBias = [dict[@"bias"] boolValue];

  if (dict[@"batched"]) {
    NSDictionary *b = dict[@"batched"];
    c.batched.isBatched = YES;
    if (b[@"batchSize"])
      c.batched.batchSize = [b[@"batchSize"] unsignedIntegerValue];
    if (b[@"grouped"])
      c.batched.isGrouped = [b[@"grouped"] boolValue];
    if (b[@"interleaved"])
      c.batched.interleavedBatch = [b[@"interleaved"] boolValue];
  }

  if (dict[@"conv"]) {
    NSDictionary *cv = dict[@"conv"];
    c.conv.isImplicitConv = YES;
    if (cv[@"kernelH"])
      c.conv.kernelHeight = [cv[@"kernelH"] unsignedIntegerValue];
    if (cv[@"kernelW"])
      c.conv.kernelWidth = [cv[@"kernelW"] unsignedIntegerValue];
    if (cv[@"strideH"])
      c.conv.strideHeight = [cv[@"strideH"] unsignedIntegerValue];
    if (cv[@"strideW"])
      c.conv.strideWidth = [cv[@"strideW"] unsignedIntegerValue];
    if (cv[@"padH"])
      c.conv.paddingHeight = [cv[@"padH"] unsignedIntegerValue];
    if (cv[@"padW"])
      c.conv.paddingWidth = [cv[@"padW"] unsignedIntegerValue];
    if (cv[@"dilationH"])
      c.conv.dilationHeight = [cv[@"dilationH"] unsignedIntegerValue];
    if (cv[@"dilationW"])
      c.conv.dilationWidth = [cv[@"dilationW"] unsignedIntegerValue];
    if (cv[@"inputH"])
      c.conv.inputHeight = [cv[@"inputH"] unsignedIntegerValue];
    if (cv[@"inputW"])
      c.conv.inputWidth = [cv[@"inputW"] unsignedIntegerValue];
    if (cv[@"inputC"])
      c.conv.inputChannels = [cv[@"inputC"] unsignedIntegerValue];
  }

  c.epilogue.features = FeatureBitsForEpilogue(c.epilogue);
}

GEMMKernelConfig *MakeConfig(NSString *dtypeStr, NSString *transStr,
                             NSDictionary *defaults) {
  GEMMDataType dt = DataTypeFromString(dtypeStr);
  GEMMTranspose tr = TransposeFromString(transStr);
  GEMMKernelConfig *c = [GEMMKernelConfig configWithType:dt
                                               transpose:tr
                                                   tileM:128
                                                   tileN:128
                                                   tileK:32
                                                   warpM:64
                                                   warpN:64];
  ApplyDictToConfig(c, defaults);
  return c;
}

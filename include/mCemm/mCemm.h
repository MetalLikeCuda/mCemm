#import <Foundation/Foundation.h>

typedef NS_ENUM(NSInteger, GEMMDataType) {
  GEMMDataTypeFP16,
  GEMMDataTypeFP32,
  GEMMDataTypeINT32,
};

typedef NS_ENUM(NSInteger, GEMMTranspose) {
  GEMMTransposeNN,
  GEMMTransposeNT,
  GEMMTransposeTN,
  GEMMTransposeTT,
};

typedef NS_ENUM(NSInteger, GEMMActivation) {
  GEMMActivationNone,
  GEMMActivationReLU,
  GEMMActivationGELU,
  GEMMActulationSiLU,
  GEMMActivationHardSwish,
};

typedef NS_ENUM(NSInteger, GEMMReduceOp) {
  GEMMReduceNone,
  GEMMReduceSum,
  GEMMReduceColumnSum,
  GEMMReduceMax,
};

typedef NS_ENUM(NSInteger, RoundingMode) {
  RoundingNearestEven,
  RoundingNearestAway,
  RoundingTruncate,
  RoundingCeil,
  RoundingFloor,
};

typedef NS_OPTIONS(NSUInteger, EpilogueFeatures) {
  EpilogueNone = 0,
  EpilogueAlpha = 1 << 0,
  EpilogueBeta = 1 << 1,
  EpilogueBiasPerRow = 1 << 2,
  EpilogueBiasScalar = 1 << 3,
  EpilogueResidual = 1 << 4,
  EpilogueResidualScale = 1 << 5,
  EpilogueClamp = 1 << 6,
  EpilogueQuantize = 1 << 7,
  EpilogueActivation = 1 << 8,
  EpilogueReduce = 1 << 9,
  EpilogueScaleOnly = 1 << 10,
  EpilogueDRelu = 1 << 11,
  EpilogueGELUApprox = 1 << 12,
  EpilogueLayerNorm = 1 << 13,
};

@interface GEMMEpilogueConfig : NSObject <NSCopying>
@property(nonatomic) EpilogueFeatures features;
@property(nonatomic) GEMMActivation activation;
@property(nonatomic) BOOL hasAlpha;
@property(nonatomic) BOOL hasBeta;
@property(nonatomic) BOOL hasPerRowBias;
@property(nonatomic) BOOL hasResidual;
@property(nonatomic) float residualScale;
@property(nonatomic) BOOL hasClamp;
@property(nonatomic) float clampMin;
@property(nonatomic) float clampMax;
@property(nonatomic) BOOL hasQuantize;
@property(nonatomic) float quantScale;
@property(nonatomic) int32_t quantZeroPoint;
@property(nonatomic) GEMMDataType quantOutputType;
@property(nonatomic) RoundingMode roundingMode;
@property(nonatomic) GEMMReduceOp reduceOp;
@property(nonatomic) BOOL hasLayerNorm;
@property(nonatomic) float layerNormEpsilon;

+ (instancetype)defaultConfig;
- (NSString *)featureTag;
@end

@interface GEMMBatchedConfig : NSObject
@property(nonatomic) BOOL isBatched;
@property(nonatomic) BOOL isGrouped;
@property(nonatomic) NSUInteger batchSize;
@property(nonatomic, strong) NSArray<NSNumber *> *batchSizes;
@property(nonatomic) BOOL interleavedBatch;
@end

@interface GEMMConvConfig : NSObject
@property(nonatomic) BOOL isImplicitConv;
@property(nonatomic) NSUInteger inputHeight;
@property(nonatomic) NSUInteger inputWidth;
@property(nonatomic) NSUInteger inputChannels;
@property(nonatomic) NSUInteger outputChannels;
@property(nonatomic) NSUInteger kernelHeight;
@property(nonatomic) NSUInteger kernelWidth;
@property(nonatomic) NSUInteger strideHeight;
@property(nonatomic) NSUInteger strideWidth;
@property(nonatomic) NSUInteger paddingHeight;
@property(nonatomic) NSUInteger paddingWidth;
@property(nonatomic) NSUInteger dilationHeight;
@property(nonatomic) NSUInteger dilationWidth;
@property(nonatomic) BOOL isDepthwise;
@property(nonatomic) BOOL isTransposed;
@end

@interface GEMMKernelConfig : NSObject <NSCopying>
@property(nonatomic) GEMMDataType dataType;
@property(nonatomic) GEMMDataType accumType;
@property(nonatomic) GEMMTranspose transpose;
@property(nonatomic) NSUInteger tileM;
@property(nonatomic) NSUInteger tileN;
@property(nonatomic) NSUInteger tileK;
@property(nonatomic) NSUInteger warpM;
@property(nonatomic) NSUInteger warpN;
@property(nonatomic, strong) GEMMEpilogueConfig *epilogue;
@property(nonatomic, strong) GEMMBatchedConfig *batched;
@property(nonatomic, strong) GEMMConvConfig *conv;
@property(nonatomic) NSUInteger splitKFactor;
@property(nonatomic) BOOL enableSwizzle;

+ (instancetype)configWithType:(GEMMDataType)t
                     transpose:(GEMMTranspose)tr
                         tileM:(NSUInteger)bm
                         tileN:(NSUInteger)bn
                         tileK:(NSUInteger)bk
                         warpM:(NSUInteger)wm
                         warpN:(NSUInteger)wn;

- (NSUInteger)simdgroupsM;
- (NSUInteger)simdgroupsN;
- (NSUInteger)threadsPerThreadgroup;
@end

@interface GEMMKernelGenerator : NSObject
+ (NSString *)functionNameForConfig:(GEMMKernelConfig *)c;
+ (NSString *)sourceForConfig:(GEMMKernelConfig *)c;
+ (NSString *)libraryForConfigs:(NSArray<GEMMKernelConfig *> *)cs;
@end

GEMMDataType DataTypeFromString(NSString *str);
GEMMTranspose TransposeFromString(NSString *str);
GEMMActivation ActivationFromString(NSString *str);
NSUInteger FeatureBitsForEpilogue(GEMMEpilogueConfig *ep);
void ApplyDictToConfig(GEMMKernelConfig *c, NSDictionary *dict);
GEMMKernelConfig *MakeConfig(NSString *dtypeStr, NSString *transStr,
                             NSDictionary *defaults);

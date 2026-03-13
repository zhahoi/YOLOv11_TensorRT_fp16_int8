#include "int8_entropy_calibrator.h"

// #define DYNAMIC_BATCH

//  动态模式参数（仅 DYNAMIC_BATCH 时生效）
static constexpr int DYN_BATCH_MIN = 1;
static constexpr int DYN_BATCH_OPT = 6;
static constexpr int DYN_BATCH_MAX = 12;

//  静态模式参数（未定义 DYNAMIC_BATCH 时生效）
static constexpr int STATIC_BATCH  = 1;   // 固定 batch 大小

int main()
{
    Logger logger;

    const char* calibrationImagesDir = "../data/";
    const char* cacheFile            = "calibration_data.cache";
    const char* pathToOnnx           = "../onnx_model/yolo11s.onnx";

    // 根据模式自动选择输出文件名，避免互相覆盖
#ifdef DYNAMIC_BATCH
    const char* pathToEngine = "./yolo11s_int8_dynamic.engine";
#else
    const char* pathToEngine = "./yolo11s_int8_static.engine";
#endif

    // ----------------------------------------------------------
    // 1. 创建 Builder / Network
    // ----------------------------------------------------------
    // 创建构建器定义
    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(logger);
    initLibNvInferPlugins(&logger, "");

    // 创建网络定义
    uint32_t flag = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    nvinfer1::INetworkDefinition* network = builder->createNetworkV2(flag);

    // ----------------------------------------------------------
    // 2. 解析 ONNX
    // ----------------------------------------------------------
    // 创建onnx解析器来填充网络
    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, logger);
    parser->parseFromFile(
        pathToOnnx,
        static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING));

    // ONNX 中的 H / W（静态模型为具体值，动态模型可能为 -1）
    auto inputDims = network->getInput(0)->getDimensions();
    int onnx_H = static_cast<int>(inputDims.d[2]);
    int onnx_W = static_cast<int>(inputDims.d[3]);

    // 动态 ONNX（-1）时必须指定实际分辨率
    int infer_H = (onnx_H > 0) ? onnx_H : 640;
    int infer_W = (onnx_W > 0) ? onnx_W : 640;

    std::vector<int> sizeList = getTensorSizes(network);

    // ----------------------------------------------------------
    // 3. Optimization Profile（动态 / 静态 差异核心）
    // ----------------------------------------------------------
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();

#ifdef DYNAMIC_BATCH
    // ---- 动态 batch 模式 ----
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kMIN,
        nvinfer1::Dims4{DYN_BATCH_MIN, 3, infer_H, infer_W});
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kOPT,
        nvinfer1::Dims4{DYN_BATCH_OPT, 3, infer_H, infer_W});
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kMAX,
        nvinfer1::Dims4{DYN_BATCH_MAX, 3, infer_H, infer_W});

    int calibBatch = DYN_BATCH_OPT;   // 校准时用 OPT batch

    printf("[MODE] Dynamic batch  min=%d  opt=%d  max=%d  H=%d  W=%d\n",
           DYN_BATCH_MIN, DYN_BATCH_OPT, DYN_BATCH_MAX, infer_H, infer_W);
#else
    // ---- 静态 batch 模式（min = opt = max = STATIC_BATCH）----
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kMIN,
        nvinfer1::Dims4{STATIC_BATCH, 3, infer_H, infer_W});
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kOPT,
        nvinfer1::Dims4{STATIC_BATCH, 3, infer_H, infer_W});
    profile->setDimensions(
        network->getInput(0)->getName(),
        nvinfer1::OptProfileSelector::kMAX,
        nvinfer1::Dims4{STATIC_BATCH, 3, infer_H, infer_W});

    int calibBatch = STATIC_BATCH;    // 校准时 batch 与静态配置一致

    printf("[MODE] Static  batch=%d  H=%d  W=%d\n",
           STATIC_BATCH, infer_H, infer_W);
#endif

    // ----------------------------------------------------------
    // 4. Builder Config
    // ----------------------------------------------------------
    // 创建构建配置
    nvinfer1::IBuilderConfig* config = builder->createBuilderConfig();
    config->addOptimizationProfile(profile);
    config->setBuilderOptimizationLevel(5);

    // 精度标志：FP16 + INT8
    config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
    config->setFlag(nvinfer1::BuilderFlag::kINT8);

    // ----------------------------------------------------------
    // 5. INT8 校准器（batch 由上面的 calibBatch 决定）
    // ----------------------------------------------------------
    Int8EntropyCalibrator calibrator(
        calibBatch,
        sizeList,
        infer_H,
        infer_W,
        calibrationImagesDir,
        cacheFile,
        network->getInput(0)->getName()
    );
    config->setInt8Calibrator(&calibrator);

    getInfoOfLaunchedCommand(pathToOnnx, pathToEngine, cacheFile,
                             profile, network, config);

    // ----------------------------------------------------------
    // 6. 构建并保存 Engine
    // ----------------------------------------------------------
    nvinfer1::IHostMemory* plan =
        builder->buildSerializedNetwork(*network, *config);

    std::ofstream engine_file(pathToEngine, std::ios::binary);
    assert(engine_file.is_open() && "Failed to open engine file");
    engine_file.write(static_cast<char*>(plan->data()), plan->size());
    engine_file.close();

    printf("Engine saved → %s\n", pathToEngine);

    // ----------------------------------------------------------
    // 7. 清理
    // ----------------------------------------------------------
    delete plan;
    delete config;
    delete parser;
    delete network;
    delete builder;

    return 0;
}
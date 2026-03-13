//
// Created by ubuntu on 2/8/23.
//
#include "opencv2/opencv.hpp"
#include "yolov11.h"
#include <chrono>


int main(int argc, char** argv)
{
    cudaSetDevice(0);

    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <tensorrt_engine.trt>" << std::endl;
        return -1;
    }

    const std::string engine_file_path{argv[1]};
    int topk = 100;
    float score_thres = 0.25f;
    float iou_thres = 0.65f;
    std::vector<Object> objs;
    cv::Mat image, res;

    auto yolov11 = new YOLOv11(engine_file_path);
    yolov11->make_pipe(true);

    // CUDA Event 计时器（比 CPU chrono 更准确）
    cudaEvent_t ev_start, ev_infer_end, ev_total_end;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_infer_end);
    cudaEventCreate(&ev_total_end);

    bool firstFrameSaved = false;

    cv::VideoCapture cap(0, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera" << std::endl;
        return -1;
    }

    cv::namedWindow("result", cv::WINDOW_AUTOSIZE);

    while (true) {
        cap >> image;
        if (image.empty()) {
            std::cerr << "Failed to capture frame from camera" << std::endl;
            break;
        }

        if (!firstFrameSaved) {
            cv::imwrite("/home/nvidia/zhy/yolov11_seg/build/first_frame.jpg", image);
            firstFrameSaved = true;
        }

        // ===== 计时开始 =====
        cudaEventRecord(ev_start, yolov11->getStream());

        yolov11->preprocessGPU(image);
        yolov11->infer();

        cudaEventRecord(ev_infer_end, yolov11->getStream());
        cudaEventSynchronize(ev_infer_end);

        objs.clear();
        yolov11->postprocessGPU(objs, score_thres, iou_thres, topk);

        cudaEventRecord(ev_total_end, yolov11->getStream());
        cudaEventSynchronize(ev_total_end);
        // ===== 计时结束 =====

        float ms_infer = 0, ms_total = 0;
        cudaEventElapsedTime(&ms_infer, ev_start, ev_infer_end);
        cudaEventElapsedTime(&ms_total, ev_start, ev_total_end);

        printf("preprocess+infer: %.2f ms | postprocess: %.2f ms | total: %.2f ms | FPS: %.1f\n",
               ms_infer,
               ms_total - ms_infer,
               ms_total,
               1000.f / ms_total);

        res = image.clone();
        if (!objs.empty()) {
            yolov11->draw_objects(image, res, objs, CLASS_NAMES, COLORS);
        }

        cv::imshow("result", res);
        if (cv::waitKey(1) == 'q') break;
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_infer_end);
    cudaEventDestroy(ev_total_end);

    cap.release();
    cv::destroyAllWindows();
    delete yolov11;
    return 0;
}

/*
int main(int argc, char** argv)
{
    // 需要两个参数：权重文件路径、图片路径
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <tensorrt_engine.trt> <image_path>" << std::endl;
        return -1;
    }

    cudaSetDevice(0);

    const std::string engine_file_path{argv[1]};
    const std::string image_path{argv[2]};

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "Failed to read image: " << image_path << std::endl;
        return -1;
    }

    cv::Size size = cv::Size{640, 640};
    int topk = 100;
    float score_thres = 0.25f;
    float iou_thres = 0.65f;

    // 初始化模型
    auto yolov11 = new YOLOv11(engine_file_path);
    yolov11->make_pipe(true);

    auto start = std::chrono::high_resolution_clock::now();

    std::vector<Object> objs;

    // yolov11->copy_from_Mat(image, size);
    yolov11->preprocessGPU(image);

    yolov11->infer();
    
    objs.clear();
    // yolov11->postprocess(objs, score_thres, iou_thres, topk);
    yolov11->postprocessGPU(objs, score_thres, iou_thres, topk);

    cv::Mat res = image.clone();
    if (!objs.empty()) {
        yolov11->draw_objects(image, res, objs, CLASS_NAMES, COLORS);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double tc = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Inference time: " << tc << " ms" << std::endl;

    // 保存推理结果
    std::string out_path = "/home/nvidia/Repository/yolov11/build/result.jpg";
    if (cv::imwrite(out_path, res)) {
        std::cout << "Saved result to " << out_path << std::endl;
    } else {
        std::cerr << "Failed to save result image" << std::endl;
    }

    // 可选：窗口显示
    cv::imshow("result", res);
    cv::waitKey(0);
    cv::destroyAllWindows();
    return 0;
}*/
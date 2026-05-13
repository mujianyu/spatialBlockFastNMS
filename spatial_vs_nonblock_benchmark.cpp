#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <iomanip>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <map>
#include <chrono>

// CUB sort temp size helper (declared in nms_benchmark_kernel.cu)
extern "C" size_t nonBlockNmsFullGetTempSize(int num_boxes);

// ============================================================================
// 外部函数声明 (Full GPU pipeline)
// ============================================================================

extern "C" void nonBlockNmsFull(
    cudaStream_t stream,
    int batch_size, int num_boxes,
    float score_threshold, float iou_threshold,
    int max_output_boxes,
    const float* d_input,
    int* d_output_count, float* d_output_boxes,
    int* d_output_classes, float* d_output_scores,
    int* d_sorted_indices, float* d_sorted_scores,
    int* d_sorted_classes,
    int* d_temp_indices, float* d_temp_scores,
    int* d_temp_classes,
    void* d_temp_storage, size_t temp_storage_bytes,
    int* d_order);

extern "C" size_t spatialBlockNmsFullGetTempSize(int num_boxes);

extern "C" void spatialBlockNmsFull(
    cudaStream_t stream,
    int batch_size, int num_boxes,
    float image_size,
    float overlap_pixels,
    float score_threshold, float iou_threshold,
    int max_output_boxes,
    int grid_x, int grid_y,
    const float* d_input,
    int* d_output_count, float* d_output_boxes,
    int* d_output_classes, float* d_output_scores,
    int* d_blk_idx, float* d_blk_sc,
    int* d_blk_cls, int* d_blk_start,
    int* d_temp_indices, float* d_temp_scores,
    int* d_temp_classes,
    void* d_temp_storage, size_t temp_storage_bytes);

// ============================================================================
// 数据结构
// ============================================================================

struct Detection {
    int class_id;
    float score;
    float x, y, w, h;
};

bool compareDetection(const Detection& a, const Detection& b) {
    if (a.class_id != b.class_id) return a.class_id < b.class_id;
    if (std::abs(a.score - b.score) > 0.001f) return a.score > b.score;
    if (std::abs(a.x - b.x) > 0.001f) return a.x < b.x;
    if (std::abs(a.y - b.y) > 0.001f) return a.y < b.y;
    return false;
}

struct RunResult {
    float time_ms;
    int detections;
    std::vector<Detection> dets;
};

// ============================================================================
// 工具函数
// ============================================================================

std::vector<Detection> readDetections(int count, int max_output_boxes,
    float* d_scores, float* d_boxes, int* d_classes)
{
    std::vector<Detection> out;
    if (count <= 0) return out;
    int n = std::min(count, max_output_boxes);

    std::vector<float> hs(n), hb(n * 4);
    std::vector<int>   hc(n);
    cudaMemcpy(hs.data(), d_scores, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), d_boxes, n * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), d_classes, n * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++) {
        Detection d;
        d.class_id = hc[i];
        d.score    = hs[i];
        d.x = hb[i * 4 + 0]; d.y = hb[i * 4 + 1];
        d.w = hb[i * 4 + 2]; d.h = hb[i * 4 + 3];
        out.push_back(d);
    }
    std::sort(out.begin(), out.end(), compareDetection);
    return out;
}

int countMismatches(const std::vector<Detection>& a, const std::vector<Detection>& b) {
    if (a.size() != b.size())
        return std::abs((int)(a.size() - b.size())) + 1000;

    int m = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].class_id != b[i].class_id) m++;
        if (std::abs(a[i].score - b[i].score) > 0.001f) m++;
        if (std::abs(a[i].x - b[i].x) > 0.001f) m++;
        if (std::abs(a[i].y - b[i].y) > 0.001f) m++;
    }
    return m;
}

// ============================================================================
// 计时函数
// ============================================================================

// NonBlock NMS Full (extract + global sort + NMS all on GPU)
float timeNonBlockFullMs(cudaStream_t stream,
    int batch_size, int num_boxes,
    float score_thr, float iou_thr, int max_out,
    const float* d_input,
    int* d_counts, float* d_boxes, int* d_classes, float* d_scores,
    int* d_sorted_idx, float* d_sorted_sc, int* d_sorted_cls,
    int* d_temp_idx, float* d_temp_sc, int* d_temp_cl,
    void* d_temp_storage, size_t temp_bytes, int* d_order)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(start, stream);
    nonBlockNmsFull(stream, batch_size, num_boxes,
           score_thr, iou_thr, max_out,
           d_input, d_counts, d_boxes, d_classes, d_scores,
           d_sorted_idx, d_sorted_sc, d_sorted_cls,
           d_temp_idx, d_temp_sc, d_temp_cl,
           d_temp_storage, temp_bytes, d_order);
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms;
}

// Spatial 8x8 Block Full (extract + spatial sort + block NMS all on GPU)
float timeSpatialFullMs(cudaStream_t stream,
    int batch_size, int num_boxes,
    float image_size,
    float overlap_pixels,
    float score_thr, float iou_thr,
    int max_out,
    int grid_x, int grid_y,
    const float* d_input,
    int* d_counts, float* d_boxes, int* d_classes, float* d_scores,
    int* d_blk_idx, float* d_blk_sc,
    int* d_blk_cls, int* d_blk_start,
    int* d_temp_indices, float* d_temp_scores,
    int* d_temp_classes,
    void* d_temp_storage, size_t temp_bytes)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaMemsetAsync(d_counts, 0, batch_size * sizeof(int), stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(start, stream);
    spatialBlockNmsFull(stream, batch_size, num_boxes,
           image_size, overlap_pixels,
           score_thr, iou_thr, max_out,
           grid_x, grid_y,
           d_input, d_counts, d_boxes, d_classes, d_scores,
           d_blk_idx, d_blk_sc, d_blk_cls, d_blk_start,
           d_temp_indices, d_temp_scores, d_temp_classes,
           d_temp_storage, temp_bytes);
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms;
}

// ============================================================================
// 主 benchmark 函数
// ============================================================================

int main() {
    const int WARMUP = 3;
    const int ITERS  = 10;
    const int batch_size = 1;
    const int max_output_boxes = 11000;
    const float score_threshold = 0.1f;
    const float iou_threshold = 0.5f;

    const int GRID_X = 8;
    const int GRID_Y = 8;
    const float IMAGE_SIZE = 640.0f;
    const float OVERLAP_PX = 4.0f;
    const int NUM_BLOCKS = GRID_X * GRID_Y;

    std::vector<int> box_counts = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
                                   200, 300, 400, 500, 600, 700, 800, 900, 1000,
                                   1500, 2000, 3000, 4000, 5000};

    std::cout << "\n"
              << "================================================================================\n"
              << "  NMS Benchmark: nonBlockNmsFull vs sp 8x8 GPU Full\n"
              << "  nonBlock : GPU extract + global sort + full NMS (reference)\n"
              << "  sp 8x8   : GPU extract + spatial sort + per-block NMS\n"
              << "================================================================================\n"
              << std::endl
              << "Params: batch=" << batch_size << ", score_thr=" << score_threshold
              << ", iou_thr=" << iou_threshold << ", max_output=" << max_output_boxes << std::endl
              << "Spatial: " << GRID_X << "x" << GRID_Y << " grid, image_size=" << IMAGE_SIZE
              << ", overlap=" << OVERLAP_PX << "px" << std::endl
              << "Timing: " << WARMUP << " warmup + " << ITERS << " timed runs (median)" << std::endl
              << "  Note: both pipelines include extract+sort+NMS end-to-end on GPU" << std::endl
              << std::string(80, '-') << std::endl
              << std::endl;

    // 存储各 N 的结果
    std::vector<RunResult> nonblock_results;
    std::vector<RunResult> spatial_results;

    for (int num_boxes : box_counts) {
        std::cout << "=== " << num_boxes << " boxes ===" << std::endl;

        // ---- 生成固定数据 ----
        const size_t input_sz = batch_size * 84 * num_boxes;
        float* h_input = new float[input_sz];
        {
            int cols = (int)std::ceil(std::sqrt((float)num_boxes));
            float cell_w = 1.0f / cols;
            for (int idx = 0; idx < num_boxes; idx++) {
                int base = idx * 84;
                int row = idx / cols;
                int col = idx % cols;
                float cx = (col + 0.5f) * cell_w;
                float cy = (row + 0.5f) * cell_w;
                float hw = cell_w * 0.45f;
                h_input[base + 0] = cx;
                h_input[base + 1] = cy;
                h_input[base + 2] = hw * 2;
                h_input[base + 3] = hw * 2;
                h_input[base + 4 + 0] = 10.0f;
                for (int c = 1; c < 80; c++)
                    h_input[base + 4 + c] = -10.0f;
            }
        }

        // ---- GPU 内存分配 ----
        float* d_input;
        cudaMalloc(&d_input, input_sz * sizeof(float));
        cudaMemcpy(d_input, h_input, input_sz * sizeof(float), cudaMemcpyHostToDevice);

        cudaStream_t stream;
        cudaStreamCreate(&stream);

        // CUB temp storage (SortPairs and SortPairsDescending use same temp size)
        size_t cub_bytes = spatialBlockNmsFullGetTempSize(num_boxes);
        size_t total_cub = cub_bytes;
        void* d_cub_storage = nullptr;
        cudaMalloc(&d_cub_storage, total_cub);

        // ---- NonBlock Full ----
        {
            int* d_nb_cnt;  float* d_nb_bx;  float* d_nb_scores;  int* d_nb_classes;
            int* d_nb_si;   float* d_nb_ss;  int* d_nb_scl;
            int* d_nb_ti;   float* d_nb_ts;  int* d_nb_tcl;
            int* d_nb_order;

            cudaMalloc(&d_nb_cnt,    batch_size * sizeof(int));
            cudaMalloc(&d_nb_bx,     batch_size * max_output_boxes * 4 * sizeof(float));
            cudaMalloc(&d_nb_scores, batch_size * max_output_boxes * sizeof(float));
            cudaMalloc(&d_nb_classes,batch_size * max_output_boxes * sizeof(int));
            cudaMalloc(&d_nb_si,     batch_size * num_boxes * sizeof(int));
            cudaMalloc(&d_nb_ss,     batch_size * num_boxes * sizeof(float));
            cudaMalloc(&d_nb_scl,    batch_size * num_boxes * sizeof(int));
            cudaMalloc(&d_nb_ti,     num_boxes * sizeof(int));
            cudaMalloc(&d_nb_ts,     num_boxes * sizeof(float));
            cudaMalloc(&d_nb_tcl,    num_boxes * sizeof(int));
            cudaMalloc(&d_nb_order,  num_boxes * sizeof(int));

            // warmup
            for (int i = 0; i < WARMUP; i++) {
                cudaMemsetAsync(d_nb_cnt, 0, batch_size * sizeof(int), stream);
                cudaStreamSynchronize(stream);
                nonBlockNmsFull(stream, batch_size, num_boxes,
                    score_threshold, iou_threshold, max_output_boxes,
                    d_input, d_nb_cnt, d_nb_bx, d_nb_classes, d_nb_scores,
                    d_nb_si, d_nb_ss, d_nb_scl,
                    d_nb_ti, d_nb_ts, d_nb_tcl,
                    d_cub_storage, total_cub, d_nb_order);
            }

            // timed runs
            std::vector<float> times;
            for (int i = 0; i < ITERS; i++) {
                float t = timeNonBlockFullMs(stream,
                    batch_size, num_boxes,
                    score_threshold, iou_threshold, max_output_boxes,
                    d_input,
                    d_nb_cnt, d_nb_bx, d_nb_classes, d_nb_scores,
                    d_nb_si, d_nb_ss, d_nb_scl,
                    d_nb_ti, d_nb_ts, d_nb_tcl,
                    d_cub_storage, total_cub, d_nb_order);
                times.push_back(t);
            }
            std::sort(times.begin(), times.end());
            float median_t = times[ITERS / 2];

            int count = 0;
            cudaMemcpy(&count, d_nb_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            auto dets = readDetections(count, max_output_boxes, d_nb_scores, d_nb_bx, d_nb_classes);

            RunResult r;
            r.time_ms = median_t;
            r.detections = count;
            r.dets = dets;
            nonblock_results.push_back(r);

            std::cout << "  " << std::left << std::setw(30) << "nonBlock Full"
                      << std::fixed << std::setprecision(3) << std::setw(12) << median_t << " ms"
                      << "  detections: " << count << std::endl;

            // cleanup nonBlock buffers
            cudaFree(d_nb_cnt); cudaFree(d_nb_bx); cudaFree(d_nb_scores);
            cudaFree(d_nb_classes);
            cudaFree(d_nb_si); cudaFree(d_nb_ss); cudaFree(d_nb_scl);
            cudaFree(d_nb_ti); cudaFree(d_nb_ts); cudaFree(d_nb_tcl);
            cudaFree(d_nb_order);
        }

        // ---- Spatial 8x8 Full ----
        {
            int* d_sp_cnt;   float* d_sp_bx;  float* d_sp_scores;  int* d_sp_classes;
            int* d_sp_bi;    float* d_sp_bs;  int* d_sp_bcl;       int* d_sp_start;
            int* d_sp_ti;    float* d_sp_ts;  int* d_sp_tcl;

            cudaMalloc(&d_sp_cnt,    batch_size * sizeof(int));
            cudaMalloc(&d_sp_bx,     batch_size * max_output_boxes * 4 * sizeof(float));
            cudaMalloc(&d_sp_scores, batch_size * max_output_boxes * sizeof(float));
            cudaMalloc(&d_sp_classes,batch_size * max_output_boxes * sizeof(int));
            cudaMalloc(&d_sp_bi,     batch_size * num_boxes * sizeof(int));
            cudaMalloc(&d_sp_bs,     batch_size * num_boxes * sizeof(float));
            cudaMalloc(&d_sp_bcl,    batch_size * num_boxes * sizeof(int));
            cudaMalloc(&d_sp_start,  batch_size * (NUM_BLOCKS + 1) * sizeof(int));
            cudaMalloc(&d_sp_ti,     num_boxes * sizeof(int));
            cudaMalloc(&d_sp_ts,     num_boxes * sizeof(float));
            cudaMalloc(&d_sp_tcl,    num_boxes * sizeof(int));

            // warmup
            for (int i = 0; i < WARMUP; i++) {
                cudaMemsetAsync(d_sp_cnt, 0, batch_size * sizeof(int), stream);
                cudaStreamSynchronize(stream);
                spatialBlockNmsFull(stream, batch_size, num_boxes,
                    IMAGE_SIZE, OVERLAP_PX,
                    score_threshold, iou_threshold, max_output_boxes,
                    GRID_X, GRID_Y,
                    d_input, d_sp_cnt, d_sp_bx, d_sp_classes, d_sp_scores,
                    d_sp_bi, d_sp_bs, d_sp_bcl, d_sp_start,
                    d_sp_ti, d_sp_ts, d_sp_tcl,
                    d_cub_storage, cub_bytes);
            }

            // timed runs
            std::vector<float> times;
            for (int i = 0; i < ITERS; i++) {
                float t = timeSpatialFullMs(stream,
                    batch_size, num_boxes,
                    IMAGE_SIZE, OVERLAP_PX,
                    score_threshold, iou_threshold, max_output_boxes,
                    GRID_X, GRID_Y,
                    d_input,
                    d_sp_cnt, d_sp_bx, d_sp_classes, d_sp_scores,
                    d_sp_bi, d_sp_bs, d_sp_bcl, d_sp_start,
                    d_sp_ti, d_sp_ts, d_sp_tcl,
                    d_cub_storage, cub_bytes);
                times.push_back(t);
            }
            std::sort(times.begin(), times.end());
            float median_t = times[ITERS / 2];

            int count = 0;
            cudaMemcpy(&count, d_sp_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            auto dets = readDetections(count, max_output_boxes, d_sp_scores, d_sp_bx, d_sp_classes);

            RunResult r;
            r.time_ms = median_t;
            r.detections = count;
            r.dets = dets;
            spatial_results.push_back(r);

            float speedup = nonblock_results.back().time_ms / median_t;

            std::cout << "  " << std::left << std::setw(30) << "sp 8x8 Full"
                      << std::fixed << std::setprecision(3) << std::setw(12) << median_t << " ms"
                      << "  speedup: " << std::setprecision(2) << speedup << "x"
                      << "  detections: " << count << std::endl;

            // cleanup spatial buffers
            cudaFree(d_sp_cnt); cudaFree(d_sp_bx); cudaFree(d_sp_scores);
            cudaFree(d_sp_classes);
            cudaFree(d_sp_bi); cudaFree(d_sp_bs); cudaFree(d_sp_bcl);
            cudaFree(d_sp_start);
            cudaFree(d_sp_ti); cudaFree(d_sp_ts); cudaFree(d_sp_tcl);
        }

        // cleanup shared buffers
        cudaFree(d_cub_storage);
        cudaFree(d_input);
        delete[] h_input;
        cudaStreamDestroy(stream);
        cudaDeviceSynchronize();

        std::cout << std::endl;
    }

    // =========================================================================
    // SUMMARY TABLE
    // =========================================================================
    std::cout << "\n"
              << "================================================================================\n"
              << "  SUMMARY: nonBlock Full vs sp 8x8 GPU Full\n"
              << "================================================================================\n\n";

    printf(" %7s | %14s | %14s | %8s | %10s | %10s | %8s\n",
           "boxes", "nonBlock(ms)", "sp 8x8(ms)", "speedup",
           "nb kept", "sp kept", "match");

    std::cout << std::string(95, '-') << std::endl;

    double avg_speedup = 0;
    int consistent = 0;

    for (size_t i = 0; i < box_counts.size(); i++) {
        auto& nb = nonblock_results[i];
        auto& sp = spatial_results[i];

        float speedup = (sp.time_ms > 0.001f) ? nb.time_ms / sp.time_ms : 0.0f;
        int mismatches = countMismatches(nb.dets, sp.dets);
        bool match = (mismatches == 0 && sp.detections == nb.detections);
        if (match) consistent++;

        avg_speedup += speedup;

        printf(" %7d | %14.3f | %14.3f | %7.2fx | %10d | %10d | %8s\n",
               box_counts[i], nb.time_ms, sp.time_ms, speedup,
               nb.detections, sp.detections,
               match ? "OK" : "DIFF");
    }

    avg_speedup /= box_counts.size();

    std::cout << std::string(95, '-') << std::endl;
    printf(" Average speedup (sp 8x8 vs nonBlock): %.2fx\n", avg_speedup);
    printf(" Result consistency: %d/%d\n", consistent, (int)box_counts.size());
    std::cout << std::string(95, '=') << std::endl;

    std::cout << "\nCONCLUSION:\n";
    std::cout << "  - nonBlock: global sort + full O(N^2) NMS (exact, serves as reference)\n";
    std::cout << "  - sp 8x8:   spatial partition + per-block local NMS (approximate)\n";
    std::cout << "  - Both pipelines include extract+sort+NMS end-to-end on GPU\n";
    std::cout << "  - sp 8x8 trades some accuracy for significant speedup on larger N\n";
    std::cout << std::endl;

    return 0;
}
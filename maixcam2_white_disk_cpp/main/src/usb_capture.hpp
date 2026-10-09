#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <opencv2/core.hpp>

struct CapturePacket {
    cv::Mat bgr;
    uint64_t sequence = 0;
    std::chrono::steady_clock::time_point captured_at;
    double wait_ms = 0;
    uint64_t skipped = 0;
};

struct CaptureStats {
    uint64_t frames = 0;
    uint64_t decode_failures = 0;
    double dequeue_ms = 0;
    double decode_ms = 0;
};

class UsbCapture {
public:
    UsbCapture(const std::string &device, int width, int height, int fps);
    ~UsbCapture();
    UsbCapture(const UsbCapture &) = delete;
    UsbCapture &operator=(const UsbCapture &) = delete;
    bool latest(uint64_t after, CapturePacket &out, int timeout_ms = 100);
    CaptureStats stats() const;
    std::string error() const;
private:
    struct Buffer { void *data = nullptr; size_t size = 0; };
    void run();
    void close_device();
    int fd_ = -1;
    std::vector<Buffer> buffers_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    cv::Mat latest_frame_;
    std::chrono::steady_clock::time_point latest_time_;
    uint64_t sequence_ = 0;
    CaptureStats stats_;
    std::string error_;
};

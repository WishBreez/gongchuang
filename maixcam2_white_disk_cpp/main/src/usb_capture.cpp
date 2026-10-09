#include "usb_capture.hpp"

#include <cerrno>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <opencv2/imgcodecs.hpp>

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
void checked_ioctl(int fd, unsigned long request, void *arg, const char *what) {
    int result;
    do { result = ioctl(fd, request, arg); } while (result < 0 && errno == EINTR);
    if (result < 0) throw std::runtime_error(std::string(what) + ": " + std::strerror(errno));
}
}

UsbCapture::UsbCapture(const std::string &device, int width, int height, int fps) {
    try {
        fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("open " + device + ": " + std::strerror(errno));
        v4l2_capability caps{};
        checked_ioctl(fd_, VIDIOC_QUERYCAP, &caps, "VIDIOC_QUERYCAP");
        const uint32_t features = (caps.capabilities & V4L2_CAP_DEVICE_CAPS) ? caps.device_caps : caps.capabilities;
        if (!(features & V4L2_CAP_VIDEO_CAPTURE) || !(features & V4L2_CAP_STREAMING))
            throw std::runtime_error("device is not a streaming video capture node");
        v4l2_format format{};
        format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        format.fmt.pix.width = width;
        format.fmt.pix.height = height;
        format.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
        format.fmt.pix.field = V4L2_FIELD_ANY;
        checked_ioctl(fd_, VIDIOC_S_FMT, &format, "VIDIOC_S_FMT");
        if (format.fmt.pix.width != static_cast<unsigned>(width) ||
            format.fmt.pix.height != static_cast<unsigned>(height) ||
            format.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG)
            throw std::runtime_error("camera did not accept the requested MJPG resolution");
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        parm.parm.capture.timeperframe.numerator = 1;
        parm.parm.capture.timeperframe.denominator = fps;
        // Some UVC cameras ignore the requested FPS; use the actual stream rate in diagnostics.
        ioctl(fd_, VIDIOC_S_PARM, &parm);
        std::cout<<"USB camera "<<device<<": "<<format.fmt.pix.width<<"x"
                 <<format.fmt.pix.height<<" MJPG V4L2";
        if (parm.parm.capture.timeperframe.numerator && parm.parm.capture.timeperframe.denominator)
            std::cout<<" "<<double(parm.parm.capture.timeperframe.denominator)/
                                parm.parm.capture.timeperframe.numerator<<" FPS";
        std::cout<<std::endl;
        v4l2_requestbuffers req{};
        req.count = 3;
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;
        checked_ioctl(fd_, VIDIOC_REQBUFS, &req, "VIDIOC_REQBUFS");
        if (req.count < 2) throw std::runtime_error("camera supplied fewer than 2 mmap buffers");
        buffers_.resize(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.index = i;
            checked_ioctl(fd_, VIDIOC_QUERYBUF, &buf, "VIDIOC_QUERYBUF");
            buffers_[i].size = buf.length;
            buffers_[i].data = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
            if (buffers_[i].data == MAP_FAILED) {
                buffers_[i].data = nullptr;
                throw std::runtime_error("mmap camera buffer failed");
            }
            checked_ioctl(fd_, VIDIOC_QBUF, &buf, "VIDIOC_QBUF");
        }
        auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        checked_ioctl(fd_, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON");
        thread_ = std::thread(&UsbCapture::run, this);
    } catch (...) {
        close_device();
        throw;
    }
}

UsbCapture::~UsbCapture() {
    stop_.store(true);
    ready_.notify_all();
    if (thread_.joinable()) thread_.join();
    close_device();
}

void UsbCapture::close_device() {
    if (fd_ >= 0) {
        auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        ioctl(fd_, VIDIOC_STREAMOFF, &type);
    }
    for (auto &buf : buffers_) if (buf.data) munmap(buf.data, buf.size);
    buffers_.clear();
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
}

void UsbCapture::run() {
    unsigned consecutive_decode_failures = 0;
    while (!stop_.load()) {
        pollfd pfd{fd_, POLLIN, 0};
        auto start = Clock::now();
        int polled = poll(&pfd, 1, 100);
        if (polled == 0 || (polled < 0 && errno == EINTR)) continue;
        if (polled < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = "camera poll failed";
            ready_.notify_all();
            return;
        }
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        int rc = ioctl(fd_, VIDIOC_DQBUF, &buf);
        if (rc < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        if (rc < 0 || buf.index >= buffers_.size()) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = "camera dequeue failed";
            ready_.notify_all();
            return;
        }
        auto dequeued = Clock::now();
        std::vector<uint8_t> compressed;
        if (!(buf.flags & V4L2_BUF_FLAG_ERROR) && buf.bytesused > 0 && buf.bytesused <= buffers_[buf.index].size) {
            auto *first = static_cast<const uint8_t *>(buffers_[buf.index].data);
            compressed.assign(first, first + buf.bytesused);
        }
        if (ioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = "camera requeue failed";
            ready_.notify_all();
            return;
        }
        cv::Mat decoded;
        if (!compressed.empty()) {
            try {
                cv::Mat encoded(1, static_cast<int>(compressed.size()), CV_8UC1, compressed.data());
                decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
            } catch (const cv::Exception &) {
                // A malformed MJPG payload is a dropped frame, not a process crash.
            }
        }
        auto done = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stats_.dequeue_ms += ms(start, dequeued);
            stats_.decode_ms += ms(dequeued, done);
            if (decoded.empty()) {
                ++stats_.decode_failures;
                if (++consecutive_decode_failures >= 30)
                    error_ = "30 consecutive MJPG decode failures";
            }
            else {
                consecutive_decode_failures = 0;
                latest_frame_ = std::move(decoded);
                latest_time_ = done;
                ++sequence_;
                ++stats_.frames;
            }
        }
        ready_.notify_all();
        if (consecutive_decode_failures >= 30) return;
    }
}

bool UsbCapture::latest(uint64_t after, CapturePacket &out, int timeout_ms) {
    auto started = Clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return sequence_ > after || !error_.empty() || stop_.load();
    });
    if (sequence_ <= after) {
        if (!error_.empty()) throw std::runtime_error(error_);
        return false;
    }
    out.sequence = sequence_;
    out.bgr = latest_frame_; // cv::Mat reference keeps this complete frame alive.
    out.captured_at = latest_time_;
    out.skipped = sequence_ > after ? sequence_ - after - 1 : 0;
    out.wait_ms = ms(started, Clock::now());
    return true;
}

CaptureStats UsbCapture::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

std::string UsbCapture::error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

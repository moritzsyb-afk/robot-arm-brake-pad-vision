// Capture one synchronized Gemini 335Le RGB-D frame and an aligned XYZ map.
#include <libobsensor/ObSensor.hpp>

#include <thread>
#include <strings.h>
#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct StreamPair {
    std::shared_ptr<ob::VideoStreamProfile> color;
    std::shared_ptr<ob::VideoStreamProfile> depth;
};

std::string jsonEscape(const std::string &value) {
    std::ostringstream out;
    for(const unsigned char ch: value) {
        switch(ch) {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if(ch < 0x20) {
                out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                    << static_cast<int>(ch) << std::dec;
            }
            else {
                out << ch;
            }
        }
    }
    return out.str();
}

StreamPair selectStreams(ob::Pipeline &pipeline) {
    // Match the optical grid used to enroll the 12 recipes.
    auto colors = pipeline.getStreamProfileList(OB_SENSOR_COLOR);
    auto depths = pipeline.getStreamProfileList(OB_SENSOR_DEPTH);
    for(int fps: {15, 10, 5}) {
        StreamPair result;
        for(auto list: {colors, depths}) {
            for(uint32_t i=0; i<list->getCount(); ++i) {
                auto profile = list->getProfile(i)->as<ob::VideoStreamProfile>();
                if(profile->getWidth()!=1280 || profile->getHeight()!=800 || int(profile->getFps())!=fps) continue;
                if(list==colors && profile->getFormat()==OB_FORMAT_MJPG) result.color=profile;
                if(list==depths && profile->getFormat()==OB_FORMAT_Y16) result.depth=profile;
            }
        }
        if(result.color && result.depth) return result;
    }
    throw std::runtime_error("没有匹配的 1280×800 彩色和深度流，请尝试千兆网卡");
}

void writeJpeg(const fs::path &path, const std::shared_ptr<ob::Frame> &frame) {
    if(frame->getFormat() != OB_FORMAT_MJPG || frame->getDataSize() < 4) {
        throw std::runtime_error("对齐后的彩色帧不是 MJPG");
    }
    const auto *data = frame->getData();
    if(data[0] != 0xff || data[1] != 0xd8) {
        throw std::runtime_error("彩色帧缺少 JPEG 文件头");
    }
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(data), frame->getDataSize());
    output.close();
    if(!output) throw std::runtime_error("写入彩色图失败: " + path.string());
}

struct DepthInfo {
    float scaleMm = 0;
    size_t validPixels = 0;
    float medianMm = 0;
};

DepthInfo writeDepthPgm(const fs::path &path, const std::shared_ptr<ob::DepthFrame> &depth) {
    if(depth->getFormat() != OB_FORMAT_Y16) {
        throw std::runtime_error("对齐后的深度帧不是 Y16");
    }
    const size_t count = static_cast<size_t>(depth->getWidth()) * depth->getHeight();
    const auto *raw = reinterpret_cast<const uint16_t *>(depth->getData());
    const float scale = depth->getValueScale();
    std::vector<uint16_t> millimeters(count, 0);
    std::vector<uint16_t> valid;
    valid.reserve(count);
    for(size_t i = 0; i < count; ++i) {
        if(raw[i] == 0) continue;
        const auto value = static_cast<uint16_t>(std::min(65535.0f, std::round(raw[i] * scale)));
        millimeters[i] = value;
        valid.push_back(value);
    }
    if(valid.empty()) throw std::runtime_error("对齐深度图没有有效像素");
    std::nth_element(valid.begin(), valid.begin() + valid.size() / 2, valid.end());
    std::ofstream output(path, std::ios::binary);
    output << "P5\n" << depth->getWidth() << ' ' << depth->getHeight() << "\n65535\n";
    for(const uint16_t value: millimeters) {
        output.put(static_cast<char>((value >> 8) & 0xff));
        output.put(static_cast<char>(value & 0xff));
    }
    output.close();
    if(!output) throw std::runtime_error("写入毫米深度图失败: " + path.string());
    return {scale, valid.size(), static_cast<float>(valid[valid.size() / 2])};
}

void writePointCloud(const fs::path &path, const std::shared_ptr<ob::PointsFrame> &points) {
    const size_t expected = static_cast<size_t>(points->getWidth()) * points->getHeight() * sizeof(OBPoint);
    if(points->getFormat() != OB_FORMAT_POINT || points->getDataSize() != expected) {
        throw std::runtime_error("XYZ点云尺寸或格式异常");
    }
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(points->getData()), points->getDataSize());
    output.close();
    if(!output) throw std::runtime_error("写入XYZ点云失败: " + path.string());
}

void saveAlignedCapture(
    const fs::path &outputDir,
    const std::shared_ptr<ob::FrameSet> &aligned,
    const StreamPair &streams,
    const std::shared_ptr<ob::DeviceInfo> &info,
    const std::shared_ptr<ob::PointCloudFilter> &pointCloud
) {
    if(!aligned || !aligned->getColorFrame() || !aligned->getDepthFrame()) {
        throw std::runtime_error("深度到彩色的软件对齐失败");
    }
    auto color = aligned->getColorFrame();
    auto depth = aligned->getDepthFrame()->as<ob::DepthFrame>();
    if(color->getWidth() != depth->getWidth() || color->getHeight() != depth->getHeight()) {
        throw std::runtime_error("对齐后彩色与深度分辨率仍不一致");
    }
    auto pointFrame = pointCloud->process(aligned);
    auto points = pointFrame ? pointFrame->as<ob::PointsFrame>() : nullptr;
    if(!points || points->getWidth() != color->getWidth() || points->getHeight() != color->getHeight()) {
        throw std::runtime_error("对齐XYZ点云生成失败或分辨率不匹配");
    }

    if(!std::isfinite(points->getCoordinateValueScale()) || std::abs(points->getCoordinateValueScale()-1.0f)>0.0001f)
        throw std::runtime_error("点云单位不是毫米，请检查相机深度精度设置");
    fs::create_directories(outputDir);
    writeJpeg(outputDir / "color.jpg", color);
    const auto depthInfo = writeDepthPgm(outputDir / "depth_mm.pgm", depth);
    writePointCloud(outputDir / "points_xyz32.bin", points);

    const size_t pixelCount = static_cast<size_t>(points->getWidth()) * points->getHeight();
    const auto *pointData = reinterpret_cast<const OBPoint *>(points->getData());
    size_t validPoints = 0;
    for(size_t i = 0; i < pixelCount; ++i) {
        if(std::isfinite(pointData[i].x) && std::isfinite(pointData[i].y)
           && std::isfinite(pointData[i].z) && pointData[i].z > 0) ++validPoints;
    }
    // metadata.json is deliberately committed last.  The Python service uses
    // its appearance as the atomic indication that all RGB-D products exist.
    std::ofstream metadata(outputDir / "metadata.tmp");
    metadata << std::fixed << std::setprecision(6)
             << "{\n"
             << "  \"schema_version\": 1,\n"
             << "  \"capture_mode\": \"aligned_rgbd_persistent\",\n"
             << "  \"device\": {\"name\": \"" << jsonEscape(info->getName())
             << "\", \"serial\": \"" << jsonEscape(info->getSerialNumber())
             << "\", \"firmware\": \"" << jsonEscape(info->getFirmwareVersion())
             << "\", \"connection\": \"" << jsonEscape(info->getConnectionType())
             << "\", \"ip\": \"" << jsonEscape(info->getIpAddress()) << "\"},\n"
             << "  \"alignment\": \"software_depth_to_color\",\n"
             << "  \"coordinate_system\": \"color optical left-handed: +X right, +Y up, +Z forward\",\n"
             << "  \"units\": \"millimeters\",\n"
             << "  \"color\": {\"file\": \"color.jpg\", \"width\": " << color->getWidth()
             << ", \"height\": " << color->getHeight() << ", \"fps\": " << streams.color->getFps()
             << ", \"device_timestamp_us\": " << color->getTimeStampUs() << "},\n"
             << "  \"depth\": {\"file\": \"depth_mm.pgm\", \"width\": " << depth->getWidth()
             << ", \"height\": " << depth->getHeight() << ", \"raw_scale_mm\": " << depthInfo.scaleMm
             << ", \"valid_pixels\": " << depthInfo.validPixels << ", \"median_mm\": " << depthInfo.medianMm
             << ", \"device_timestamp_us\": " << depth->getTimeStampUs() << "},\n"
             << "  \"point_cloud\": {\"file\": \"points_xyz32.bin\", \"width\": " << points->getWidth()
             << ", \"height\": " << points->getHeight()
             << ", \"dtype\": \"float32_xyz_interleaved\", \"coordinate_scale_mm\": "
             << points->getCoordinateValueScale() << ", \"valid_points\": " << validPoints << "}\n"
             << "}\n";
    metadata.close();
    if(!metadata) throw std::runtime_error("写入元数据失败");
    fs::rename(outputDir / "metadata.tmp", outputDir / "metadata.json");
}

// Direct connection to the handover camera only. Never select device zero blindly.
constexpr const char *uid = "54:14:FD:24:D9:49";
constexpr const char *fixedTarget = "192.168.123.10";
constexpr const char *fixedHost = "192.168.123.222";
constexpr const char *linkTarget = "169.254.97.10";

std::shared_ptr<ob::Device> connectCamera(ob::Context &context, bool restore) {
    context.enableNetDeviceEnumeration(true);
    for(int attempt=0; attempt<6; ++attempt) {
        auto list=context.queryDeviceList();
        for(uint32_t i=0; i<list->getCount(); ++i) {
            if(std::string(list->getConnectionType(i))!="Ethernet" || strcasecmp(list->getUid(i),uid)) continue;
            const std::string host=list->getLocalIP(i);
            const auto prefix=list->getLocalSubnetLength(i);
            bool local=host.rfind("169.254.",0)==0 && prefix==16 && host!=linkTarget;
            const char *target=local ? linkTarget : fixedTarget;
            if(!local && (host!=fixedHost || prefix!=24))
                throw std::runtime_error("请把直连以太网设置为 192.168.123.222 / 255.255.255.0");
            const std::string ip=list->getIpAddress(i);
            if(ip==target) {
                if(restore) { std::cerr<<"相机已在目标地址，无需更改。\n"; return nullptr; }
                return list->getDevice(i);
            }
            if(!restore)
                throw std::runtime_error("相机当前地址 "+ip+"，请运行 Mac · 恢复相机临时 IP");
            const char *expectedHost=std::getenv("GEMINI_RESTORE_HOST");
            if(!expectedHost || host!=expectedHost) throw std::runtime_error("恢复前请先核实本机网卡地址");
            OBNetIpConfig cfg{};
            inet_pton(AF_INET,target,cfg.address);
            inet_pton(AF_INET,local ? "255.255.0.0" : "255.255.255.0",cfg.mask);
            if(!context.forceIp(uid,cfg)) throw std::runtime_error("临时地址设置失败");
            std::cerr<<"已发送临时地址请求，请等待几秒后重新启动实时识别。\n";
            return nullptr;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(450));
    }
    throw std::runtime_error("未发现指定的 335Le，请检查供电、网线和 macOS 本地网络权限");
}

int streamRgbd(ob::Context &context) {
    auto device=connectCamera(context,false);
    auto info = device->getDeviceInfo();
    ob::Pipeline pipeline(device);
    const StreamPair streams = selectStreams(pipeline);
    auto config = std::make_shared<ob::Config>();
    config->enableStream(streams.color);
    config->enableStream(streams.depth);
    config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ALL_TYPE_FRAME_REQUIRE);
    pipeline.enableFrameSync();
    pipeline.start(config);
    auto align = std::make_shared<ob::Align>(OB_STREAM_COLOR);
    align->setMatchTargetResolution(true);
    auto pointCloud = std::make_shared<ob::PointCloudFilter>();
    pointCloud->setCreatePointFormat(OB_FORMAT_POINT);
    pointCloud->setCoordinateSystem(OB_LEFT_HAND_COORDINATE_SYSTEM);

    std::cout.sync_with_stdio(false);
    const auto parent = getppid();
    while(std::cout.good() && getppid()==parent && parent>1) {
        auto frameset = pipeline.waitForFrameset(1000);
        if(!frameset || !frameset->getColorFrame() || !frameset->getDepthFrame()) continue;
        auto alignedFrame = align->process(frameset);
        auto aligned = alignedFrame ? alignedFrame->as<ob::FrameSet>() : nullptr;
        auto color = aligned ? aligned->getColorFrame() : nullptr;
        if(!color || color->getFormat() != OB_FORMAT_MJPG) continue;

        const uint32_t size = static_cast<uint32_t>(color->getDataSize());
        std::cout.write(reinterpret_cast<const char *>(&size), sizeof(size));
        std::cout.write(reinterpret_cast<const char *>(color->getData()), size);
        std::cout.flush();

        // SAVE commands are handled between synchronized frames, so the JPEG,
        // aligned depth and point cloud always refer to exactly the same frame.
        pollfd input{STDIN_FILENO, POLLIN, 0};
        if(::poll(&input, 1, 0)>0 && (input.revents & (POLLIN|POLLHUP))) {
            std::string command;
            if(!std::getline(std::cin, command)) {
                pipeline.stop();
                return 0;
            }
            constexpr const char *prefix = "SAVE\t";
            if(command.rfind(prefix, 0) != 0 || command.size() <= 5) continue;
            const fs::path outputDir(command.substr(5));
            try {
                saveAlignedCapture(outputDir, aligned, streams, info, pointCloud);
            }
            catch(const std::exception &error) {
                fs::create_directories(outputDir);
                std::ofstream failure(outputDir / "capture_error.txt");
                failure << error.what() << '\n';
            }
        }
    }
    pipeline.stop();
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if(argc!=2) return 2;
        const std::string mode=argv[1];
        if(mode=="--version") {
            std::cout<<"OrbbecSDK "<<ob::Version::getMajor()<<"."<<ob::Version::getMinor()<<"."<<ob::Version::getPatch()<<"\n";
            return 0;
        }
        // Reserve stdout for the JPEG stream protocol.
        ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_OFF);
        const auto sdk=fs::canonical(argv[0]).parent_path()/"pyorbbecsdk";
        ob::Context::setExtensionsDirectory((sdk/"extensions").c_str());
        ob::Context context((sdk/"OrbbecSDKConfig.xml").c_str());
        if(mode=="--rgbd-stream") return streamRgbd(context);
        if(mode=="--restore-ip") { connectCamera(context,true); return 0; }
        if(mode=="--profiles") {
            auto device=connectCamera(context,false);
            ob::Pipeline pipeline(device);
            for (const auto sensor: {OB_SENSOR_COLOR,OB_SENSOR_DEPTH}) {
                auto profiles=pipeline.getStreamProfileList(sensor);
                for(uint32_t i=0;i<profiles->getCount();i++) {
                    auto p=profiles->getProfile(i)->as<ob::VideoStreamProfile>();
                    if(p->getFormat()!=(sensor==OB_SENSOR_COLOR ? OB_FORMAT_MJPG : OB_FORMAT_Y16)) continue;
                    std::cout<<(sensor==OB_SENSOR_COLOR ? "MJPG " : "Y16 ")<<p->getWidth()<<"x"<<p->getHeight()<<" "<<p->getFps()<<"\n";
                }
            }
            return 0;
        }
        if(mode=="--probe") {
            context.enableNetDeviceEnumeration(true);
            std::this_thread::sleep_for(std::chrono::seconds(2));
            auto list = context.queryDeviceList();
            std::cout << "{\"device_count\":" << list->getCount() << ",\"devices\":[";
            for(uint32_t i = 0; i < list->getCount(); ++i) {
                if(i) std::cout << ',';
                std::cout << "{\"name\":\"" << jsonEscape(list->getName(i))
                          << "\",\"serial\":\"" << jsonEscape(list->getSerialNumber(i))
                          << "\",\"uid\":\"" << jsonEscape(list->getUid(i))
                          << "\",\"connection\":\"" << jsonEscape(list->getConnectionType(i))
                          << "\",\"host\":\"" << jsonEscape(list->getLocalIP(i))
                          << "\",\"prefix\":" << unsigned(list->getLocalSubnetLength(i))
                          << ",\"interface\":\"" << jsonEscape(list->getLocalNetInterfaceName(i))
                          << "\",\"ip\":\"" << jsonEscape(list->getIpAddress(i)) << "\"}";
            }
            std::cout << "]}\n";
            return list->getCount() > 0 ? 0 : 3;
        }
        return 2;
    }
    catch(const ob::Error &error) {
        std::cerr << "SDK_ERROR function=" << error.getFunction() << " args=" << error.getArgs()
                  << " message=" << error.what() << " status=" << error.getStatus() << '\n';
        return 3;
    }
    catch(const std::exception &error) {
        std::cerr << "ERROR " << error.what() << '\n';
        return 4;
    }
}

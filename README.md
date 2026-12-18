# Gemini 335Le · Mac 版刹车片识别
## 网线直连 Gemini 335Le

1. 使用原工位的独立直流供电，网线通过 USB-C 千兆网卡接 Mac。若使用 PoE，需配套的 PoE 供电器，Mac 网卡接数据端。[奥比中光接线说明](https://doc.orbbec.com/documentation/Orbbec%20Gemini%20330%20Series%20Documentation/Gemini%20330%20Series%20Quickstart%20Guide%20%28Ethernet%29)
2. **当前 Mac 的 USB 10/100 LAN 已实测可直接使用 DHCP，保持现有网络设置即可。** 没有 DHCP 服务器时请等网卡获得 169.254 开头的地址。当前相机临时地址为 169.254.97.10。如果仍在使用原工位静态配置，保留 192.168.123.222 / 255.255.255.0，相机目标为 192.168.123.10。
3. 关闭其他相机程序，在 VS Code「运行和调试」选择 **Mac · 335Le 网线实时识别**，按 F5。如系统提示访问本地网络，请允许。若未自动打开浏览器，访问 [光点云配深蓝框](http://127.0.0.1:5002/?recipe=%E5%85%89%E7%82%B9%E4%BA%91&scene=cfg-20260817-095235-232881) 或 [普通入口](http://127.0.0.1:5002)。切换模式前按 Shift+F5 停止。
4. 确认顶部已连接，左侧画面随实物更新。机位或料框改变时，先移走零件，点「抓取同步 RGB-D」和「绘制工作区 ROI」，沿箱内可用区域点至少 3 个点。在「背景与ROI设置」中用新名称保存空场。放入零件，选择配方和空场，不勾选定格帧，点「识别正反面与角度」。
5. 仅在提示相机 IP 变化时，停止程序，确认只有原工位相机直连。选择「Mac · 恢复相机临时 IP」并按 F5，程序核对相机 MAC 和网卡地址后尝试恢复到当前网段对应的临时地址。等待几秒后重新启动实时识别。正常启动不会修改 IP。

[实时入口](part_pose_rgbd/mac_live.py) 的终端命令为 `.venv/bin/python part_pose_rgbd/mac_live.py`。实时配方、空场和抓拍独立保存在 `Mac工位/`。未启用旧机位的机械臂坐标变换。若换相机，需核对 [采集桥](part_pose_rgbd/mac_camera.cpp) 中的设备标识并运行 `bash part_pose_rgbd/build_mac_camera.sh` 重编。使用交接包 2.9.3 头文件和官方 pyorbbecsdk2 2.1.3 中的 Mac SDK 2.10.6 动态库。2026-12-18 实测直连原相机，百兆网卡下彩色和深度均为 1280×800、5 fps。程序按 15、10、5 fps 顺序选择两路同时支持的最高档。两次抓拍均检出 6 件，判为 4 正、2 反，未用人工真值评估。

## 离线回放

在 VS Code 中打开整个「机械臂识别刹车片」文件夹，按 **F5**，选择 **Mac · FastSAM 离线识别**。浏览器打开 [本地回放](http://127.0.0.1:5002) 后，选「光点云」或「宽草」，点击「运行识别」。右上角显示实际使用的 MPS 或 CPU。用 Shift+F5 停止服务。

本机已装好隔离环境。启动入口为 [mac.py](part_pose_rgbd/mac.py)。Linux 的相机桥、网卡配置和 CUDA 启动脚本仍保留在原交接备份里。离线页面只回放两个 RGB-D 存档，没有相机实时取流、示教或机械臂控制。结果用于离线验证。

## 在 VS Code 运行

| 运行和调试配置 | 作用 |
|---|---|
| Mac · 335Le 网线实时识别 | 原工位相机预览、抓拍、示教和识别 |
| Mac · 恢复相机临时 IP | 按需单独运行 |
| Mac · FastSAM 离线识别 | 在 127.0.0.1:5002 启动页面，预热模型和两组 ROI |
| Mac · 回放两组 RGB-D | 在终端打印识别路径、检出数、实际后端和耗时 |
| Mac · 对比 CPU 与 MPS | 分别预热，在每帧上各测 15 次分割往返耗时 |

也可以在项目根目录的终端运行下面任一命令。建议依次运行，避免争用计算资源和输出目录。

```sh
.venv/bin/python part_pose_rgbd/mac.py web
.venv/bin/python part_pose_rgbd/mac.py replay --device mps
.venv/bin/python part_pose_rgbd/mac.py replay --device cpu
.venv/bin/python part_pose_rgbd/mac.py benchmark --runs 15
(cd part_pose_rgbd && ../.venv/bin/python -m unittest discover -s tests -v)
```

[Mac 加速器](part_pose_rgbd/mac_fastsam.py) 在独立常驻进程里执行 FastSAM-s，使用原项目的共享内存和轮廓协议。默认 auto 优先使用 MPS。MPS 不可用或推理出现可捕获的运行时错误时，用 CPU 加载同一模型并处理同一帧，后续保持 CPU，重新启动后再尝试 MPS。强制 mps 用于排查问题，禁止静默切换。若网络候选未通过原有的轮廓筛选，原算法仍可使用传统分割，请核对结果中的 segmentation.proposal_method。匹配、判面和位置计算继续使用 CPU。

## 本机实测

Apple M4，16 GB，Python 3.13.5，PyTorch 2.13.0，Ultralytics 8.4.90。使用交接模型 FastSAM-s.pt，imgsz 640，conf 0.15，IoU 0.70。Mac 使用 NumPy 2.5.5，原版 2.2.6 在本机矩阵乘法时出现的浮点警告已消失。111 项单测通过。

| 样例 | CPU 中位数 | MPS 中位数 | 加速比 | MPS 整帧识别结果 |
|---|---:|---:|---:|---|
| 光点云 | 84.54 ms | 38.88 ms | 2.17× | 8 正、5 反、0 拒识 |
| 宽草 | 75.95 ms | 33.39 ms | 2.27× | 1 正、3 反、0 拒识 |

表中时间从提交 ROI 到收到候选轮廓，包括进程通信和轮廓提取，排除启动、预热、RGB-D 筛选与判面。每组两次预热后计 15 次。页面显示单次工作进程内分割耗时和完整回放耗时，后者还包括文件读取、匹配与绘图，首次运行可能更慢。两组共 17 件的判面、框号与存档一致，配方角最大差异为 0.02°。与存档的一致性不能代表实际测量精度。

- [本次分割测速明细](Mac分割测速.json) · [单元测试日志](.runtime/live-tests.log)
- [光点云回放截图](.runtime/demo0.png) · [宽草回放截图](.runtime/demo1.png)
- 每次回放更新 `.runtime/captures/<抓拍编号>/annotated.jpg` 和 `results.json`。原始输入由本地硬链接引用，请勿直接修改。交接存档中的标注图和结果文件保留不动。
- 桌面原包和 [备份副本](备份/) 均保留。运行 `(cd 备份 && shasum -a 256 -c SHA256SUMS)` 校验。模型、数据、备份及运行环境未纳入 Git，在其他设备重建时需另带交接包。
- 本机依赖已固定到 [requirements-mac.txt](requirements-mac.txt)。如需重建，在根目录用原生 arm64 Python 3.13 执行 `python3 -m venv .venv`，再执行 `.venv/bin/python -m pip install -r requirements-mac.txt`。

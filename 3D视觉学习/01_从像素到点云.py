"""用 2026-12-18 的抓拍学习 RGB-D。默认只读，传 --replay 时在内存里重新检测。"""
from pathlib import Path
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Mac工位'
sys.path.insert(0, str(ROOT / 'part_pose_rgbd'))
os.environ['PART_POSE_DATA_ROOT'] = str(DATA)
import camera
import core

FRAME = '20261218_110553_466875'
GOOD_FRAME = '20261218_105455_067104'


def read(frame):
    return json.loads((DATA / 'captures' / frame / 'results.json').read_text())


def experiment():
    # 固定「测试」帧的 ROI、配方、阈值和图像，只换背景矩阵。
    result = read(FRAME)
    color, depth, xyz, _ = camera.load_capture(FRAME)
    roi = core.normalized_polygon_mask(depth.shape, result['roi_normalized'])
    # 从原始抓拍和学习用快照取背景。这样工位重新采集空箱也不会改变这次对照。
    loaded = camera.load_capture('20261218_110335_165094')[1]
    with np.load(Path(__file__).with_name('深蓝框原背景.npz')) as snapshot:
        blue = snapshot['background']
    return color, depth, xyz, roi, {'测试': loaded, '深蓝框': blue}


def foreground(color, depth, roi, background, low=8):
    # 两次实验都保留项目原来的蓝箱底面校正分支。Z=0 的像素不能用。
    floor, info = core._blue_bin_background(color, depth, roi, background, 100)
    valid = (roi > 0) & (floor > 0) & (depth > 0)
    # PGM 是 uint16。直接相减会让负数绕回到 65535。
    height = floor.astype(np.float32) - depth.astype(np.float32)
    height[~valid] = np.nan
    return floor, height, valid & (height >= low) & (height <= 100), info


def inspect_instance():
    # 第二个例子来自 10:54:55 的原始结果。用编号找对象，不能直接取列表第一项。
    result = read(GOOD_FRAME)
    _, _, xyz, _ = camera.load_capture(GOOD_FRAME)
    item = next(x for x in result['detections'] if x['display_number'] == 1)
    mask = np.zeros(xyz.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(item['contour'])], 255)
    valid = (mask > 0) & np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0)
    points = xyz[valid]
    center = np.median(points, axis=0)
    stored = np.array([item['position_camera_mm'][k] for k in 'xyz'])
    print('10:54:55 的 1 号框：有效点数', len(points), '逐轴中位数 XYZ (mm)', center.round(3))
    print('与原结果之差 (mm)', (center-stored).round(4))
    angle, ratio = core.mask_pca_angle(mask)
    print(f'轮廓主轴 {angle%180:.2f}°，特征值比 {ratio:.2f}，配方角 {item["theta_recipe_deg"]}°')
    print('注意：本例外轮廓填充可复现坐标，其他帧的展示轮廓可能经过扩张或填洞。')


def plane_exercise(color, xyz, height, u, v):
    """学习拓展。用蓝色且接近工作背景的点估计三维箱底平面。"""
    b, g, r = cv2.split(color.astype(np.int16))
    valid = np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0)
    # height 已在 ROI 外和无效位置设为 NaN，这些位置不会入选。
    sample = valid & (b-r > 45) & (b-g > 12) & (np.abs(height) < 4)
    points = xyz[sample].astype(np.float64)
    if len(points) < 3:
        raise ValueError('可用箱底点不足')
    origin = points.mean(axis=0)
    # 面内两个方向变化大。垂直于面的方向变化最小，对应最小奇异值。
    _, values, vt = np.linalg.svd(points - origin, full_matrices=False)
    if values[1] < 1e-6:
        raise ValueError('采样点共线，无法唯一确定平面')
    normal = vt[-1]
    if normal[2] > 0:
        normal = -normal  # 让朝相机一侧的高度为正
    residual = np.abs((points - origin) @ normal)
    print('拓展实验，三维平面采样点', len(points), '单位法向量', normal.round(5))
    print('拟合点绝对残差 P50/P95 (mm)', np.percentile(residual, [50, 95]).round(2))
    if valid[v, u] and np.isfinite(height[v, u]):
        distance = (xyz[v, u] - origin) @ normal
        print(f'沿光轴的深度差 {height[v,u]:.2f} mm，沿拟合平面法线的有符号距离 {distance:.2f} mm')
    else:
        print('所选像素缺少有效的点或背景，跳过距离比较。')


def replay(color, depth, xyz, roi, backgrounds):
    import mac
    import accelerated_segmenter as worker
    os.environ['PART_POSE_PROCESS_MATCHING'] = '0'
    mac.configure_accelerator('auto')
    saved = read(FRAME)
    recipe = core.load_recipe(DATA / 'recipes', saved['recipe_id'])
    try:
        print('FastSAM', worker.warm_accelerated_segmenter())
        for name, bg in backgrounds.items():
            result = core.detect_parts(
                color, depth, xyz, roi, recipe, background_depth=bg,
                min_height_mm=8, max_height_mm=100, table_zero_image_deg=0,
                **saved['thresholds'])
            seg = result['segmentation']
            if seg.get('accelerator_error'):
                raise RuntimeError(seg['accelerator_error'])
            print(name, '检出', result['count'], '接受', result['accepted_count'],
                  '分割路径', seg.get('proposal_method'), '箱底校正', seg.get('blue_bin_floor'))
            for item in result['detections']:
                print(item['display_number'], item['side'], item['theta_recipe_deg'],
                      [round(item['position_camera_mm'][k], 2) for k in 'xyz']
                      if item['position_camera_mm'] else None)
    finally:
        worker.shutdown_accelerated_segmenter()
        core.shutdown_match_processes()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pixel', type=int, nargs=2, default=(635, 359), metavar=('U','V'))
    parser.add_argument('--min-height', type=float, default=8, help='仅用于前景像素实验，单位 mm')
    parser.add_argument('--replay', action='store_true', help='用原阈值分别运行两次完整识别')
    parser.add_argument('--plane', action='store_true', help='用三维点拟合箱底平面并计算有符号距离')
    args = parser.parse_args()
    color, depth, xyz, roi, backgrounds = experiment()
    u, v = args.pixel
    if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1] and 0 <= args.min_height <= 100):
        parser.error('请检查像素范围或高度阈值')
    print('11:05:53 的彩色、深度、点云数组尺寸', color.shape, depth.shape, xyz.shape)
    point = xyz[v, u]
    valid_point = np.isfinite(point).all() and point[2] > 0
    print('像素 (u,v)', (u,v), '相机 XYZ (mm)', point.round(2) if valid_point else '无效')
    if not roi[v, u]:
        print('该像素在检测区域以外，不参与高度筛选。')
    for name, bg in backgrounds.items():
        floor, h, fg, info = foreground(color, depth, roi, bg, args.min_height)
        print(name, '原背景', bg[v,u], '工作背景', round(float(floor[v,u]),2),
              '当前 Z', depth[v,u], '高度差', round(float(h[v,u]),2),
              '通过高度筛选', bool(fg[v,u]), '整个 ROI 通过的像素数', int(fg.sum()))
        if args.plane and name == '深蓝框':
            plane_exercise(color, xyz, h, u, v)
    inspect_instance()
    if args.replay:
        replay(color, depth, xyz, roi, backgrounds)

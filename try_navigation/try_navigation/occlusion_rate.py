#!/usr/bin/env python3
"""上向き LiDAR の点群を短く重ねて、上半球の遮蔽率（occ）をリアルタイムに出す.

入力
  /pcd_rotation_lidar2  PointCloud2（livox_frame、z は地面基準 = LiDAR 座標の z + lidar_height）
  /odom/combine         重ね合わせ用の姿勢（EKF の出力は使わない）
出力（std_msgs/Float32）
  /occlusion_rate         output_band で選んだ値（ekf_gnss_match の r_mode=occ が読む）
  /occlusion_rate/all     全体（ray_el_min_deg 以上の全レイ）
  /occlusion_rate/e45_60  仰角 45〜60° 帯
  /occlusion_rate/debug   Float64MultiArray（項目名は layout.dim[0].label）
遮蔽の定義は lidar-occlusion-gps の occlusion_core.py と同じ
  フィボナッチ格子 N=1000（上半球）、点は 1.5 < 距離 < 30m かつ仰角 > 15°、レイから 5° 以内に点があれば遮蔽
違い: 点の代わりに（方位, 仰角）1° 格子の占有セルで判定する（レイ→セルの対応表は起動時に 1 回だけ作る）
真上の死角（fov_max_deg より上）
  blind_mode=open（既定）: 点が無ければ空いている扱い（GLIM 版と同じ）
  blind_mode=fill        : 当たっていないレイを、fov_max_deg 直下の帯の遮蔽率で埋める
パラメータは config/occlusion_rate.yaml（インストール先）を自動で読む。-p や launch の指定が優先。
  ros2 run try_navigation occlusion_rate --ros-args -p use_sim_time:=true
"""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, fields
import math
import os
import time

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from nav_msgs.msg import Odometry
import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32, Float64MultiArray, MultiArrayDimension
import yaml

GOLDEN = (1.0 + 5 ** 0.5) / 2.0

DEBUG_FIELDS = [
    'occ_all', 'occ_e45_60', 'n_scans', 'n_points', 'n_cells',
    'window_dist', 'window_sec', 'proc_ms', 'fill_ratio',
]


# ======================================================================
# 計算部分（ROS に依存しない）
# ======================================================================
@dataclass
class OccConfig:
    lidar_height: float = 0.77        # pcd_rotation_lidar2 の MID360_HIGHT と同じ値 [m]
    lidar_x: float = 0.0              # LiDAR の取り付け位置（ロボット座標、前方+）[m]
    lidar_y: float = 0.0              # （左+）[m]
    voxel_size: float = 0.3           # [m]
    min_dist: float = 1.5             # [m]
    max_dist: float = 30.0            # [m]
    point_el_min_deg: float = 15.0    # これより低い点は遮蔽物とみなさない
    n_rays: int = 1000
    ray_el_min_deg: float = 0.0       # 分母に入れるレイの下限（0 = GLIM 版と同じ全レイ）
    hit_angle_deg: float = 5.0
    grid_res_deg: float = 1.0
    band_el_min_deg: float = 45.0     # E45–60 帯
    band_el_max_deg: float = 60.0
    window_dist: float = 5.0          # 重ねる範囲（走行距離）[m]
    window_time: float = 5.0          # 重ねる範囲（時間の上限）[s]
    blind_mode: str = 'open'          # open / fill
    fov_max_deg: float = 52.0         # LiDAR の上端の仰角
    fill_band_deg: float = 7.0        # fill に使う帯の幅（fov_max_deg の直下）


def fibonacci_hemisphere(n):
    """上半球の単位ベクトル (n, 3). occlusion_core.py / sector_occlusion.py と同じ格子."""
    i = np.arange(n)
    z = 1.0 - (i + 0.5) / n
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    phi = 2.0 * np.pi * i / GOLDEN
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def voxel_downsample(pts, size):
    """ボクセルごとに 1 点だけ残す（代表点は元の点。中心に寄せない）."""
    if len(pts) == 0 or size <= 0.0:
        return pts
    keys = np.floor(pts / size).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return pts[idx]


class SkyGrid:
    """（方位, 仰角）格子とレイ→セルの対応表."""

    def __init__(self, cfg):
        self.res = cfg.grid_res_deg
        self.n_az = int(round(360.0 / self.res))
        self.n_el = int(round(90.0 / self.res))
        self.rays = fibonacci_hemisphere(cfg.n_rays)
        self.ray_el = np.degrees(np.arcsin(np.clip(self.rays[:, 2], -1.0, 1.0)))

        el_c = np.radians((np.arange(self.n_el) + 0.5) * self.res)
        az_c = np.radians((np.arange(self.n_az) + 0.5) * self.res - 180.0)
        el_g, az_g = np.meshgrid(el_c, az_c, indexing='ij')          # (n_el, n_az)
        cells = np.stack([np.cos(el_g) * np.cos(az_g), np.cos(el_g) * np.sin(az_g),
                          np.sin(el_g)], axis=-1).reshape(-1, 3).astype(np.float32)
        cos_th = math.cos(math.radians(cfg.hit_angle_deg))
        idx_list, offsets, pos = [], [], 0
        rays32 = self.rays.astype(np.float32)
        for s in range(0, len(rays32), 100):                          # メモリを抑えるため分割
            dots = rays32[s:s + 100] @ cells.T
            for row in dots:
                idx = np.nonzero(row > cos_th)[0]
                if len(idx) == 0:                                     # 念のため（格子が粗すぎる場合）
                    idx = np.array([int(np.argmax(row))])
                offsets.append(pos)
                idx_list.append(idx)
                pos += len(idx)
        self.cell_idx = np.concatenate(idx_list).astype(np.int64)
        self.offsets = np.array(offsets, dtype=np.int64)

    def cells_of(self, dirs):
        """単位ベクトル → セル番号."""
        el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0)))
        az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
        i_el = np.clip((el / self.res).astype(np.int64), 0, self.n_el - 1)
        i_az = np.clip(((az + 180.0) / self.res).astype(np.int64), 0, self.n_az - 1)
        return i_el * self.n_az + i_az

    def ray_hits(self, occupied_cells):
        occ = np.zeros(self.n_el * self.n_az, dtype=np.uint8)
        occ[occupied_cells] = 1
        return np.maximum.reduceat(occ[self.cell_idx], self.offsets).astype(bool)


class OcclusionEstimator:
    """スキャンを窓の分だけ重ねて occ を計算する."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.grid = SkyGrid(cfg)
        el = self.grid.ray_el
        self.mask_all = el >= cfg.ray_el_min_deg
        self.mask_band = (el >= cfg.band_el_min_deg) & (el < cfg.band_el_max_deg)
        self.mask_blind = el > cfg.fov_max_deg
        self.mask_fill_ref = ((el > cfg.fov_max_deg - cfg.fill_band_deg)
                              & (el <= cfg.fov_max_deg))
        self.sin_el_min = math.sin(math.radians(cfg.point_el_min_deg))
        self.scans = deque()          # (t, 走行距離, 点群 (N,3) odom 座標・z は地面基準)

    def sensor_pose(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + c * self.cfg.lidar_x - s * self.cfg.lidar_y,
                y + s * self.cfg.lidar_x + c * self.cfg.lidar_y)

    def add_scan(self, t, dist, pose, xyz):
        """xyz: livox_frame の点 (N,3)（z は地面基準）. pose: (x, y, yaw) odom 座標."""
        cfg = self.cfg
        p = np.asarray(xyz, dtype=np.float32)
        p = p[np.isfinite(p).all(axis=1)]
        zs = p[:, 2] - cfg.lidar_height
        r = np.linalg.norm(np.column_stack([p[:, 0], p[:, 1], zs]), axis=1)
        # センサより下・近すぎる点（自分の車体）・遠すぎる点は捨てる
        keep = (zs > 0.0) & (r > cfg.min_dist) & (r < cfg.max_dist + cfg.window_dist)
        p = voxel_downsample(p[keep], cfg.voxel_size)
        x, y, yaw = pose
        sx, sy = self.sensor_pose(x, y, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.empty_like(p)
        w[:, 0] = sx + c * p[:, 0] - s * p[:, 1]
        w[:, 1] = sy + s * p[:, 0] + c * p[:, 1]
        w[:, 2] = p[:, 2]
        self.scans.append((t, dist, w))

    def prune(self, t_now, dist_now):
        cfg = self.cfg
        while self.scans and (dist_now - self.scans[0][1] > cfg.window_dist
                              or t_now - self.scans[0][0] > cfg.window_time):
            self.scans.popleft()

    def compute(self, pose):
        """今の姿勢から見た occ. 戻り値: (occ_all, occ_band, info dict)."""
        cfg = self.cfg
        if not self.scans:
            return None
        pts = np.concatenate([s[2] for s in self.scans], axis=0)
        pts = voxel_downsample(pts, cfg.voxel_size)
        x, y, yaw = pose
        sx, sy = self.sensor_pose(x, y, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pts[:, 0] - sx, pts[:, 1] - sy
        rel = np.column_stack([c * dx + s * dy, -s * dx + c * dy, pts[:, 2] - cfg.lidar_height])
        d = np.linalg.norm(rel, axis=1)
        keep = ((d > cfg.min_dist) & (d < cfg.max_dist)
                & (rel[:, 2] > self.sin_el_min * d))
        dirs = rel[keep] / d[keep, None]
        cells = np.unique(self.grid.cells_of(dirs))
        hit = self.grid.ray_hits(cells).astype(float)

        fill_ratio = -1.0
        if cfg.blind_mode == 'fill':
            ref = self.mask_fill_ref
            fill_ratio = float(hit[ref].mean()) if ref.any() else 0.0
            blind_miss = self.mask_blind & (hit < 0.5)
            hit[blind_miss] = fill_ratio
        occ_all = float(hit[self.mask_all].mean()) if self.mask_all.any() else 0.0
        occ_band = float(hit[self.mask_band].mean()) if self.mask_band.any() else 0.0
        info = dict(n_scans=len(self.scans), n_points=int(keep.sum()), n_cells=len(cells),
                    window_dist=self.scans[-1][1] - self.scans[0][1],
                    window_sec=self.scans[-1][0] - self.scans[0][0], fill_ratio=fill_ratio)
        return occ_all, occ_band, info


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class OdomBuffer:
    """/odom/combine の履歴. 時刻で補間した姿勢と走行距離を返す."""

    def __init__(self, maxlen=600, jump_thresh=1.0):
        self.t = deque(maxlen=maxlen)
        self.v = deque(maxlen=maxlen)     # (x, y, yaw, 走行距離)
        self.jump = jump_thresh
        self.dist = 0.0

    def add(self, t, x, y, yaw):
        if self.t and t <= self.t[-1]:
            return
        if self.v:
            step = math.hypot(x - self.v[-1][0], y - self.v[-1][1])
            if step <= self.jump:         # 飛んだ分は走行距離に入れない
                self.dist += step
        self.t.append(t)
        self.v.append((x, y, yaw, self.dist))

    def at(self, t, tol):
        """時刻 t の (x, y, yaw, dist). 範囲外で tol より離れていれば None."""
        if not self.t:
            return None
        ts = self.t
        if t <= ts[0]:
            return self.v[0] if ts[0] - t <= tol else None
        if t >= ts[-1]:
            return self.v[-1] if t - ts[-1] <= tol else None
        i = bisect_left(ts, t)
        t0, t1 = ts[i - 1], ts[i]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        x0, y0, yaw0, d0 = self.v[i - 1]
        x1, y1, yaw1, d1 = self.v[i]
        return (x0 + a * (x1 - x0), y0 + a * (y1 - y0),
                wrap_angle(yaw0 + a * wrap_angle(yaw1 - yaw0)), d0 + a * (d1 - d0))


def cloud_to_xyz(msg):
    """PointCloud2 → (N,3) float32. x, y, z が float32 である前提（offset はフィールドから読む）."""
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    if n == 0 or not all(k in off for k in ('x', 'y', 'z')):
        return np.zeros((0, 3), dtype=np.float32)
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                   'offsets': [off['x'], off['y'], off['z']], 'itemsize': msg.point_step})
    arr = np.frombuffer(bytes(msg.data), dtype=dt, count=n)
    return np.column_stack([arr['x'], arr['y'], arr['z']])


# ======================================================================
# ROS2 ノード
# ======================================================================
NODE_PARAMS = {
    'cloud_topic': '/pcd_rotation_lidar2',
    'odom_topic': '/odom/combine',
    'output_topic': '/occlusion_rate',
    'output_band': 'e45_60',          # /occlusion_rate に出す値: e45_60 / all
    'rate_hz': 2.0,
    'stamp_source': 'auto',           # auto / header / receive（auto: ずれが 1 秒を超えたら受信時刻）
    'odom_tolerance': 0.3,            # 点群と odom の時刻差の許容 [s]
    'stale_sec': 1.0,                 # 最新の点群がこれより古ければ出さない（EKF は cov7 に戻る）
    'log_sec': 5.0,
}

DEFAULT_PARAMS_FILE = ('try_navigation', 'config', 'occlusion_rate.yaml')


def load_default_params(logger):
    try:
        pkg, sub, name = DEFAULT_PARAMS_FILE
        path = os.path.join(get_package_share_directory(pkg), sub, name)
        with open(path, encoding='utf-8') as fp:
            data = yaml.safe_load(fp) or {}
    except (PackageNotFoundError, OSError, yaml.YAMLError) as e:
        logger.warn('パラメータファイルを読めない → コード内の既定値で動く: %s' % e)
        return {}
    params = {}
    for key in ('/**', 'occlusion_rate', '/occlusion_rate'):
        block = data.get(key)
        if isinstance(block, dict):
            params.update(block.get('ros__parameters') or {})
    logger.info('パラメータファイル: %s（%d 項目）' % (path, len(params)))
    return params


def _coerce(default, value):
    if value is None:
        return default
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ('true', '1', 'yes', 'on')
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, str):
        return str(value)
    return value


def _stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class OcclusionRateNode(Node):
    def __init__(self):
        super().__init__('occlusion_rate')
        file_params = load_default_params(self.get_logger())
        cfg = OccConfig()
        for f in fields(OccConfig):
            default = getattr(cfg, f.name)
            init = _coerce(default, file_params.get(f.name, default))
            self.declare_parameter(f.name, init, ParameterDescriptor(dynamic_typing=True))
            setattr(cfg, f.name, _coerce(default, self.get_parameter(f.name).value))
        p = {}
        for name, default in NODE_PARAMS.items():
            init = _coerce(default, file_params.get(name, default))
            self.declare_parameter(name, init, ParameterDescriptor(dynamic_typing=True))
            p[name] = _coerce(default, self.get_parameter(name).value)
        if cfg.blind_mode not in ('open', 'fill'):
            self.get_logger().warn('blind_mode %r は不明 → open として扱う' % cfg.blind_mode)
            cfg.blind_mode = 'open'
        if p['output_band'] not in ('e45_60', 'all'):
            self.get_logger().warn('output_band %r は不明 → e45_60 として扱う' % p['output_band'])
            p['output_band'] = 'e45_60'
        self.p, self.cfg = p, cfg

        t0 = time.perf_counter()
        self.est = OcclusionEstimator(cfg)
        self.odom = OdomBuffer()
        self.last_cloud = None        # (t, x, y, yaw, dist)
        self.last_log = None
        self.n_drop = 0
        self.debug = dict.fromkeys(DEBUG_FIELDS, 0.0)

        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         durability=QoSDurabilityPolicy.VOLATILE)
        self.create_subscription(Odometry, p['odom_topic'], self.cb_odom, qos)
        self.create_subscription(PointCloud2, p['cloud_topic'], self.cb_cloud, qos)
        out = p['output_topic']
        self.pub = self.create_publisher(Float32, out, 10)
        self.pub_all = self.create_publisher(Float32, out + '/all', 10)
        self.pub_band = self.create_publisher(Float32, out + '/e45_60', 10)
        self.pub_debug = self.create_publisher(Float64MultiArray, out + '/debug', 10)
        self.create_timer(1.0 / max(p['rate_hz'], 0.1), self.on_timer)

        self.get_logger().info(
            f"occlusion_rate: out={out} ({p['output_band']}) h={cfg.lidar_height:.2f}m "
            f'window={cfg.window_dist:.1f}m/{cfg.window_time:.1f}s blind={cfg.blind_mode} '
            f'rays={len(self.est.grid.rays)} table={len(self.est.grid.cell_idx)} '
            f'({(time.perf_counter() - t0) * 1e3:.0f} ms)')

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _msg_time(self, stamp, now):
        t = _stamp_sec(stamp)
        mode = self.p['stamp_source']
        if mode == 'receive' or t <= 0.0:
            return now
        if mode == 'header':
            return t
        return t if abs(t - now) <= 1.0 else now

    def cb_odom(self, msg):
        q = msg.pose.pose.orientation
        pos = msg.pose.pose.position
        t = self._msg_time(msg.header.stamp, self._now())
        self.odom.add(t, pos.x, pos.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def cb_cloud(self, msg):
        t = self._msg_time(msg.header.stamp, self._now())
        pose = self.odom.at(t, self.p['odom_tolerance'])
        if pose is None:
            self.n_drop += 1
            return
        x, y, yaw, dist = pose
        self.est.add_scan(t, dist, (x, y, yaw), cloud_to_xyz(msg))
        self.last_cloud = (t, x, y, yaw, dist)

    def on_timer(self):
        now = self._now()
        if self.last_cloud is None or now - self.last_cloud[0] > self.p['stale_sec']:
            return
        t0 = time.perf_counter()
        t, x, y, yaw, dist = self.last_cloud
        self.est.prune(t, dist)
        res = self.est.compute((x, y, yaw))
        if res is None:
            return
        occ_all, occ_band, info = res
        ms = (time.perf_counter() - t0) * 1e3
        sel = occ_band if self.p['output_band'] == 'e45_60' else occ_all
        self.pub.publish(Float32(data=float(sel)))
        self.pub_all.publish(Float32(data=float(occ_all)))
        self.pub_band.publish(Float32(data=float(occ_band)))
        self.debug.update(info, occ_all=occ_all, occ_e45_60=occ_band, proc_ms=ms)
        dbg = Float64MultiArray()
        dbg.layout.dim = [MultiArrayDimension(label=','.join(DEBUG_FIELDS),
                                              size=len(DEBUG_FIELDS), stride=len(DEBUG_FIELDS))]
        dbg.data = [float(self.debug[k]) for k in DEBUG_FIELDS]
        self.pub_debug.publish(dbg)
        self._log(now)

    def _log(self, now):
        period = self.p['log_sec']
        if period <= 0.0 or (self.last_log is not None and now - self.last_log < period):
            return
        self.last_log = now
        d = self.debug
        self.get_logger().info(
            f"occ all={d['occ_all']:.3f} e45_60={d['occ_e45_60']:.3f} "
            f"scans={int(d['n_scans'])} pts={int(d['n_points'])} "
            f"win={d['window_dist']:.1f}m/{d['window_sec']:.1f}s {d['proc_ms']:.0f}ms "
            f'drop={self.n_drop}')


def main(args=None):
    rclpy.init(args=args)
    node = OcclusionRateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

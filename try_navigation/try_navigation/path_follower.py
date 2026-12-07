# rclpy (ROS 2のpythonクライアント)の機能を使えるようにします。
import rclpy
# rclpy (ROS 2のpythonクライアント)の機能のうちNodeを簡単に使えるようにします。こう書いていない場合、Nodeではなくrclpy.node.Nodeと書く必要があります。
from rclpy.node import Node
import std_msgs.msg as std_msgs
import nav_msgs.msg as nav_msgs
import sensor_msgs.msg as sensor_msgs
import numpy as np
import math
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
import time
import geometry_msgs.msg as geometry_msgs
from rclpy.action import ActionServer ####
from my_msgs.action import StopFlag ####
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int32
from std_msgs.msg import String
import tkinter as tk
from threading import Thread
from my_msgs.msg import RoadsideInfo
from visualization_msgs.msg import Marker, MarkerArray
from try_navigation.marker_utils import create_zone_markers, create_target_marker
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped
from sklearn.cluster import DBSCAN

navigation_status = "Initializing..."

# GUI
def start_gui():
    global navigation_status
    root = tk.Tk()
    root.title("Navigation Status")
    label = tk.Label(root, text=navigation_status, font=("Helvetica", 32))
    label.pack(padx=20, pady=20)

    def update_label():
        label.config(text=navigation_status)
        root.after(200, update_label)

    update_label()
    root.mainloop()
    
# C++と同じく、Node型を継承します。
class PathFollower(Node):
    # コンストラクタです、PcdRotationクラスのインスタンスを作成する際に呼び出されます。
    def __init__(self):
        # 継承元のクラスを初期化します。
        super().__init__('path_follower_node')
        
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth = 1
        ) # BEST_EFFORT
        
        qos_profile_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth = 1
        )

        # set parameter (launch can change this parameter)
        self.declare_parameter('odom', '/fusion/odom_gnss_match') # /fusion/odom_gnss_match
        
        # define parameter
        odom_topic = self.get_parameter('odom').get_parameter_value().string_value

        # actionサーバーの生成(tuika)
        self.server = ActionServer(self,
            StopFlag, "stop_flag", self.listener_callback)
        
        # Subscriptionを作成。
        self.subscription = self.create_subscription(nav_msgs.Path, '/potential_astar_path', self.get_path, qos_profile) #set subscribe pcd topic name
        #self.subscription = self.create_subscription(nav_msgs.Odometry,'/odom/wheel_imu', self.get_odom, qos_profile_sub) # /odom/wheel_spimu
        self.subscription = self.create_subscription(nav_msgs.Odometry, odom_topic, self.get_odom, qos_profile_sub)
        #self.subscription = self.create_subscription(nav_msgs.Odometry,'/odom_ekf_match', self.get_odom, qos_profile_sub)
        #self.subscription = self.create_subscription(nav_msgs.Odometry,'/odom_ref_slam', self.get_odom_ref, qos_profile_sub)
        self.subscription = self.create_subscription(nav_msgs.Odometry, '/odom/UM982' , self.get_odom_ref, qos_profile_sub) #/fusion/odom
        self.subscription = self.create_subscription(sensor_msgs.PointCloud2, '/pcd_segment_obs', self.obs_steer, qos_profile)
        self.step_sub = self.create_subscription(sensor_msgs.PointCloud2, '/pcd_segment_low_step', self.low_obs_steer, qos_profile)
        self.goal_sub = self.create_subscription(PoseStamped, '/goal_pose', self.goal_pose_callback, qos_profile)
        self.stop_sub = self.create_subscription(String, '/stop_sign_status', self.stop_sign_callback, 10)
        self.human_sub = self.create_subscription(String, '/human_status', self.human_callback, 10)
        self.waypoint_number_sub = self.create_subscription(Int32,'/waypoint_number', self.get_waypoint_number, qos_profile_sub)
        self.roadside_sub = self.create_subscription(RoadsideInfo, "/roadside_info", self.roadside_callback, 10)
        self.stop_line_sub = self.create_subscription(std_msgs.Bool, "/stop_line", self.stopline_callback, 10)
        self.roadside_follow_detected_sub = self.create_subscription(std_msgs.Bool, '/roadside/detected', self.roadside_follow_detected_callback, qos_profile)
        self.roadside_follow_angle_sub = self.create_subscription(std_msgs.Float32, '/roadside/target_angle', self.roadside_follow_angle_callback, qos_profile)
        self.skip_path_stop_sub = self.create_subscription(std_msgs.Int32, '/skip_path_stop', self.skip_path_stop_callback, qos_profile_sub)
        self.subscription  # 警告を回避するために設置されているだけです。削除しても挙動はかわりません。
        
        # タイマーを0.05秒（50ミリ秒）ごとに呼び出す
        self.timer = self.create_timer(0.05, self.robot_ctrl)
        
        
        # Publisherを作成
        self.cmd_vel_publisher = self.create_publisher(geometry_msgs.Twist, 'cmd_vel', qos_profile) #set publish pcd topic name
        self.pcd_test_publisher = self.create_publisher(sensor_msgs.PointCloud2, 'pcd_test_global', qos_profile) 
        self.pcd_jam_publisher = self.create_publisher(sensor_msgs.PointCloud2, 'pcd_jam', qos_profile) 
        self.marker_pub = self.create_publisher(MarkerArray, 'wall_follow_markers', 10)
        self.stop_marker_pub = self.create_publisher(Marker, "/stop_global_marker_gnss", qos_profile)
        self.skip_matching_stop_pub = self.create_publisher(std_msgs.Int32, '/skip_matching_stop', qos_profile)
        self.stuck_level_pub = self.create_publisher(Int32, '/stuck_level', qos_profile)
        self.declare_parameter('debug_marker', True)
        self.debug_marker = self.get_parameter('debug_marker').get_parameter_value().bool_value
        # wall follow range (x_min, x_max, y_min, y_max)
        self.rh_range = (1.0, 1.3, -1.0, 0.0)
        self.lh_range = (1.0, 1.3, 0.0, 1.0)
        self.rh_range_wide = (1.0, 1.3, -1.5, 0.0)
        self.lh_range_wide = (1.0, 1.3, 0.0, 1.5)
        # emergency avoid range (x_min, x_max, y_min, y_max)
        self.r_near_range = (-0.2, 0.55, -0.5, 0.0)
        self.l_near_range = (-0.2, 0.55,  0.0, 0.5)
        self.c_near_range = (0.0, 0.55, -0.4, 0.4)
        self.back_near_range = (-0.7, -0.4, -0.4, 0.4)
        # emergency avoid
        self.emergency_turn_active = False
        self.emergency_turn_rad = 0.0
        self.emergency_angle = 10 # [deg]
        self.emergency_flag = 0
        self.add_emergency_dist = 0.0
        # safety zone (x_min, x_max, y_min, y_max) [m], obs frame
        # body mask in pcd_height_segmentation: x -0.55~0.10, y -0.29~0.29
        self.safety_stop_range = (0.00, 0.40, -0.35, 0.35)
        self.safety_slow_range = (0.40, 1.30, -0.35, 0.35)
        self.safety_slow_speed = 0.20
        self.safety_min_points = 3
        # stuck recovery
        self.stop_time = None   # 止まった時刻（走っている間は None）
        self.back_time = None   # 下がり始めた時刻（下がっていない間は None）
        self.back_pos = None    # 下がり始めた位置
        self.stuck_count = 0       # スタック回数（最後にスタックした位置から3m動いたら0に戻す）
        self.stuck_pos = None      # 最後にスタックした位置
        self.stuck_per_level = 3   # 何回スタックしたら1段上げるか
        self.obs_frame_id = 'odom'
        self.trail_id = 0

        #パラメータ init
        self.path_plan = np.array([[0],[0],[0]])
        
        #positon init
        self.position_x = 0.0 #[m]
        self.position_y = 0.0 #[m]
        self.position_z = 0.0 #[m]
        self.theta_x = 0.0 #[deg]
        self.theta_y = 0.0 #[deg]
        self.theta_z = 0.0 #[deg]
        
        #positon init
        self.ref_position_x = 0.0 #[m]
        self.ref_position_y = 0.0 #[m]
        self.ref_position_z = 0.0 #[m]
        self.ref_theta_x = 0.0 #[deg]
        self.ref_theta_y = 0.0 #[deg]
        self.ref_theta_z = 0.0 #[deg]
        
        #path follow
        self.target_dist = 1.2
        self.target_dist_near = 0.3
        self.stop_flag = 1
        self.rotation_flag = 0
        self.target_yaw = 0.0
        
        #pd init
        self.e_n = 0;
        self.e_n1 = 0;
        self.k_p = 0.6;
        self.k_d = 0.3;

        self.max_acc = 0.1
        self.max_dec = 0.3
        self.last_speed = 0.0
        
        self.stop_xy_test = [8, 10, -10, 10]
        self.stop_xy_test_flag = 1
        
        self.stop_xy = np.array([ 
            #xmin,   xmax,  ymin,  ymax,flag,line, 90deg, wp
            [  999,   999,   999,   999, 0.0, 1.0,  0.0,  68], #siyakusyo1 no stop
            [ 60.0,  75.0, -50.0, -46.5, 1.0, 0.0,  0.0,  74], #siyakusyo2
            [ 40.5,  60.0,-140.0,-136.25, 1.0, 0.0,  0.0,  92], #dourotan1
            [ 40.5,  60.0,-162.0,-159.5, 1.0, 0.0,  0.0,  97], #dourotan2
            [109.5, 111.0,-264.0,-244.0, 1.0, 0.0,  0.0, 128], #dourotan3
            [187.0, 190.5,-274.0,-254.0, 1.0, 0.0,  0.0, 143], #singoumaeteisisen1
            [192.0, 194.5,-274.0,-254.0, 1.0, 0.0,-95.0, 144], #singoumae1
            [125.0, 130.9,-475.5,-455.0, 1.0, 0.0,177.0, 198], #dourotan4
            [-65.0, -35.0,-485.5,-435.0, 1.0, 0.0,  0.0, 235], #ekimae no stop
            [120.0, 125.0,-475.0,-455.0, 1.0, 0.0, -2.0, 306], #dourotan5
            [187.0, 210.5,-294.0,-290.0, 1.0, 0.0,  0.0, 354], #singoumaeteisisen2
            [180.0, 200.5,-279.7,-275.0, 1.0, 0.0,  0.0, 358], #singoumae2
            [113.5, 118.0,-264.0,-244.0, 1.0, 0.0,  0.0, 378], #dourotan6
            [ 40.5,  60.0,-166.0,-160.5, 1.0, 0.0,  0.0, 412], #dourotan7
            [ 40.5,  60.0,-142.5,-139.0, 1.0, 0.0,  0.0, 417], #dourotan8
            [ 53.0,  73.0, -59.0, -55.0, 1.0, 0.0,  0.0, 434], #siyakusyo3
            [ 58.0,  78.0, -25.8, -22.5, 1.0, 0.0,  0.0, 440], #siyakusyo4
            [  999,   999,   999,   999, 0.0, 0.0,  0.0, 999] ]) #
        self.stop_num = 0;
        
        #obs
        self.obs_points = np.array([[],[],[],[]])
        self.low_step_obs_points = np.array([[],[],[],[]])
        self.r_near_obs = 0
        self.l_near_obs = 0
        self.c_near_obs = 0
        self.rh_obs = 0
        self.lh_obs = 0
        self.ch_obs = 0
        self.back_near_obs = 0
        self.t_stamp = 0

        # angle megin for gps heading 
        self.angle_diff = 30
        
        # jam process
        self.jam_timer = self.get_clock().now()
        self.none_jam_timer = self.get_clock().now()
        self.jam_active = False
        self.jam_last_print = -1
        self.c_jam_obs = 0
        self.waypoint_number = 0
        self.jam_min_points = 200
        # jam rotation
        self.jam_rotation_active = False  # 旋回中

        # roadside
        self.roadside_detected = False
        self.boundary_distance = 0.0
        self.boundary_angle = 0.0
        self.safe_dist = 0.20
        self.recover_dist = 0.55

        #roadside_follow(reflection)
        self.roadside_follow_detected = False
        self.roadside_follow_rad = 0.0
        self.roadside_follow_time = None

        # stop line
        self.stop_line = None
        self.start_rotation = False

        # 相手側にスキップ通知を送信済みの停止地点
        self.notified_stop_wps = set()
        # 相手側からスキップ通知を受信済みの停止地点
        self.skipped_stop_wps = set()

    # actionリクエストの受信時に呼ばれる(tuika)
    def listener_callback(self, goal_handle):
        global navigation_status
        self.get_logger().info(f"Received goal with a: {goal_handle.request.a}, b: {goal_handle.request.b}")
        
        # クライアントから送られたaをstop_flagに代入
        self.stop_flag = goal_handle.request.a
        print(f"stop_flag set to: {self.stop_flag}")
        if self.stop_flag == 0:
            navigation_status = "GO"
            self.rotation_flag = 0
        else:
            navigation_status = "STOP"
            self.target_yaw = float(goal_handle.request.b)
            if (144 <= self.waypoint_number <= 145) or (197 <= self.waypoint_number <= 199) or (304 <= self.waypoint_number <= 306):
                self.rotation_flag = 1
        
        # フィードバックの返信
        for i in range(1):
            feedback = StopFlag.Feedback()
            feedback.rate = i * 0.1
            goal_handle.publish_feedback(feedback)
            #time.sleep(0.5)

        # レスポンスの返信
        goal_handle.succeed()
        result = StopFlag.Result()
        result.sum = goal_handle.request.a + goal_handle.request.b  # 結果の計算
        return result        

    def skip_path_stop_callback(self, msg):
        stop_wp = int(msg.data)

        if stop_wp in self.skipped_stop_wps:
            return
        if self.stop_num >= len(self.stop_xy) - 1:
            return

        current_stop_wp = int(self.stop_xy[self.stop_num, 7])

        if current_stop_wp == stop_wp:
            self.skipped_stop_wps.add(stop_wp)
            self.stop_num += 1
            self.get_logger().info(f'Skip PathFollower stop: wp={stop_wp}, 'f'next_stop_wp={int(self.stop_xy[self.stop_num, 7])}')
        else:
            self.get_logger().warning(f'Skip request ignored: requested_wp={stop_wp}, 'f'current_wp={current_stop_wp}') 
        
    def get_path(self, msg):
        #self.get_logger().info('Received path with %d waypoints' % len(msg.poses))
        path_x=[];path_y=[];path_z=[];  
        for pose in msg.poses:
            x = pose.pose.position.x
            y = pose.pose.position.y
            z = pose.pose.position.z
            path_x = np.append(path_x,x)
            path_y = np.append(path_y,y)
            path_z = np.append(path_z,z)
        
        self.path_plan = np.vstack((path_x, path_y, path_z))
        
    def goal_pose_callback(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z
        qz = msg.pose.orientation.z
        qw = msg.pose.orientation.w
        
        xyz = np.vstack((x,y,z))
        
        self.get_logger().info(f"Received goal: x={x:.3f}, y={y:.3f}")    
    
    # stop_sign_status トピックのコールバック
    def stop_sign_callback(self, msg):
        # 現在の状態が "Stop" になったら stop_flag を True にする
        self.previous_status = msg.data   
    
    # human_status トピックのコールバック
    def human_callback(self, msg):
        # 現在の状態が "Stop" になったら stop_flag を True にする
        self.human_status = msg.data       
   
    def get_waypoint_number(self, msg):
        #get waypoint number
        self.waypoint_number = msg.data

    def roadside_callback(self, msg):
        self.roadside_detected = msg.detected
        self.boundary_distance = msg.boundary_distance
        self.boundary_angle = msg.boundary_angle

    def roadside_follow_detected_callback(self, msg):
        self.roadside_follow_detected = msg.data
        self.roadside_follow_time = self.get_clock().now()

    def roadside_follow_angle_callback(self, msg):
        self.roadside_follow_rad = msg.data
    
    def stopline_callback(self, msg):
        self.stop_line = msg.data
        
    def robot_ctrl(self):
        #self.get_logger().info('0.05秒ごとに車両制御を実行')
        
        path = self.path_plan;
        position_x=self.position_x; position_y=self.position_y; 
        theta_x=self.theta_x; theta_y=self.theta_y; theta_z=self.theta_z;
        #set target_rad
        path_x_diff = path[0,:] - position_x
        path_y_diff = path[1,:] - position_y
        path_diff = np.sqrt(path_x_diff**2 + path_y_diff**2)
        path_diff_target_dist = np.abs(path_diff - self.target_dist)
        path_target_ind_sort = np.argsort(path_diff_target_dist)[:4] #check 4point
        target_ind = np.max(path_target_ind_sort)
        target_point = path[:,target_ind]
        reverse_theta_z = (theta_z + 180) % 360
        relative_point_x = target_point[0] - position_x
        relative_point_y = target_point[1] - position_y
        relative_point = np.vstack((relative_point_x, relative_point_y, target_point[2]))
        relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -theta_z)
        #relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -reverse_theta_z)
        target_rad = math.atan2(relative_point_rot[1], relative_point_rot[0])
        target_theta = (target_rad) * (180 / math.pi)

        #print("theta_z[deg]:",theta_z)

        ################### Waypoint Direction ###########################
        target_wp_direction = path[:,-1]
        relative_wp_x = target_wp_direction[0] - position_x
        relative_wp_y = target_wp_direction[1] - position_y
        relative_wp = np.vstack((relative_wp_x, relative_wp_y, target_wp_direction[2]))
        relative_wp_rot, t_wp_rot_matrix = rotation_xyz(relative_wp, theta_x, theta_y, -theta_z)
        #relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -reverse_theta_z)
        target_wp_rad = math.atan2(relative_wp_rot[1], relative_wp_rot[0])
        target_wp_theta = (target_wp_rad) * (180 / math.pi)
        ##################################################################
        
        ################### Straight Waypoint ############################
        if (69 <= self.waypoint_number <= 70) or (75 <= self.waypoint_number <= 77) or (143 <= self.waypoint_number <= 148) or (198 <= self.waypoint_number <= 200) or (353 <= self.waypoint_number <= 354) or (358 <= self.waypoint_number <= 361) or (265 <= self.waypoint_number <= 279) or (999 <= self.waypoint_number <= 999):# or 0 <= self.waypoint_number <= 5:
            target_waypoint = path[:,-1]
            relative_point_x = target_waypoint[0] - position_x
            relative_point_y = target_waypoint[1] - position_y
            relative_point = np.vstack((relative_point_x, relative_point_y, target_waypoint[2]))
            relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -theta_z)
            #relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -reverse_theta_z)
            target_rad = math.atan2(relative_point_rot[1], relative_point_rot[0])
            target_theta = (target_rad) * (180 / math.pi)
        ##################################################################
        
        
        #set speed
        
        speed_set = 0.90#55 AutoNav 1.10
        speed = speed_set

        # down speed for stop waypoint
        if (68 <= self.waypoint_number <= 68) or (self.waypoint_number == 74) or (self.waypoint_number == 92) or (self.waypoint_number == 97) or (self.waypoint_number == 128) or (self.waypoint_number == 143) or (self.waypoint_number == 144) or (self.waypoint_number == 198) or (234 <= self.waypoint_number <= 235) or (self.waypoint_number == 305) or (self.waypoint_number == 354) or (358 <= self.waypoint_number <= 358) or (self.waypoint_number == 378) or (self.waypoint_number == 412) or (self.waypoint_number == 417) or (433 <=self.waypoint_number <= 434) or (self.waypoint_number == 440) or (self.waypoint_number == 458):
            speed = 0.20
        # up speed for crossing waypoint
        elif (145 <= self.waypoint_number <= 185) or (241 <= self.waypoint_number <= 279) or (320 <= self.waypoint_number <= 353) or (359 <= self.waypoint_number <= 362):
            speed = 0.70

        #############################################################
        # Roadside Tracking (Camera)
        #############################################################
        '''
        safe_dist = self.safe_dist       # この距離より近付いたら回避開始
        recover_dist = self.recover_dist # この距離まで戻したい
        approaching = self.boundary_angle < -10*np.pi/180
        if self.roadside_detected:
            if self.boundary_distance < safe_dist or approaching:
                # 境界まで近すぎる
                error = recover_dist - self.boundary_distance
                print("--- Roadside --- Befor target_theta[deg]:",target_theta)
                target_rad = 1.0 * error
                target_theta = (target_rad) * (180 / math.pi)
                print("--- Roadside --- After target_theta[deg]:",target_theta)
        '''
        
        #points = self.obs_points
        points = np.concatenate([self.obs_points, self.low_step_obs_points], axis=1)
        obs_theta = np.arctan2(points[1,:],points[0,:]) * 180/math.pi #arctan2(y,x)
        obs_dist = np.sqrt(points[0,:]**2 + points[1,:]**2)
        
        r_obs = (-120<obs_theta) * (obs_theta< -60) * (obs_dist<0.9)
        l_obs = (  60<obs_theta) * (obs_theta< 120) * (obs_dist<0.9)
        c_obs = ( -60<obs_theta) * (obs_theta<  60) * (obs_dist<1.2) #1.2
        c_obs_near = ( -50<obs_theta) * (obs_theta<  50) * (obs_dist<0.5)
        c_obs_back = ( -50<obs_theta) * (obs_theta<  50) * (obs_dist<0.4)

        
        if np.any(r_obs) and np.any(l_obs) and ~np.any(c_obs) :
            speed = 0.35
            #target_theta = 0
            #target_rad = target_theta/180*math.pi
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #self.get_logger().info('||||||||||| center |||||||||||||||||')
        elif np.any(r_obs) and ~np.any(c_obs) :
            speed = 0.15 # autonav
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #if target_theta < 0:
            #    target_theta = 0.0#lim_steer
            #    target_rad = target_theta/180*math.pi
            #self.get_logger().info('lllllllllll go left lllllllllllllllll')
        elif np.any(l_obs) and ~np.any(c_obs) :
            speed = 0.15 # autonav
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #if 0 < target_theta:
            #    target_theta = 0.0#-lim_steer
            #    target_rad = target_theta/180*math.pi
            #self.get_logger().info('rrrrrrrrrr go right rrrrrrrrrrrrrrrrr')
        elif np.any(r_obs) and ~np.any(l_obs) and np.any(c_obs_near) :
            speed = 0.0
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #if abs(target_theta) < 3: #250530 off
            #    speed = -0.10         #250530 off
            #    #target_theta = lim_steer
            #    #target_rad = lim_steer/180*math.pi
            #self.get_logger().info('ccccccccccccccccc c_obs_near lllllllllllllll')
        elif ~np.any(r_obs) and np.any(l_obs) and np.any(c_obs_near) :
            speed = 0.0
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #if abs(target_theta) < 3: #250530 off
            #    speed = -0.10          #250530 off
                #target_theta = -lim_steer
                #target_rad = -lim_steer/180*math.pi
            #self.get_logger().info('ccccccccccccccccc c_obs_near rrrrrrrrrrrrrrr')
        #elif np.any(c_obs_near) :
        #    speed = -0.10
        #    target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
        #    #self.get_logger().info('ccccccccccccccccc c_obs_near ccccccccccccccc')
        elif np.any(c_obs) :
            speed = 0.20 # autonav 0.30
            target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
            #self.get_logger().info('dddddddddd speed down ddddddddddd')
        
        '''
        if self.rh_obs and ~self.lh_obs:
            speed = 0.15
            target_rad = lim_steer/180*math.pi
        elif ~self.rh_obs and self.lh_obs:
            speed = 0.15
            target_rad = -lim_steer/180*math.pi
        '''
        
        #-----------------------emergency avoid-----------------
        path_target_rad = target_rad
        r_near_obs = self.r_near_obs
        l_near_obs = self.l_near_obs
        c_near_obs = self.c_near_obs
        back_near_obs = self.back_near_obs
        cf_near = 0.5
        
        if np.any(r_near_obs) or np.any(l_near_obs) or np.any(c_near_obs):
            self.emergency_flag = 1
        else:
            self.emergency_flag = 0
        
        if self.emergency_flag == 1:
            self.add_emergency_dist = 0.1 #[m]
        elif self.emergency_flag == 0:
            self.add_emergency_dist = 0.0 #[m]

        if np.any(r_near_obs) and np.any(l_near_obs) and ~np.any(c_near_obs):
            speed = 0.1
            target_theta = (target_rad) * (180 / math.pi)
            print("--- Center --- Befor target_theta[deg]:",target_theta)
            l_near_obs_close = min(l_near_obs[1,:]) # y0 lh min
            r_near_obs_close = max(r_near_obs[1,:]) # y0 rh min
            cy_near = cf_near
            cx_near = (l_near_obs_close + r_near_obs_close) / 2
            target_rad = math.atan2(cx_near, cy_near)
            #c_point = (cx, cy)
            target_theta = (target_rad) * (180 / math.pi)
            print("--- Center --- After target_theta[deg]:",target_theta)
            angle_diff = math.atan2(math.sin(target_rad - target_wp_rad), math.cos(target_rad - target_wp_rad))
            # 角度差が90°以上なら経路方向に従う
            if abs(angle_diff) >= math.pi / 2:
                target_rad, target_theta = self.set_target_rad(path, position_x, position_y, self.target_dist_near, theta_x, theta_y, theta_z)
        elif np.any(r_near_obs) and np.any(l_near_obs) and np.any(c_near_obs) and ~np.any(back_near_obs):
            speed = -0.1
            #target_rad = 0.0
            #target_theta = (target_rad) * (180 / math.pi)
            self.emergency_turn_active = False
            self.get_logger().info('||||||||||| back |||||||||||||||||')
        elif np.any(r_near_obs) and np.any(l_near_obs) and np.any(c_near_obs) and np.any(back_near_obs):
            speed = 0.0
            self.get_logger().info('||||||||||| stay and turn |||||||||||||||||')
        elif np.any(r_near_obs) and ~np.any(l_near_obs):
            #speed = 0.0 # autonav
            '''
            if not self.emergency_turn_active:
                if path_target_rad > 0.0:
                    target_theta = self.emergency_angle
                elif path_target_rad < 0.0:
                    target_theta = -self.emergency_angle
                else:
                    target_theta = self.emergency_angle
                self.emergency_turn_rad = (target_theta) * (math.pi / 180)
                self.emergency_turn_active = True
            
            target_rad = self.emergency_turn_rad
            target_theta = (target_rad) * (180 / math.pi)
            '''
            target_theta = (target_rad) * (180 / math.pi)
            print("!!!RH!!!! Befor target_theta[deg]:",target_theta)
            r_near_obs_close = max(r_near_obs[1,:]) # y0 rh min
            r_near_dist = 0.65 # 0.65
            cy_near = cf_near
            cx_near = r_near_obs_close + r_near_dist
            target_rad = math.atan2(cx_near, cy_near)
            #self.publish_wall_target(cy_near, cx_near, 'rh')
            target_theta = (target_rad) * (180 / math.pi)
            print("!!!RH!!!! After target_theta[deg]:",target_theta)
            self.get_logger().info('||||||||||| turn left |||||||||||||||||')
            #self.get_logger().info('||||||||||| turn right obstacle |||||||||||||||||')
        elif np.any(l_near_obs) and ~np.any(r_near_obs):
            #speed = 0.0 # autonav
            '''
            if not self.emergency_turn_active:
                if path_target_rad > 0.0:
                    target_theta = self.emergency_angle
                elif path_target_rad < 0.0:
                    target_theta = -self.emergency_angle
                else:
                    target_theta = -self.emergency_angle
                self.emergency_turn_rad = (target_theta) * (math.pi / 180)
                self.emergency_turn_active = True
            
            target_rad = self.emergency_turn_rad
            target_theta = (target_rad) * (180 / math.pi)
            '''
            target_theta = (target_rad) * (180 / math.pi)
            print("!!!LH!!!! Befor target_theta[deg]:",target_theta)
            l_near_obs_close = min(l_near_obs[1,:]) # y0 lh min
            l_near_dist = -0.65 # 0.65
            cy_near = cf_near
            cx_near = l_near_obs_close + l_near_dist
            target_rad = math.atan2(cx_near, cy_near)
            #self.publish_wall_target(cy_near, cx_near, 'lh')
            target_theta = (target_rad) * (180 / math.pi)
            self.get_logger().info('||||||||||| turn right |||||||||||||||||')
            #self.get_logger().info('||||||||||| turn left obstacle |||||||||||||||||')
        else:
            self.get_logger().info('||||||||||| emergency cleared |||||||||||||||||')
        #-------------------------------------------------------
        
        
        rh_obs = self.rh_obs
        lh_obs = self.lh_obs
        ch_obs = self.ch_obs
        c_jam_obs = self.c_jam_obs
        #c_obs_near = ( -50<obs_theta) * (obs_theta<  50) * (obs_dist<0.5)
        #c_obs_back = ( -50<obs_theta) * (obs_theta<  50) * (obs_dist<0.4)
        cf = 1.15        

        #-----------------------jam turn process-----------------
        now = self.get_clock().now()

        #----------------------- 258～279：旋回処理 -----------------
        if (258 <= self.waypoint_number <= 279):
            if np.any(c_jam_obs):
                # 旋回開始判定
                if not self.jam_active and not self.jam_rotation_initialized:
                    none_elapsed = (now - self.none_jam_timer).nanoseconds / 1e9

                    if none_elapsed > 1.0:
                        self.jam_active = True
                        self.jam_timer = now
                        self.jam_last_print = -1
                        self.target_yaw = (theta_z + target_wp_theta + 180.0) % 360.0 - 180.0
                        self.jam_rotation_active = True
                        self.jam_rotation_initialized = True
                        print(f"JAM detected: Start rotation. Target yaw: {self.target_yaw:.1f}")
                # 旋回中
                if self.jam_rotation_active:
                    yaw_error = self.target_yaw - self.ref_theta_z
                    if yaw_error > 180:
                        yaw_error -= 360
                    elif yaw_error < -180:
                        yaw_error += 360
                    yaw_error_rad = math.radians(yaw_error)
                    yaw_error_rad_pd = self.yaw_sensim0(yaw_error_rad)
                    twist_msg = geometry_msgs.Twist()
                    if abs(yaw_error) > 10:
                        twist_msg.linear.x = 0.0
                        twist_msg.angular.z = yaw_error_rad_pd
                        self.cmd_vel_publisher.publish(twist_msg)
                        return
                    else:
                        # 旋回完了
                        self.last_speed = 0.0
                        twist_msg.linear.x = 0.0
                        twist_msg.angular.z = 0.0
                        self.cmd_vel_publisher.publish(twist_msg)
                        self.jam_rotation_active = False
                        self.jam_timer = now
                        print("JAM rotation completed.")
                        return
            else:
                # jam条件がなくなった場合は旋回処理を解除
                self.jam_active = False
                self.jam_rotation_active = False
                self.jam_rotation_initialized = False
                self.none_jam_timer = now
        else:
            self.jam_rotation_active = False
            self.jam_rotation_initialized = False
        #-----------------------jam process-----------------
        #now = self.get_clock().now()
        if np.any(c_jam_obs):
            if (
                (999 <= self.waypoint_number <= 999) # debug
                or (67 <= self.waypoint_number <= 68)      # 68
                or (73 <= self.waypoint_number <= 74)   # 74
                #or (92 <= self.waypoint_number <= 92)   # 92
                #or (97 <= self.waypoint_number <= 97)   # 97
                #or (127 <= self.waypoint_number <= 128) # 128 GPS stop
                or (141 <= self.waypoint_number <= 143) # 143, 144
                #or (197 <= self.waypoint_number <= 198) # 198
                or (258 <= self.waypoint_number <= 279) # rosokutai
                #or (304 <= self.waypoint_number <= 305) # 305 GPS stop
                or (353 <= self.waypoint_number <= 354) # 354, 358
                #or (377 <= self.waypoint_number <= 378) # 378
                #or (411 <= self.waypoint_number <= 412) # 412
                #or (416 <= self.waypoint_number <= 417) # 417
                #or (433 <= self.waypoint_number <= 434) # 434
                #or (439 <= self.waypoint_number <= 440) # 440
            ):
                # jam条件 active でないこと none_jam_timer から 5s 経っていること）
                if not self.jam_active:
                    none_elapsed = (now - self.none_jam_timer).nanoseconds / 1e9
                    print(f"none jam timer :{none_elapsed}")

                    elapsed_time = 2.0
                    if (999 <= self.waypoint_number <= 999) or (67 <= self.waypoint_number <= 68) or (258 <= self.waypoint_number <= 279): # 区間1 67-68,  区間2 258-279
                        elapsed_time = 2.0
                    if none_elapsed > elapsed_time:
                        self.jam_active = True
                        self.jam_timer = now
                        self.jam_last_print = -1
                        print("Front obstacle detected. Timer started.")
                        print(f"none jam timer :{none_elapsed}")

                if self.jam_active:
                    elapsed = (now - self.jam_timer).nanoseconds / 1e9  # 秒（float）

                    #just showing passed time per sec
                    sec = int(elapsed)
                    if sec != self.jam_last_print:
                        self.jam_last_print = sec
                        print(f"time: {sec} sec")

                    # stop before 20 sec passed
                    jam_time = 60.0
                    if (999 <= self.waypoint_number <= 999) or (67 <= self.waypoint_number <= 68) or (258 <= self.waypoint_number <= 279): # 区間1 67-68,  区間2 258-279
                        jam_time = 10.0
                    if elapsed <= jam_time:
                        speed = 0.0
                        target_rad = 0.0
                        self.last_speed = 0.0
                        self.cmd_vel_publisher.publish(geometry_msgs.Twist())
                        return
                    else: #20 sec passed 
                        self.jam_active = False
                        self.none_jam_timer = now
                        print("ch obs persistence exceeded 20 sec -> FORCING EXIT FROM JAM PROCESS!!")
        else:
            # ch_obs is none   reset 
            if self.jam_active:
                print("Front obstacle cleared. Timer reset.")
                self.none_jam_timer = now
            self.jam_active = False

        #---------------------------        
    

        roadside_follow_ok = False

        if self.roadside_follow_detected and self.roadside_follow_time is not None:
            age = (self.get_clock().now() - self.roadside_follow_time).nanoseconds / 1e9 
            if age < 0.5:
                roadside_follow_ok = True

        if ~np.any(ch_obs) :
            #--------------路側帯追従（反射強度ベース）----------
            if (
                (999 <= self.waypoint_number <= 999)
                and roadside_follow_ok
                and abs(self.roadside_follow_rad * 180 / math.pi - target_theta) < 70.0
            ):
                speed = 0.25
                print("### Roadside ### Before target_theta[deg]:", target_theta)
                target_rad = self.roadside_follow_rad
                target_theta = (target_rad) * (180 / math.pi)
                print("### Roadside ### After target_theta[deg]:", target_theta)

            elif np.any(lh_obs) and np.any(rh_obs) :  #真ん中　
                target_theta = (target_rad) * (180 / math.pi)
                print("--- Center --- Befor target_theta[deg]:",target_theta)
                speed = 0.25
                lh_obs_close = min(lh_obs[1,:]) # y0 lh min
                rh_obs_close = max(rh_obs[1,:]) # y0 rh min
                cy = cf
                cx = (lh_obs_close + rh_obs_close) / 2
                #c_point = (cx, cy)
                target_rad = math.atan2(cx, cf)
                target_theta = (target_rad) * (180 / math.pi)
                print("--- Center --- After target_theta[deg]:",target_theta)
                            
            #or ((0 <= self.waypoint_number <= 3) and (0 - self.angle_diff <= theta_z <= 0 + self.angle_diff)) \
            #((25 <= self.waypoint_number <= 28) and (-60 - self.angle_diff <= theta_z <= -60 + self.angle_diff)) \
            elif ~np.any(lh_obs) and np.any(rh_obs):   #右寄り　
                if (
                    (116 <= self.waypoint_number <= 127 and (-30 <= theta_z <= 30))
                    or (130 <= self.waypoint_number <= 143 and (-30 <= theta_z <= 30))
                ): 
                    #(25 <= self.waypoint_number <= 38 and (-30 <= theta_z <= 30))
                    #or (290 <= self.waypoint_number <= 304 and (-30 <= theta_z <= 30))
                    #or (311 <= self.waypoint_number <= 314 and (-30 <= theta_z <= 30))
                    #or (321 <= self.waypoint_number <= 354 and (60 <= theta_z <= 120))
                    speed = 0.65
                    if self.waypoint_number == 143:
                        speed = 0.20
                    target_theta = (target_rad) * (180 / math.pi)
                    print("!!!RH!!!! Befor target_theta[deg]:",target_theta)
                    rh_obs_close = max(rh_obs[1,:]) # y0 rh min
                    rh_dist = 0.65 # 0.65
                    if (
                        ((290 <= self.waypoint_number <= 304) and (-30 <= theta_z <= 30)) 
                        or ((311 <= self.waypoint_number <= 314) and (-30 <= theta_z <= 30))
                    ):
                        rh_dist = 1.00
                    cy = cf
                    cx = rh_obs_close + rh_dist
                    target_rad = math.atan2(cx, cf)
                    self.publish_wall_target(cf, cx, 'rh')
                    target_theta = (target_rad) * (180 / math.pi)
                    print("!!!RH!!!! After target_theta[deg]:",target_theta)
                    
            elif np.any(lh_obs) and (50 <= self.waypoint_number <= 57 and (-120 <= theta_z <= -60)):
                speed = 0.45
                target_theta = (target_rad) * (180 / math.pi)
                print("!!!LH!!!! Befor target_theta[deg]:",target_theta)
                lh_obs_close = min(lh_obs[1,:]) # y0 lh min
                lh_dist = -0.65 # 0.65
                if (54 <= self.waypoint_number <=55):
                    lh_dist = -0.65 # 0.65
                    print("!!!!!!!!!!!!kabezoidekiteruyo!!!!!!!!!!!!")
                cy = cf
                cx = lh_obs_close + lh_dist
                target_rad = math.atan2(cx, cf)
                self.publish_wall_target(cf, cx, 'lh')
                target_theta = (target_rad) * (180 / math.pi)
                print("!!!LH!!!! After target_theta[deg]:",target_theta)
            elif np.any(lh_obs) and ~np.any(rh_obs):  #左寄り 11 <= self.waypoint_number <= 12 \ 
                if (
                    (364 <= self.waypoint_number <= 377 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    or (384 <= self.waypoint_number <= 395 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                ):   
                    #(152 <= self.waypoint_number <= 183 and (-120 <= theta_z <= -60))
                    #or (188 <= self.waypoint_number <= 195 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    #or (203 <= self.waypoint_number <= 240 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    #or (364 <= self.waypoint_number <= 377 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    #or (384 <= self.waypoint_number <= 395 and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    speed = 0.65
                    target_theta = (target_rad) * (180 / math.pi)
                    print("!!!LH!!!! Befor target_theta[deg]:",target_theta)
                    lh_obs_close = min(lh_obs[1,:]) # y0 lh min
                    lh_dist = -0.65 # 0.65
                    if (
                        ((188 <= self.waypoint_number <= 195) and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180))) 
                        or ((203 <= self.waypoint_number <= 240) and ((-180 <= theta_z <= -150) or (150 <= theta_z <= 180)))
                    ):
                        lh_dist = -1.00
                    cy = cf
                    cx = lh_obs_close + lh_dist
                    target_rad = math.atan2(cx, cf)
                    self.publish_wall_target(cf, cx, 'lh')
                    target_theta = (target_rad) * (180 / math.pi)
                    print("!!!LH!!!! After target_theta[deg]:",target_theta)
            
            #elif ~np.any(rh_obs) and ~np.any(lh_obs):
            #    speed = 0.25
                           
        lim_steer = 20
        #lim_steer = 30 24/11/29 ok
        #if abs(target_theta) < 10 and 0.0 < speed and speed < 0.5:
        #if abs(target_theta) < 10:
        #    if 0.0 < speed:
        #        if speed < 0.5:
        #            speed = 0.5 # autonav 0.8
        #elif target_theta  < -lim_steer:
        if target_theta  < -lim_steer:
            speed = 0.10
            target_rad = -lim_steer/180*math.pi
            #print("over write1")
        elif lim_steer < target_theta:
            speed = 0.10
            target_rad = lim_steer/180*math.pi
            #print("over write1")
        #if abs(target_theta)  > 90:
        #    speed = -0.10
        #if np.any(c_obs_back) :
        #    speed = 0.00     
        
        #if (999 <= self.waypoint_number <= 999):    for rosokutai 
        #    speed = 0.3

        #elif abs(target_theta)  > 90:
        #    speed = 0.2
        #else:
        #    speed = 0.2
        #self.get_logger().info('speed = %f' % (speed))
        if (258 <= self.waypoint_number <= 279):
                speed = speed * 1.5
        target_theta = target_theta +90     ######/180*math.pi
        target_rad_pd = self.sensim0(target_rad)
        #target_rad_pd = target_rad
        last_speed = self.last_speed
        acc = self.max_acc * 0.05
        dec = self.max_dec * 0.05

        if speed > last_speed:
            last_speed = min(last_speed + acc, speed)
        else:
            last_speed = max(last_speed - dec, speed)
        
        self.last_speed = last_speed

        # safety limit (last speed override before publish)
        stop_pts = self.pcd_serch(points, *self.safety_stop_range)
        slow_pts = self.pcd_serch(points, *self.safety_slow_range)
        if stop_pts.shape[1] >= self.safety_min_points:
            last_speed = 0.0
            print(f"### Safety ### STOP {stop_pts.shape[1]} pts")
        elif slow_pts.shape[1] >= self.safety_min_points:
            last_speed = min(last_speed, self.safety_slow_speed)
            print(f"### Safety ### SLOW {slow_pts.shape[1]} pts")
        self.last_speed = last_speed

        # stuck recovery: 3 s stopped -> back 0.2 m
        now_s = self.get_clock().now().nanoseconds / 1e9
        pos = np.array([self.position_x, self.position_y])
        if self.back_time is not None:
            if np.linalg.norm(pos - self.back_pos) < 0.10 and now_s - self.back_time < 3.0:
                last_speed = -0.05
                target_rad_pd = 0.0
            else:
                self.back_time = None
                self.stop_time = None
                last_speed = 0.0
        elif stop_pts.shape[1] >= self.safety_min_points and self.stop_flag == 0:
            if self.stop_time is None:
                self.stop_time = now_s
            elif now_s - self.stop_time > 3.0:
                self.back_time = now_s
                self.back_pos = pos
                self.stuck_count += 1
                self.stuck_pos = pos
        else:
            self.stop_time = None
        self.last_speed = last_speed

        if self.stuck_pos is not None and np.linalg.norm(pos - self.stuck_pos) > 3.0:
            self.stuck_count = 0
            self.stuck_pos = None
        self.stuck_level_pub.publish(Int32(data=self.stuck_count // self.stuck_per_level))
        #make msg
        twist_msg = geometry_msgs.Twist()
        #check stop flag
        if self.stop_flag == 0:
            #twist_msg.linear.x = speed #0.3  # 前進速度 (m/s)
            twist_msg.linear.x = last_speed #0.3  # 前進速度 (m/s)
            twist_msg.angular.z = target_rad_pd  # 角速度 (rad/s)
            #twist_msg.linear.x = -speed #0.3  # 前進速度 (m/s)
            #twist_msg.angular.z = -target_rad_pd # 角速度 (rad/s) back left to left
            print(f"speed ={last_speed}")
        elif self.rotation_flag == 1:
            yaw_error = self.target_yaw - self.ref_theta_z
            if yaw_error > 180:
                yaw_error -= 360
            elif yaw_error < -180:
                yaw_error += 360
            yaw_error_rad = math.radians(yaw_error)
            yaw_error_rad_pd = self.yaw_sensim0(yaw_error_rad)
            if abs(yaw_error) > 10: # [deg]
                twist_msg.linear.x = 0.0  # 前進速度 (m/s)
                twist_msg.angular.z = yaw_error_rad_pd  # 角速度 (rad/s)
                #if yaw_error > 0:
                #    twist_msg.linear.x = 0.0  # 前進速度 (m/s)
                #    twist_msg.angular.z = 0.3  # 角速度 (rad/s)
                #else:
                #    twist_msg.linear.x = 0.0  # 前進速度 (m/s)
                #    twist_msg.angular.z = -0.3  # 角速度 (rad/s)
            else:
                self.last_speed = 0.0
                twist_msg.linear.x = 0.0  # 前進速度 (m/s)
                twist_msg.angular.z = 0.0  # 角速度 (rad/s)
                self.rotation_flag = 0
        else:
            self.last_speed = 0.0
            twist_msg.linear.x = 0.0  # 前進速度 (m/s)
            twist_msg.angular.z = 0.0  # 角速度 (rad/s)
        
        self.cmd_vel_publisher.publish(twist_msg)
        #self.get_logger().info('Publishing cmd_vel: linear.x = %f, angular.z = %f : %f deg' % (twist_msg.linear.x, twist_msg.angular.z, math.degrees(twist_msg.angular.z)))

    def publish_stop_position(self, x, y):
        # ==========================================
        # PointStamped
        # ==========================================
        point_msg = PointStamped()

        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = "map"

        point_msg.point.x = x
        point_msg.point.y = y
        point_msg.point.z = 0.0

        #self.stop_global_pub.publish(point_msg)

        # ==========================================
        # Marker
        # ==========================================
        marker = Marker()
        marker.header.stamp = point_msg.header.stamp
        marker.header.frame_id = "odom"
        marker.ns = "stop_position"
        marker.id = self.stop_num
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.2
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.5
        marker.scale.y = 0.5
        marker.scale.z = 0.5
        marker.color.a = 0.9
        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.lifetime.sec = 0

        self.stop_marker_pub.publish(marker)    
    
    def publish_wall_zone(self):
        zones = np.array([[*self.rh_range, 1.0],   # RH: red
                          [*self.lh_range, 0.0]])  # LH: yellow
        ma = create_zone_markers(zones, self.obs_frame_id, Time(),
                                 ns='wall_zone', line_width=0.02, show_label=False)
        #self.marker_pub.publish(ma)
        wide_zones = np.array([[*self.rh_range_wide, 1.0],   # RH wide: red
                               [*self.lh_range_wide, 0.0]])  # LH wide: yellow
        ma_wide = create_zone_markers(wide_zones, self.obs_frame_id, Time(),
                                      ns='wall_zone_wide', line_width=0.01, show_label=False)
        ma.markers.extend(ma_wide.markers)
        self.marker_pub.publish(ma)

    def publish_wall_target(self, x, y, side):
        if not self.debug_marker:
            return
        rgb, mid = ((1.0, 0.0, 0.0), 0) if side == 'rh' else ((1.0, 1.0, 0.0), 1)
        ma = MarkerArray()
        ma.markers.append(create_target_marker(x, y, self.obs_frame_id, Time(),
                                               ns='wall_target', mid=mid, rgb=rgb))
        # 軌跡用：IDを毎回変えて点を残す
        self.trail_id += 1
        ma.markers.append(create_target_marker(x, y, self.obs_frame_id, Time(),
                                               ns='wall_target_trail', mid=self.trail_id, rgb=rgb, lifetime_sec=0.0))
        self.marker_pub.publish(ma)

    def set_target_rad(self, path, position_x, position_y, target_dist, theta_x, theta_y, theta_z):
        path_x_diff = path[0,:] - position_x
        path_y_diff = path[1,:] - position_y
        path_diff = np.sqrt(path_x_diff**2 + path_y_diff**2)
        path_diff_target_dist = np.abs(path_diff - target_dist)
        path_target_ind_sort = np.argsort(path_diff_target_dist)[:4] #check 4point
        target_ind = np.max(path_target_ind_sort)
        target_point = path[:,target_ind]
        relative_point_x = target_point[0] - position_x
        relative_point_y = target_point[1] - position_y
        relative_point = np.vstack((relative_point_x, relative_point_y, target_point[2]))
        relative_point_rot, t_point_rot_matrix = rotation_xyz(relative_point, theta_x, theta_y, -theta_z)
        target_rad = math.atan2(relative_point_rot[1], relative_point_rot[0])
        target_theta = (target_rad) * (180 / math.pi)
        return target_rad, target_theta
        
        
    def get_odom(self, msg):
        self.position_x = msg.pose.pose.position.x
        self.position_y = msg.pose.pose.position.y
        self.position_z = msg.pose.pose.position.z
        
        flio_q_x = msg.pose.pose.orientation.x
        flio_q_y = msg.pose.pose.orientation.y
        flio_q_z = msg.pose.pose.orientation.z
        flio_q_w = msg.pose.pose.orientation.w
        
        roll, pitch, yaw = quaternion_to_euler(flio_q_x, flio_q_y, flio_q_z, flio_q_w)
        
        self.theta_x = 0 #roll /math.pi*180
        self.theta_y = 0 #pitch /math.pi*180
        self.theta_z = yaw /math.pi*180
        
    def sensim0(self, steering):
        self.e_n = steering
        steering = (self.k_p * self.e_n + self.k_d*(self.e_n - self.e_n1))
        self.e_n1 = self.e_n
        return steering

    def yaw_sensim0(self, steering):
        if not self.start_rotation:
            self.yaw_e_n1 = steering
            self.start_rotation = True
        self.yaw_e_n = steering
        steering = (self.k_p * self.yaw_e_n + self.k_d*(self.yaw_e_n - self.yaw_e_n1))
        self.yaw_e_n1 = self.yaw_e_n
        return steering
    
    def get_odom_ref(self, msg):
        global navigation_status
        self.ref_position_x = msg.pose.pose.position.x
        self.ref_position_y = msg.pose.pose.position.y
        self.ref_position_z = msg.pose.pose.position.z
        
        flio_q_x = msg.pose.pose.orientation.x
        flio_q_y = msg.pose.pose.orientation.y
        flio_q_z = msg.pose.pose.orientation.z
        flio_q_w = msg.pose.pose.orientation.w
        
        roll, pitch, yaw = quaternion_to_euler(flio_q_x, flio_q_y, flio_q_z, flio_q_w)
        
        self.ref_theta_x = 0 #roll /math.pi*180
        self.ref_theta_y = 0 #pitch /math.pi*180
        self.ref_theta_z = yaw /math.pi*180
        
        if self.waypoint_number >= 437: # after siyakusyo oudanhodou2
            if self.stop_num <= 15:
                self.stop_num = 16
        elif self.waypoint_number >= 420: # after dourotan6
            if self.stop_num <= 14:
                self.stop_num = 15
        elif self.waypoint_number >= 414: # after dourotan5
            if self.stop_num <= 13:
                self.stop_num = 14
        elif self.waypoint_number >= 380: # after dourotan4
            if self.stop_num <= 12:
                self.stop_num = 13
        elif self.waypoint_number >= 362: # after singou2
            if self.stop_num <= 11:
                self.stop_num = 12
        elif self.waypoint_number >= 307: # after 90do dourotan2
            if self.stop_num <= 9:
                self.stop_num = 10
        elif self.waypoint_number >= 241: # after no stop ekimae
            if self.stop_num <= 8:
                self.stop_num = 9
        elif self.waypoint_number >= 202: # after 90do dourotan2
            if self.stop_num <= 7:
                self.stop_num = 8
        elif self.waypoint_number >= 154: # after singou1
            if self.stop_num <= 6:
                self.stop_num = 7
        elif self.waypoint_number >= 130: # after dourotan3
            if self.stop_num <= 4:
                self.stop_num = 5
        elif self.waypoint_number >= 100: # after dourotan2 
            if self.stop_num <= 3:
                self.stop_num = 4
        elif self.waypoint_number >= 93: # after dourotan1
            if self.stop_num <= 2:
                self.stop_num = 3
        elif self.waypoint_number >= 79: # after siyakusyo oudanhodou2
            if self.stop_num <= 1:
                self.stop_num = 2
        
        # odometry stop point set
        if ((self.stop_xy[self.stop_num,0] < self.ref_position_x) and (self.ref_position_x < self.stop_xy[self.stop_num,1]) and (self.stop_xy[self.stop_num,2] < self.ref_position_y) and (self.ref_position_y < self.stop_xy[self.stop_num,3]) ) or ((self.stop_xy[self.stop_num,0] < self.position_x) and (self.position_x < self.stop_xy[self.stop_num,1]) and (self.stop_xy[self.stop_num,2] < self.position_y) and (self.position_y < self.stop_xy[self.stop_num,3]) ):
            if self.stop_xy[self.stop_num,5] == 0:
                if self.stop_xy[self.stop_num,4] > 0:
                    stop_wp = int(self.stop_xy[self.stop_num, 7])
                    # マッチング側へスキップ通知
                    if stop_wp not in self.notified_stop_wps:
                        stop_wp_msg = std_msgs.Int32()
                        stop_wp_msg.data = stop_wp
                        self.skip_matching_stop_pub.publish(stop_wp_msg)
                        self.notified_stop_wps.add(stop_wp)
                    self.get_logger().info('####### stop flag on %f #######' % (self.stop_num))
                    self.stop_flag = 1;
                    navigation_status = "STOP"
                    self.publish_stop_position(self.ref_position_x, self.ref_position_y)
                    #print(self.stop_num)
                    if self.stop_xy[self.stop_num,6] != 0:
                        self.rotation_flag = 1
                        self.target_yaw = self.stop_xy[self.stop_num, 6]
                        self.get_logger().info('####### rotation on %f #######' % (self.target_yaw))
                else:
                    self.get_logger().info('####### through flag on %f #######' % (self.stop_num))
                self.stop_num = self.stop_num + 1;     
            else:
                if self.stop_line:
                    self.stop_flag = 1;
                    navigation_status = "STOP"
                    self.stop_num = self.stop_num + 1;     

    def pointcloud2_to_array(self, cloud_msg):
        # Extract point cloud data
        points = np.frombuffer(cloud_msg.data, dtype=np.uint8).reshape(-1, cloud_msg.point_step)
        x = np.frombuffer(points[:, 0:4].tobytes(), dtype=np.float32)
        y = np.frombuffer(points[:, 4:8].tobytes(), dtype=np.float32)
        z = np.frombuffer(points[:, 8:12].tobytes(), dtype=np.float32)
        intensity = np.frombuffer(points[:, 12:16].tobytes(), dtype=np.float32)

        # Combine into a 4xN matrix
        point_cloud_matrix = np.vstack((x, y, z, intensity))
        
        return point_cloud_matrix
        
    def obs_steer(self, msg):

        self.obs_frame_id = msg.header.frame_id
        #print stamp message
        t_stamp = msg.header.stamp
        #print(f"t_stamp ={t_stamp}")
        self.t_stamp = t_stamp
        
        #get pcd data
        points = self.pointcloud2_to_array(msg)
        #print(f"points ={points.shape}")
        
        #map_obs
        self.obs_points = points

        # 緊急回避用範囲
        r_near_range = (self.r_near_range[0], self.r_near_range[1] + self.add_emergency_dist, self.r_near_range[2], self.r_near_range[3])
        l_near_range = (self.l_near_range[0], self.l_near_range[1] + self.add_emergency_dist, self.l_near_range[2], self.l_near_range[3])
        #r_near_range = self.r_near_range
        #l_near_range = self.l_near_range
        c_near_range = (self.c_near_range[0], self.c_near_range[1] + self.add_emergency_dist, self.c_near_range[2], self.c_near_range[3])
        back_near_range = self.back_near_range
        r_near_obs = self.pcd_serch(points, *r_near_range)
        l_near_obs = self.pcd_serch(points, *l_near_range)
        c_near_obs = self.pcd_serch(points, *c_near_range)
        back_near_obs = self.pcd_serch(points, *back_near_range)

        # 例外：壁から離して走る区間は横方向の認識範囲を広げる
        rh_range = self.rh_range
        lh_range = self.lh_range
        #rh 290-304 311-314  -30< <30
        #lh 188-195 203-240  -180< <-150 and 150< < 180
        if (188 <= self.waypoint_number <= 320):
            rh_range = self.rh_range_wide
            lh_range = self.lh_range_wide

        rh_obs = self.pcd_serch(points, *rh_range)
        if len(rh_obs[0,:]) > 10:
            self.rh_obs = 1
        else:
            self.rh_obs = 0
        lh_obs = self.pcd_serch(points, *lh_range)
        if len(lh_obs[0,:]) > 10:
            self.lh_obs = 1
        else:
            self.lh_obs = 0
        
        ch_obs = self.pcd_serch(points, 1.0,1.3,-0.4,0.4)

        c_jam_obs = self.pcd_serch(points, 0.0,2.0,-0.6,0.6,1.0,1.7) #1.0,1.3,-0.4,0.4 #1.0,2.0,-0.8,0.8
        if (67 <= self.waypoint_number <= 68) or (258 <= self.waypoint_number <= 279) or (999 <= self.waypoint_number <= 999):
            c_jam_obs = self.pcd_serch(points, 0.0,1.0,-0.6,0.6,1.0,1.7) # for rosokutai
             # jam: DBSCANで小さいクラスタを除去
            if c_jam_obs.shape[1] > 0:
                labels = DBSCAN(eps=0.3, min_samples=3).fit_predict(c_jam_obs[0:2, :].T)
                ids, counts = np.unique(labels[labels >= 0], return_counts=True)
                keep = ids[counts >= self.jam_min_points]
                c_jam_obs = c_jam_obs[:, np.isin(labels, keep)]        
                
        self.r_near_obs = r_near_obs
        self.l_near_obs = l_near_obs
        self.c_near_obs = c_near_obs
        self.back_near_obs = back_near_obs

        self.rh_obs = rh_obs
        self.lh_obs = lh_obs
        self.ch_obs = ch_obs
        self.c_jam_obs = c_jam_obs
        
        #global test obs rviz2 kesu
        jam_rot, jam_rot_matrix = rotation_xyz(c_jam_obs[0:3, :], self.theta_x, self.theta_y, self.theta_z)
        jam_x_grobal = jam_rot[0,:] + self.position_x
        jam_y_grobal = jam_rot[1,:] + self.position_y
        jam_global = np.vstack((jam_x_grobal, jam_y_grobal, c_jam_obs[2,:], c_jam_obs[3,:]), dtype=np.float32)
        obs_jam_msg = point_cloud_intensity_msg(jam_global.T, t_stamp, 'odom')
        obs_test_msg = point_cloud_intensity_msg(ch_obs.T, t_stamp, 'odom')
        self.pcd_test_publisher.publish(obs_test_msg) 
        self.pcd_jam_publisher.publish(obs_jam_msg)
        if self.debug_marker:
            self.publish_wall_zone()
    
    def low_obs_steer(self, msg):
        
        #print stamp message
        #t_stamp = msg.header.stamp
        #print(f"t_stamp ={t_stamp}")
        #self.t_stamp = t_stamp
        
        #get pcd data
        points = self.pointcloud2_to_array(msg)
        #print(f"points ={points.shape}")
        
        #map_obs
        if (
            (self.waypoint_number == 45)
            or (self.waypoint_number == 137)
            or (self.waypoint_number == 177)
            or (62 <= self.waypoint_number <= 67)
            or (43 <= self.waypoint_number <= 49)
            or (162 <= self.waypoint_number <= 167)
            or (195 <= self.waypoint_number <= 198)
            or (227 <= self.waypoint_number <= 232)
        ): # nakaniwa 14~20
            self.low_step_obs_points = points
            #self.get_logger().info(f"#######Add Low Step#######: {self.low_step_obs_points}")
        else:
            self.low_step_obs_points = np.array([[],[],[],[]])
            #self.get_logger().info(f"#######No Low Step#######: {self.low_step_obs_points}")

    # pcd_serch を z も考慮する形で置換（点群抽出用ユーティリティ）
    def pcd_serch(self, pointcloud, x_min, x_max, y_min, y_max, z_min=None, z_max=None):
        """
        pointcloud: 4 x N array (x,y,z,intensity)
        returns: filtered 4 x M array
        """
        mask = ((pointcloud[0, :] >= x_min) & (pointcloud[0, :] <= x_max) &
                (pointcloud[1, :] >= y_min) & (pointcloud[1, :] <= y_max))
        if z_min is not None and z_max is not None:
            mask = mask & ((pointcloud[2, :] >= z_min) & (pointcloud[2, :] <= z_max))
        return pointcloud[:, mask]

def rotation_xyz(pointcloud, theta_x, theta_y, theta_z):
    theta_x = math.radians(theta_x)
    theta_y = math.radians(theta_y)
    theta_z = math.radians(theta_z)
    rot_x = np.array([[ 1,                 0,                  0],
                      [ 0, math.cos(theta_x), -math.sin(theta_x)],
                      [ 0, math.sin(theta_x),  math.cos(theta_x)]])
    
    rot_y = np.array([[ math.cos(theta_y), 0,  math.sin(theta_y)],
                      [                 0, 1,                  0],
                      [-math.sin(theta_y), 0, math.cos(theta_y)]])
    
    rot_z = np.array([[ math.cos(theta_z), -math.sin(theta_z), 0],
                      [ math.sin(theta_z),  math.cos(theta_z), 0],
                      [                 0,                  0, 1]])
    rot_matrix = rot_z.dot(rot_y.dot(rot_x))
    #print(f"rot_matrix ={rot_matrix}")
    #print(f"pointcloud ={pointcloud.shape}")
    rot_pointcloud = rot_matrix.dot(pointcloud)
    return rot_pointcloud, rot_matrix
    
def quaternion_to_euler(x, y, z, w):
    # クォータニオンから回転行列を計算
    rot_matrix = np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x**2 + z**2), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x**2 + y**2)]
    ])

    # 回転行列からオイラー角を抽出
    roll = np.arctan2(rot_matrix[2, 1], rot_matrix[2, 2])
    pitch = np.arctan2(-rot_matrix[2, 0], np.sqrt(rot_matrix[2, 1]**2 + rot_matrix[2, 2]**2))
    yaw = np.arctan2(rot_matrix[1, 0], rot_matrix[0, 0])
    return roll, pitch, yaw

def point_cloud_intensity_msg(points, t_stamp, parent_frame):
    # In a PointCloud2 message, the point cloud is stored as an byte 
    # array. In order to unpack it, we also include some parameters 
    # which desribes the size of each individual point.
    ros_dtype = sensor_msgs.PointField.FLOAT32
    dtype = np.float32
    itemsize = np.dtype(dtype).itemsize # A 32-bit float takes 4 bytes.
    data = points.astype(dtype).tobytes() 

    # The fields specify what the bytes represents. The first 4 bytes 
    # represents the x-coordinate, the next 4 the y-coordinate, etc.
    fields = [
            sensor_msgs.PointField(name='x', offset=0, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='y', offset=4, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='z', offset=8, datatype=ros_dtype, count=1),
            sensor_msgs.PointField(name='intensity', offset=12, datatype=ros_dtype, count=1),
        ]

    # The PointCloud2 message also has a header which specifies which 
    # coordinate frame it is represented in. 
    header = std_msgs.Header(frame_id=parent_frame, stamp=t_stamp)
    

    return sensor_msgs.PointCloud2(
        header=header,
        height=1, 
        width=points.shape[0],
        is_dense=True,
        is_bigendian=False,
        fields=fields,
        point_step=(itemsize * 4), # Every point consists of three float32s.
        row_step=(itemsize * 4 * points.shape[0]), 
        data=data
    )
        
# mainという名前の関数です。C++のmain関数とは異なり、これは処理の開始地点ではありません。
def main(args=None):
    # rclpyの初期化処理です。ノードを立ち上げる前に実装する必要があります。
    rclpy.init(args=args)
    # クラスのインスタンスを作成
    path_follower = PathFollower()
    # GUI
    gui_thread = Thread(target=start_gui, daemon=True)
    gui_thread.start()
    # spin処理を実行、spinをしていないとROS 2のノードはデータを入出力することが出来ません。
    rclpy.spin(path_follower)
    # 明示的にノードの終了処理を行います。
    path_follower.destroy_node()
    # rclpyの終了処理、これがないと適切にノードが破棄されないため様々な不具合が起こります。
    rclpy.shutdown()

# 本スクリプト(publish.py)の処理の開始地点です。
if __name__ == '__main__':
    # 関数`main`を実行する。
    main()

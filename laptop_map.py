"""
Copyright (c) 2026 The uos_imr_build Authors.
Authors: Blair Thornton, Sam Fenton, Miquel Massot 

All rights reserved. Licensed under the BSD 3-Clause License.
See LICENSE.md file in the project root for full license information.
"""
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path
from scipy.spatial.transform import Rotation as R

from drivers.aruco_udp_driver import ArUcoUDPDriver
from zeroros import Subscriber, Publisher
from zeroros.messages import RBLaserScan, Vector3Stamped, Pose, PoseStamped, Header, Quaternion, Odometry, PoseWithCovariance
from zeroros.datalogger import DataLogger
from zeroros.rate import Rate

#-------------- Guided-practicals -------------------------------
# IMR_RF2_T1_IMPORTS: Add the LiDAR and motion-model imports here
# IMR_RF2_T2_IMPORTS: Add the freespace and steering imports here
# IMR_RF2_T3_IMPORTS: Add the forward-clearance and braking imports here
#----------------------------------------------------------------
# IMR_P2_T3_IMPORTS: Add the motion-model imports here
from model_uos_imr import ActuatorConfiguration, rigid_body_kinematics
from math_uos_imr import Vector, Identity, Matrix
from model_uos_imr import extended_kalman_filter_predict, extended_kalman_filter_update
# IMR_P2_T4_IMPORTS: Add the LiDAR observation-model and Vector imports here
from model_uos_imr import RangeAngleKinematics
#----------------------------------------------------------------
# IMR_P3_T1_IMPORTS: Add trajectory-generation imports here
from model_uos_imr import TrajectoryGenerate
from math_uos_imr import l2m
# IMR_P3_T2_IMPORTS: Add feedback-control and frame-transformation imports here
from model_uos_imr import feedback_control
from math_uos_imr import Inverse, HomogeneousTransformation
#----------------------------------------------------------------
# IMR_P7_T1_IMPORTS: Add the LiDAR and range-angle model imports here.
# IMR_P7_T2_IMPORTS: Add the GPC classifier imports here.
# IMR_P7_T3_IMPORTS: Add the GPR and particle-filter imports here.
#----------------------------------------------------------------
import joblib
from model_uos_imr import gpc_scan
from math_uos_imr import v2t, t2v
from model_uos_imr import graphslam_frontend
import copy
from backend import optimise
from plot_uos_imr import plot_graph
import random
import matplotlib.pyplot as plt
import threading 

import time
from contextlib import contextmanager

@contextmanager
def timed(name, thresh=0.15):
    t = time.perf_counter()
    yield
    d = time.perf_counter() - t
    if d > thresh:
        print("SLOW %-14s %.2f s" % (name, d))


# Easy names for indexing
N = 0
E = 1
G = 2
DOTX = 3
DOTG = 4

# For Q process noise (standard values, computed by calc_Q.py from the
# Assignment 1 physical runs, kinematics only). Motion model restarted at ArUco
Q_NE_0   = 2.42e-05   # position drift per step [m^2],       sigma = 4.9 mm
Q_G_0    = 2.09e-05   # heading drift per step [rad^2],      sigma = 0.26 deg
Q_DOTX_0 = 6.57e-04   # linear velocity variance [(m/s)^2],  sigma = 0.026 m/s
Q_DOTG_0 = 3.42e-03   # angular velocity variance [(rad/s)^2], sigma = 3.4 deg/s

# For R measurement noise, measured with the robot stationary
N_STD_0 = 0.019861190712390085               # Northing [m]
E_STD_0 = 0.02335564849035043                 # Easting [m]
G_STD_0 = np.deg2rad(0.5461727054565232)      # Heading [rad]
R_STATIC = (N_STD_0, E_STD_0, G_STD_0)

# Experiments: (label, Q scale, R std, R variance scale)
# The estimate depends mainly on the Q/R ratio, so the four runs sweep
# Q/R = x10, x1, x0.1, x0.01 relative to the measured values.
# Change EXPERIMENT before each run; the label is printed and logged in /experiment.
EXPERIMENTS = {
    1: ("EXP1_baseline",           1.0,  R_STATIC, 1.0),    # measured Q and R
    2: ("EXP2_R_x100_trust_model", 1.0,  R_STATIC, 100.0),  # Q/R x0.01: R std x10, ArUco barely corrects
    3: ("EXP3_Q_x10_trust_aruco",  10.0, R_STATIC, 1.0),    # Q/R x10: estimate follows ArUco more
    4: ("EXP4_R_x10_trust_model",  1.0,  R_STATIC, 10.0),   # Q/R x0.1: estimate follows the motion model more
}
EXPERIMENT = 1
EXP_NAME, Q_SCALE, R_STD, R_SCALE = EXPERIMENTS[EXPERIMENT]

# predict，得到 F 和 新一轮的 mu_bar
def motion_model(state, u, dt):
    N_k_1 = state[N,0]
    E_k_1 = state[E,0]    
    G_k_1 = state[G,0]
    DOTX_k_1 = state[DOTX,0]
    DOTG_k_1 = state[DOTG,0]    

    p = Vector(3)
    p[0,0] = N_k_1
    p[1,0] = E_k_1
    p[2,0] = G_k_1
    
    # note rigid_body_kinematics already handles the exception dynamics of w=0
    p = rigid_body_kinematics(p, u, dt)    
    
    state = np.vstack((p, u))
    
    N_k = state[N,0]
    E_k = state[E,0]    
    G_k = state[G,0]              
    DOTX_k = state[DOTX,0]
    DOTG_k = state[DOTG,0] 

    # turn into scalars to prevent numpy depreciation warnings
    G_k_1  = float(G_k_1)
    G_k    = float(G_k)
    DOTX_k = float(DOTX_k)
    DOTG_k = float(DOTG_k)
    dt     = float(dt)

    # Compute its jacobian
    F = Identity(5)    
    
    if abs(DOTG_k) <1E-2: # caters for zero angular rate, but uses a threshold to avoid numerical instability
        F[N, G] = -DOTX_k * dt * np.sin(G_k_1)
        F[N, DOTX] = dt * np.cos(G_k_1)                                 
        F[E, G] = DOTX_k * dt * np.cos(G_k_1)
        F[E, DOTX] = dt * np.sin(G_k_1)
        F[G, DOTG] = dt   
    else:
        F[N, G] = (DOTX_k / DOTG_k) * (np.cos(G_k) - np.cos(G_k_1))
        F[N, DOTX] = (1/DOTG_k)*(np.sin(G_k)-np.sin(G_k_1))                                   
        F[N, DOTG] = (DOTX_k/(DOTG_k**2))*(np.sin(G_k_1)-np.sin(G_k))+(DOTX_k*dt/DOTG_k)*np.cos(G_k)
        F[E, G] = (DOTX_k/DOTG_k)*(np.sin(G_k)-np.sin(G_k_1))
        F[E, DOTX] = (1/DOTG_k)*(np.cos(G_k_1)-np.cos(G_k))
        F[E, DOTG] = (DOTX_k/(DOTG_k**2))*(np.cos(G_k)-np.cos(G_k_1))+(DOTX_k*dt/DOTG_k)*np.sin(G_k)
        F[G, DOTG] = dt
    # important, speed relying on the wheel_speed, so it's independent, so 导函数 is 0
    F[DOTX, DOTX] = 0
    F[DOTG, DOTG] = 0
    return state, F    

# return predict gamma and joc -> liner
def h_g_update(x):
    z = Vector(1)
    z[0] = x[G, 0]
    H = Matrix(1, 5)
    H[0, G] = 1
    return z, H

# return predict pos and joc -> liner
def h_ne_update(x):
    z = Vector(2)
    z[0] = x[N, 0]
    z[1] = x[E, 0]
    H = Matrix(2, 5)
    H[0, N] = 1
    H[1, E] = 1
    return z, H  

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def compose(p, dp):
    g = float(p[2, 0])
    out = Vector(3)
    out[0, 0] = p[0, 0] + np.cos(g) * dp[0, 0] - np.sin(g) * dp[1, 0]
    out[1, 0] = p[1, 0] + np.sin(g) * dp[0, 0] + np.cos(g) * dp[1, 0]
    out[2, 0] = wrap_angle(g + dp[2, 0])
    return out


class LaptopPilot:
    def __init__(self, simulation):
        
        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_ARUCO: Set the arena port and robot marker ID here.
        # IMR_P2_T1_ARUCO: Set the arena port and robot marker ID here.
        #----------------------------------------------------------------
        aruco_params = {
            "port": 50001,  # Port to listen Arena1: 50001; Arena2: 50002 (CHANGE THIS to match the Arena you are testing in)
            "marker_id": 25,  # Marker ID to listen to (CHANGE THIS to your marker ID)            
        }
        self.robot_ip = "192.168.90.1" # Don't change this        

        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True) #Auto-create folder if missing                

        # handles different time reference, network amd aruco parameters for simulator
        self.sim_time_offset = 0 #used to deal with webots timestamps
        self.sim_init = False #used to deal with webots timestamps
        self.simulation = simulation

        if self.simulation:
            aruco_params = {
                "port": 50000,  # Port to listen to (DO NOT CHANGE)
                "marker_id": 0,  # Marker ID to listen to (CHANGE THIS to your marker ID)            
            }
            self.robot_ip = "127.0.0.1"          
            aruco_params['marker_id'] = 0  # Overrides the ArUco marker ID for simulation

            #Creates a fake Aruco log
            filename_time = datetime.now().strftime("%Y%m%d_%H%M%S")            
            self.groundtruth_log = log_dir / f"{filename_time}_pseudo_aruco.csv"
            with self.groundtruth_log.open('w') as f:
                f.write("epoch [s],elapsed [s],x [m],y [m],z [m],roll [deg],pitch [deg],yaw [deg],broadcast\n")
            self.sim_init = True #used to deal with webots timestamps
            
        self.broadcast = None # stores aruco broadcast timestamps to flag assignment in pseudo aruco (simulated) data. Not used for physical system
        self.pending_groundtruth = None   # holds the last aruco sample until the next callback. Only used for simulation. Not used for physical system
        self.stop_flag = False # a flag to stop wheels when code ends
        
        print("Connecting to robot with IP", self.robot_ip)
        self.aruco_driver = ArUcoUDPDriver(aruco_params, parent=self)

        ############# INITIALISE ATTRIBUTES ##########        
        
        #-------------- Guided-practicals -------------------------------
        # IMR_P3_T1_WAYPOINTS: Define the northing and easting waypoint
        # lists and specify whether they are relative to the initial position
        #----------------------------------------------------------------
        # path
        self.northings_path = [0, 1.5, 1.5, 0, 0, 1.5, 1.5, 0, 0]
        self.eastings_path = [0, 0, 1, 1, 0,0, 1, 1, 0] 

        self.relative_path = True
        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_ACTUATORS: Set actuation configuration parameters
        # IMR_RF2_T1_MOTION_INIT: Add the pose-initialisation flag here
        # IMR_RF2_T2_SET_TWIST: Set twist parameters
        # IMR_RF2_T3_SET_TWIST: Set twist parameters
        #----------------------------------------------------------------
        # IMR_P2_T3_INITIALISATION: Add the pose-initialisation flag here
        # IMR_P2_T3_ACTUATOR_MODEL: Define the wheel geometry and create
        self.initialise_pose = True

        wheel_distance = 0.081
        wheel_diameter = 0.074

        self.ddrive = ActuatorConfiguration(
            wheel_distance,
            wheel_diameter
        )
        # the differential-drive actuator model here.
        #----------------------------------------------------------------
        # IMR_P3_T1_TRAJECTORY_PARAMETERS: Define the velocity,
        # acceleration, waypoint acceptance radius and turning radius here.
        self.v_traj = 0.1
        self.a_traj = 0.1
        self.wp_accept_radius = 0.15
        self.turning_radius = 0.25
        # IMR_P3_T2_CONTROL_PARAMETERS: Define the controller response
        # parameters, motion limits and control-initialisation flag here.

        # tau & L
        self.tau_s = 1.5
        self.L = 0.5 if self.simulation else 1

        # self.tau_s = 1
        # self.L = 1

        # self.tau_s = 2
        # self.L = 1

        # self.tau_s = 1.5
        # self.L = 0.5

        # self.tau_s = 1.5
        # self.L = 1.5

        self.v_max = 0.12
        self.v_min = 0.02
        self.w_max = np.deg2rad(15)

        self.initialise_control = True

        # 查看相机是否真的检测到了机器人的位置
        self.new_camera_measurement = False

        # IMR_P3_T3_PARAMETERS: Change the trajectory and control
        # parameters above when investigating parameter sensitivity.
        #----------------------------------------------------------------

        # model pose
        self.est_pose_northings_m = 0
        self.est_pose_eastings_m = 0
        self.est_pose_yaw_rad = 0

        # update vs only kinematics -> 有更新 对比 只用运动模型
        self.use_measurement_update = True

        # 滤波器 sigma initialize -> 滤波器协方差矩阵
        self.init_covariance = Identity(5)
        self.init_covariance[N, N]       = 0.02**2              # 起点位置 σ = 0.02 m
        self.init_covariance[E, E]       = 0.02**2
        self.init_covariance[G, G]       = np.deg2rad(2)**2    # 起始朝向 σ = 2°
        self.init_covariance[DOTX, DOTX] = 0.01**2              # 速度 σ = 0.01 m/s
        self.init_covariance[DOTG, DOTG] = np.deg2rad(1)**2    # 角速度 σ = 1°/s

        # motion model sigma initialize -> 运动模型协方差矩阵
        self.Q = Identity(5)
        self.Q[N, N]       = Q_SCALE * Q_NE_0
        self.Q[E, E]       = Q_SCALE * Q_NE_0
        self.Q[G, G]       = Q_SCALE * Q_G_0
        self.Q[DOTX, DOTX] = Q_SCALE * Q_DOTX_0
        self.Q[DOTG, DOTG] = Q_SCALE * Q_DOTG_0
        # Aruco 协方差矩阵
        self.R_ne = Identity(2)
        self.R_ne[0, 0] = R_SCALE * R_STD[0] ** 2 # N
        self.R_ne[1, 1] = R_SCALE * R_STD[1] ** 2 # E

        self.R_g = Identity(1)
        self.R_g[0, 0] = R_SCALE * R_STD[2] ** 2 # gamma

        print("Experiment", EXPERIMENT, EXP_NAME, ": Q scale", Q_SCALE,
              "| R std N %.4f m, E %.4f m, G %.2f deg, R scale %g"
              % (R_STD[0], R_STD[1], np.rad2deg(R_STD[2]), R_SCALE))
        
        # measured pose
        self.measured_pose_timestamp_s = None
        self.measured_pose_northings_m = None
        self.measured_pose_eastings_m = None
        self.measured_pose_yaw_rad = None

        self.state = None
        self.covariance = None

        # wheel speed commands
        self.cmd_wheelrate_right = None
        self.cmd_wheelrate_left = None 

        # encoder/actual wheel speeds
        self.measured_wheelrate_right = None
        self.measured_wheelrate_left = None   

        # lidar
        self.lidar_timestamp_s = None
        self.lidar_data = None        
        self.corners = [] # list of corners locations. Append to this using self.corners.append([n,e])        

        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_LIDAR_MODEL: Define the LiDAR position and create the
        # range-angle observation model here
        # IMR_RF2_T2_FREESPACE_PARAMS: Set freespace and steering 
        # method parameters here
        # IMR_RF2_T3_BRAKING_PARAMS: Set braking method parameters here
        # IMR_RF2_T4_ESCAPE_PARAMS: Set escape method parameters here
        #----------------------------------------------------------------
        # IMR_P2_T4_LIDAR_MODEL: Define the LiDAR position and create the
        # range-angle observation model here
        lidar_xb = 0
        lidar_yb = 0

        self.lidar = RangeAngleKinematics(
            lidar_xb,
            lidar_yb,
            distance_range = [0.05, 1], 
            scan_fov = np.deg2rad(120), 
            n_beams = 30
        )
        #----------------------------------------------------------------
        
        ###############################################################
        # Outputs used by show_laptop.py for GUI visualisation
        #
        # state_estimation_method:
        #   1 = EKF
        #   2 = Particle Filter
        #   3 = GraphSLAM
        #   4 = Map-based Particle SLAM
        #
        # Additional visualisations:
        #   self.freespace_vector: Reactive navigation        
        ###############################################################
        # 设置使用 EKF
        self.state_estimation_method = 3
        self.cov = None              # method 1: state covariance
        self.particles = None        # method 2: particle cloud
        self.graph = None            # method 3: graph
        self.particle_filter = None  # method 4: particles, weights and maps
        self.freespace_vector = None # Reactive control vector, shape (2, 1)
        ###############################################################

        #-------------- Guided-practicals -------------------------------
        # IMR_P7_T1_LIDAR_MODEL: Define the LiDAR position, create the
        # range-angle model, initialise range-bearing scan storage and set
        # the new-scan flag to False here
        # IMR_P7_T2_GPC_SETUP: Load the trained corner classifier and
        # select GPC corner detection as the cognition method here
        # IMR_P7_T3_GPR_SETUP: Create the small particle filter, select
        # GPR weighting and define the GPR and observation uncertainties here
        #----------------------------------------------------------------
        self.lidar_rb = None
        self.new_lidar_scan = False

        gpc_file = Path(__file__).resolve().parent / "gpc_json_corner_model2.joblib"
        self.gpc = joblib.load(gpc_file)
        self.gpc_window = 7          
        self.gpc_prob_thresh = 0.7  
        print("Loaded GPC from", gpc_file)

        self.graph = graphslam_frontend()
        self.keyframe_dist = 0.5             # 0.2 m
        self.keyframe_angle = np.deg2rad(30) # 20° 
        self.slam_node_pose = None           # new node pos in env
        self.slam_node_pose = None
        self.p0_ref = None
        self.rel_state = None                # 小 EKF 状态 5×1，相对最新节点
        self.rel_cov = None                  # 小 EKF 协方差 5×5

        self.corner_gate = 1      # 数据关联门限 [m]
        self.sigma_corner = 0.05      # 墙角测量的标准差 [m]（机器人坐标系）
        self.n_landmarks = 0          # 已有多少个墙角
        self.loop_pending = False     # 有没有"又看到旧墙角"，第 5 步用来决定要不要优化
        self.opt_interval = 5.0       # 两次优化至少隔几秒
        self.t_last_opt = -np.inf  
        self.slam_turn_scale = 0.55 if self.simulation else 0.82
        self.c=0
        self.landmark_flag=False
        self.datalog = DataLogger(log_dir="logs")
        self._gpc_thread = None
        self._gpc_out = None
        self.use_aruco = True
        self.manual_start = (0.0, 0.0, 0.0)   # N [m], E [m], yaw [rad]; 0 = North, clockwise positive
        self.manual_pose = (0, 0, 0)
        
        self.use_aruco_update = self.simulation
        self.trial = True

        # Create message of initial estimated pose for Noise Matrix Logging
        msg_init_est_pose = self.pose_parse([datetime.utcnow().timestamp(),
                                             self.est_pose_northings_m,
                                             self.est_pose_eastings_m,
                                             0,
                                             0,
                                             0,
                                             self.est_pose_yaw_rad])
        #Create Log of initial (constant) Process Noise Q
        msg_init_Q = Odometry(header = msg_init_est_pose.header,
                             pose = PoseWithCovariance(pose = msg_init_est_pose.pose,
                                                      covariance = self.Q.flatten().tolist()))
        self.datalog.log(msg_init_Q, topic_name="/init_Q")


        #Create Log of initial (constant) translational Measurement Noise R_ne
        msg_init_R_ne = Odometry(header = msg_init_est_pose.header,
                        pose = PoseWithCovariance(pose = msg_init_est_pose.pose,
                                                covariance = self.R_ne.flatten().tolist()))
        self.datalog.log(msg_init_R_ne, topic_name="/init_R_ne")

        #Create Log of initial (constant) radial Measurement Noise R_g
        msg_init_R_g = Odometry(header = msg_init_est_pose.header,
                        pose = PoseWithCovariance(pose = msg_init_est_pose.pose,
                                                covariance = self.R_g.flatten().tolist()))
        self.datalog.log(msg_init_R_g, topic_name="/init_R_g")

        tau_msg = Odometry(header = msg_init_est_pose.header,
                           pose = PoseWithCovariance(pose = msg_init_est_pose.pose,
                                                     covariance = [float(self.tau_s)]))
        self.datalog.log(tau_msg, topic_name = "/tau_s_log")

        L_msg = Odometry(header = msg_init_est_pose.header,
                                   pose = PoseWithCovariance(pose = msg_init_est_pose.pose,
                                                             covariance = [float(self.L)]))
        self.datalog.log(L_msg, topic_name = "/L_log")

        # experiment label: frame_id = name, x = experiment id, y = Q scale, z = R scale
        # (the actual Q and R matrices are logged in /init_Q, /init_R_ne, /init_R_g)
        exp_msg = Vector3Stamped()
        exp_msg.header.frame_id = EXP_NAME
        exp_msg.vector.x = EXPERIMENT
        exp_msg.vector.y = Q_SCALE
        exp_msg.vector.z = R_SCALE
        self.datalog.log(exp_msg, topic_name = "/experiment")

        # Wheels speeds in rad/s are encoded as a Vector3 with timestamp, 
        # with x for the right wheel and y for the left wheel.        
        self.wheel_speed_pub = Publisher(
            "/wheel_speeds_cmd", Vector3Stamped, ip=self.robot_ip
        )

        self.true_wheel_speed_sub = Subscriber(
            "/true_wheel_speeds",Vector3Stamped, self.true_wheel_speeds_callback,ip=self.robot_ip,
        )
        self.lidar_sub = Subscriber(
            "/lidar", RBLaserScan, self.lidar_callback, ip=self.robot_ip
        )
        self.groundtruth_sub = Subscriber(
            "/groundtruth", PoseStamped, self.groundtruth_callback, ip=self.robot_ip
        )

    def stopcommand(self):        
        print("Wheels stopping")
        r = Rate(10.0)

        self.stop_flag = True

        stop_msg = Vector3Stamped() # initially 0
        
        for i in range(10):
            stop_msg.vector.x=0
            stop_msg.vector.y=0
            self.wheel_speed_pub.publish(stop_msg)            
            r.sleep()

        self.lidar_sub.stop()
        self.true_wheel_speed_sub.stop()
        
        em = Vector(2)
        H_em = HomogeneousTransformation(em,0)
        m_e0 = Vector(2)
        map_ground_truth = []
        map_labels= list(range(0,self.n_landmarks))
        graph_opt = copy.deepcopy(self.graph)
        if len(graph_opt.pose) > 0:
            graph_opt.motion(self.slam_node_pose.copy(), self.cov, final=True)
        graph_opt.construct_graph()
        # landmarks = [{"id": int(lm_id),
        #                   "N": float(np.asarray(l).ravel()[0]),
        #                   "E": float(np.asarray(l).ravel()[1])}
        #                  for lm_id, l in zip(self.graph.landmark_id_array, self.graph.landmark)]
        # poses = [np.asarray(p, dtype=float).ravel()[:3].tolist() for p in self.graph.pose]
        # graph_out = {   "gpc_file": self.gpc_file_name,   
        #                  "slam_params": 
        #                         {"gpc_window": self.gpc_window,
        #                             "gpc_prob_thresh": self.gpc_prob_thresh,
        #                             "corner_gate": self.corner_gate,
        #                             "sigma_corner": self.sigma_corner,
        #                             "keyframe_dist": self.keyframe_dist,
        #                             "keyframe_angle": float(self.keyframe_angle),
        #                             "slam_turn_scale": self.slam_turn_scale},
        #                     "poses_N_E_yaw": poses, # all graph slam pose
        #                     "landmarks": landmarks, # all landmarks
        #                     "H_n_m": list(self.last_nm)}  # total position and
        # slam_dir = Path("slam_logs")
        # slam_dir.mkdir(exist_ok=True)
        # run_name = Path(str(self.datalog.filename)).name.replace("_log.json", "")
        # graph_file = str(slam_dir / (run_name + "_graph.json"))
        self.log_map()
        plot_graph(graph_opt, H_em, map_ground_truth, map_labels)
        
        
        if self.simulation: self.groundtruth_sub.stop()

        print("Data saved in ",self.datalog.filename, "| experiment", EXPERIMENT, EXP_NAME)
                 
    def true_wheel_speeds_callback(self, msg):
        print("Received sensed wheel speeds: R=", msg.vector.x,", L=", msg.vector.y)
        
        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_WHEEL_RATES: Store the measured right and left wheel
        # rates in the corresponding LaptopPilot attributes here
        # task2.2
        self.measured_wheelrate_right = msg.vector.x
        self.measured_wheelrate_left = msg.vector.y
        #----------------------------------------------------------------
        # IMR_P2_T2_WHEEL_RATES: Store the measured right and left wheel
        # rates in the corresponding LaptopPilot attributes here
        #----------------------------------------------------------------
        
        self.datalog.log(msg, topic_name="/true_wheel_speeds")

    def lidar_callback(self, msg):
        # This is a callback function that is called whenever a message is received        
        print("Received lidar message", msg.header.seq)        
        if self.sim_init == True:
            self.sim_time_offset = datetime.utcnow().timestamp()-msg.header.stamp
            self.sim_init = False     

        msg.header.stamp += self.sim_time_offset

        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_LIDAR_INTERPRET: Store and transform LiDAR measurements
        #----------------------------------------------------------------
        # IMR_P2_T2_LIDAR_DISPLAY: Store the LiDAR timestamp and raw
        # range-angle observations in the attributes used by show_laptop.py  
        self.lidar_timestamp_s = msg.header.stamp

        # robot pose in e-frame
        # lidar_data 应该放的是相对于环境的坐标，要通过 range_angle_to_loc 进行修改，
        # 所以要先知道机器人的位置 和 landmark 的极坐标
        p_eb = Vector(3)
        p_eb[0] = self.est_pose_northings_m
        p_eb[1] = self.est_pose_eastings_m
        p_eb[2] = self.est_pose_yaw_rad

        # transformed LiDAR points in e-frame
        self.lidar_data = np.zeros((len(msg.ranges), 2))
        z_lm = Vector(2)

        for i in range(len(msg.ranges)):
            z_lm[0] = (msg.ranges[i] + random.gauss(0,msg.ranges[i]*0.05)) if self.simulation else msg.ranges[i]
            z_lm[1] = (msg.angles[i] + random.gauss(0,np.deg2rad(0.5))) if self.simulation else msg.angles[i]

            t_em = self.lidar.rangeangle_to_loc(p_eb, z_lm)

            self.lidar_data[i, 0] = t_em[0]
            self.lidar_data[i, 1] = t_em[1]

        self.lidar_data = self.lidar_data[~np.isnan(self.lidar_data).any(axis=1)]
        # IMR_P2_T4_LIDAR_TRANSFORM: Replace the raw display data with
        # LiDAR observations transformed into the Earth frame here.
        #----------------------------------------------------------------
        # IMR_P7_T1_LIDAR_PROCESSING: Store the timestamp, transform valid
        # LiDAR observations for display, retain the range-bearing scan and
        # set the new-scan flag to True here
        #----------------------------------------------------------------
        rb = np.column_stack((np.asarray(msg.ranges, dtype=float), np.asarray(msg.angles, dtype=float)))
        rb[rb[:, 0] <= 0, 0] = np.nan   
        self.lidar_rb = rb
        self.new_lidar_scan = True

        self.datalog.log(msg, topic_name="/lidar")

    #-------------- Guided-practicals -------------------------------
    # IMR_P7_T2_DETECT_CORNER: Add the GPC corner-detection method here.
    # Classify the current scan, transform a detected corner into the
    # Earth frame and append it to self.corners for display.
    #----------------------------------------------------------------
    # IMR_P7_T3_GPR_WEIGHT: Add the GPR particle-weight update method
    # here using the current range-bearing scan.
    #----------------------------------------------------------------
    def start_corner_detection(self):
        if self._gpc_thread is not None and self._gpc_thread.is_alive():
            return                                   # busy: drop this scan
        # old step 2: put a node at "now", so the observation attaches to it
        d = np.hypot(self.rel_state[N, 0], self.rel_state[E, 0])
        if d > 0.01 or abs(self.rel_state[G, 0]) > np.deg2rad(1):
            self.add_keyframe()
        scan = self.lidar_rb.copy()
        pose_id = self.graph.pose_id
        node_pose = self.slam_node_pose.copy()      # pose of that node at scan time
        self._gpc_thread = threading.Thread(
            target=self._gpc_worker, args=(scan, pose_id, node_pose, d), daemon=True)
        self._gpc_thread.start()

    def _gpc_worker(self, scan, pose_id, node_pose, d):
        print("thread working now")
        t0 = time.perf_counter()
        idx, prob, t_li = gpc_scan(scan, self.gpc_window, self.gpc,
                                prob_thresh=self.gpc_prob_thresh, show_flag=False)
        print("gpc_scan took %.2f s" % (time.perf_counter() - t0))
        self._gpc_out = (idx, prob, t_li, pose_id, node_pose, d)

    def apply_corner_result(self):
        out, self._gpc_out = self._gpc_out, None
        if out is None:
            return
        idx, prob, t_li, pose_id, node_pose, d = out
        if idx is None or not np.all(np.isfinite(t_li)):
            return
        self._process_corner(t_li, prob, d, node_pose, pose_id)
    
    def _process_corner(self, t_li, prob, d, node_pose, pose_id):
        z = t2v(self.lidar.H_bl.H @ v2t(t_li))
        dp = Vector(3); dp[0, 0] = z[0, 0]; dp[1, 0] = z[1, 0]
        m = compose(node_pose, dp)[0:2]

        lm_id, dist = self.associate(m)
        if lm_id is None:
            lm_id = self.n_landmarks; self.n_landmarks += 1; status = "new"
        else:
            self.loop_pending = True; status = "seen before, %.2f m away" % dist
        self.landmark_flag = True

        r = float(np.hypot(t_li[0, 0], t_li[1, 0]))
        sigma_z = (max(self.sigma_corner * r, 0.02) ** 2) * Identity(2)

        saved = self.graph.pose_id
        self.graph.pose_id = pose_id          # attach the edge to the scan-time node
        self.graph.observation(m, sigma_z, lm_id, z)
        m_obs = Vector3Stamped()
        m_obs.vector.x = float(lm_id)
        m_obs.vector.y = float(m[0, 0])      # N
        m_obs.vector.z = float(m[1, 0])      # E
        self.datalog.log(m_obs, topic_name="/corner_obs")
        self.graph.pose_id = saved

        self.corners.append([m[0, 0], m[1, 0]])
        
        print("Corner id %d (%s) p=%.2f at N=%.2f E=%.2f" % (lm_id, status, prob, m[0, 0], m[1, 0]))

    def log_map(self):
        self.map_batch = getattr(self, "map_batch", -1) + 1
        mk = Vector3Stamped()                         # marks the start of one dump
        mk.vector.x = float(self.map_batch)
        mk.vector.y = float(len(self.graph.pose))
        mk.vector.z = float(self.n_landmarks)
        self.datalog.log(mk, topic_name="/slam_map_marker")

        for p in self.graph.pose + [self.slam_node_pose]:       # node poses incl. the latest
            v = Vector3Stamped()
            v.vector.x, v.vector.y, v.vector.z = float(p[0, 0]), float(p[1, 0]), float(p[2, 0])
            self.datalog.log(v, topic_name="/slam_pose")

        lm = {}
        for lid, pos in zip(self.graph.landmark_id_array, self.graph.landmark):
            lm[lid] = pos                                       # latest position per landmark id
        for lid, pos in lm.items():
            v = Vector3Stamped()
            v.vector.x, v.vector.y, v.vector.z = float(lid), float(pos[0, 0]), float(pos[1, 0])
            self.datalog.log(v, topic_name="/slam_landmark")
        
    def add_keyframe(self):
        z = self.rel_state[0:3].copy()
        z[2, 0] = wrap_angle(z[2, 0])
        z_sigma = self.rel_cov[0:3, 0:3] + 1e-8 * Identity(3)
        self.graph.motion(self.slam_node_pose.copy(), self.cov, z, z_sigma)
        self.slam_node_pose = compose(self.slam_node_pose, z)
        self.rel_state = Vector(5)
        self.rel_cov = Matrix(5, 5)
        print("Keyframe %d: N=%.2f E=%.2f yaw=%.0f deg"
              % (self.graph.pose_id, self.slam_node_pose[0, 0],
                 self.slam_node_pose[1, 0], np.rad2deg(self.slam_node_pose[2, 0])))

    def landmark_estimates(self):
        est = {}
        for k, lm_id in enumerate(self.graph.landmark_id_array):
            est[lm_id] = self.graph.landmark[k]
        return est

    def associate(self, m):
        best_id, best_d = None, self.corner_gate
        for lm_id, l in self.landmark_estimates().items():
            d = np.hypot(m[0, 0] - l[0, 0], m[1, 0] - l[1, 0])
            if d < best_d:
                best_id, best_d = lm_id, d
        if best_id is None:
            return None, None
        return best_id, best_d
    
    def run_optimisation(self):
        # 1. 在副本上把最新节点补进去，交给后端
        g = copy.deepcopy(self.graph)
        g.motion(self.slam_node_pose.copy(), self.cov, final=True)
        g = optimise(self, g)

        # 2. 把优化结果抄回真正的图
        n = len(self.graph.pose)
        for i in range(n):
            self.graph.pose[i] = np.array(g.pose[i], dtype=float).reshape(3, 1)
        for k in range(len(self.graph.landmark)):
            self.graph.landmark[k] = np.array(g.landmark[k], dtype=float).reshape(2, 1)

        # 3. 最新节点的位姿也更新（当前 SLAM 位置 = 最新节点 ⊕ 小 EKF）
        p = np.array(g.pose[n], dtype=float).reshape(3, 1)
        p[2, 0] = wrap_angle(p[2, 0])
        self.slam_node_pose = p

        self.loop_pending = False
        self.t_last_opt = self.t
        self.log_map()
        print("Optimised: %d poses, %d landmarks" % (n + 1, self.n_landmarks))

    def groundtruth_callback(self, msg):
        """Log the ground-truth sample using the broadcast timestamp snapshot
        from the previous loop iteration, then buffer the current sample."""
        t = msg.header.stamp
        n = msg.pose.position.x
        e = msg.pose.position.y
        d = msg.pose.position.z
        q = [msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w]
        r = R.from_quat(q)  # [x, y, z, w]
        roll, pitch, yaw = r.as_euler('xyz', degrees=True)
        yaw = np.mod(yaw, 360.0)

        # 1) If we have a previous sample buffered, log it now against the *previous* broadcast snapshot.
        if self.pending_groundtruth is not None:
            t_prev, n_prev, e_prev, d_prev, roll_prev, pitch_prev, yaw_prev = self.pending_groundtruth

            # Precise check: True if the previous ground-truth timestamp equals the broadcast timestamp
            is_broadcast_prev = (t_prev == self.broadcast)            

            with self.groundtruth_log.open('a') as f:
                f.write(
                    f"{t_prev},{t_prev - self.start_time},{n_prev},{e_prev},{d_prev},"
                    f"{roll_prev},{pitch_prev},{yaw_prev},{is_broadcast_prev}\n"
                )        
        self.pending_groundtruth = (t, n, e, d, roll, pitch, yaw)

    def pose_parse(self, msg, aruco = False):
        # parser converts pose data to a standard format for logging
        time_stamp = msg[0]
        

        if aruco == True:
            if self.sim_init == True: 
                self.sim_time_offset = datetime.utcnow().timestamp()-msg[0]               
                self.sim_init = False                                         
                
            # self.sim_time_offset is 0 if not a simulation. Deals with webots dealing in elapse timeself.sim_time_offset
            print(
                "Received position update from",
                datetime.utcnow().timestamp() - msg[0] - self.sim_time_offset,
                "seconds ago",
            )            
            time_stamp = msg[0] + self.sim_time_offset

        pose_msg = PoseStamped() 
        pose_msg.header = Header()
        pose_msg.header.stamp = time_stamp
        pose_msg.pose.position.x = msg[1]
        pose_msg.pose.position.y = msg[2]
        pose_msg.pose.position.z = 0

        quat = Quaternion()        
        if self.simulation == False and aruco == True: quat.from_euler(0, 0, np.deg2rad(msg[6]))
        else: quat.from_euler(0, 0, msg[6])
        pose_msg.pose.orientation = quat            
        
        return pose_msg

    #-------------- Guided-practicals -------------------------------
    # IMR_P3_T1_GENERATE_TRAJECTORY: Add a method here to:
    #   1. offset relative waypoints by the initial robot position;
    #   2. create a trajectory from the waypoint lists; and
    #   3. apply the chosen trajectory parameters.
    def generate_trajectory(self):
        # 如果是相对路径
        if self.relative_path == True:
            for i in range(len(self.northings_path)):
                self.northings_path[i] += self.est_pose_northings_m
                self.eastings_path[i] += self.est_pose_eastings_m
        C = l2m([
            self.northings_path,
            self.eastings_path
        ])
        self.path = TrajectoryGenerate(
            C[:, 0],
            C[:, 1]
        )
        self.path.path_to_trajectory(
            self.v_traj,
            self.a_traj
        )
        self.path.turning_arcs(
            self.turning_radius
        )
        self.path.wp_id = 0
    #----------------------------------------------------------------    


    def run(self, time_to_run=-1):
        self.start_time = datetime.utcnow().timestamp()
        
        try:
            r = Rate(10.0)
            while True:
                current_time = datetime.utcnow().timestamp()
                if time_to_run > 0 and current_time - self.start_time > time_to_run:
                    print("Time is up, stopping…")                    
                    break
                self.infinite_loop()
                r.sleep()
        except KeyboardInterrupt:
            print("KeyboardInterrupt received, stopping…")
        except Exception as e:
            print("Exception: ", e)
        finally:
            self.stopcommand()

    def initialize_from_pose(self, N, E, yaw):
        self.est_pose_northings_m = N
        self.est_pose_eastings_m = E
        self.est_pose_yaw_rad = yaw
        # 初始化 mu 和 sigma
        self.state = np.array([[N],
                                [E],
                                [yaw],
                                [0], [0]])
        self.covariance = self.init_covariance.copy()
        self.cov = self.covariance

        self.t_prev = datetime.utcnow().timestamp()
        self.t = 0

        if self.use_aruco_update:
            print("use aruco to update")
            self.graph.anchor(self.init_covariance[0:3, 0:3])
            self.slam_node_pose = self.state[0:3].copy()
        else:    
            print("didn't use aruco update")
            self.graph.anchor(Identity(3))
            self.slam_node_pose = self.state[0:3].copy()
        
        self.p0_ref = self.slam_node_pose.copy()
        self.rel_state = Vector(5)
        self.rel_cov = Matrix(5, 5)
        
        self.generate_trajectory()

        time.sleep(0.1)

        self.initialise_pose = False
    def infinite_loop(self):
        """Main control loop
        
        Your code should go here.
        """
        ###############################################################
        # > Sense < #
        ###############################################################
        # get the latest position measurements
        #aruco_pose = self.aruco_driver.read() if self.use_aruco else None
        aruco_pose = self.aruco_driver.read() 
        
        if self.initialise_pose == True and not self.use_aruco_update:
            self.initialize_from_pose(*self.manual_pose)

        if aruco_pose is not None:    
            # new camera measurement arrived
            self.new_camera_measurement = True    

            # converts aruco date to zeroros PoseStamped format                         
            msg = self.pose_parse(aruco_pose, aruco = True)
            self.broadcast = msg.header.stamp 
            noise_n = random.gauss(0 ,0.019861190712390085 ) if self.simulation else 0
            noise_e = random.gauss(0 ,0.02335564849035043  ) if self.simulation else 0
            noise_y = random.gauss(0 ,np.deg2rad(0.5461727054565232)) if self.simulation else 0
            
            # reads sensed pose for local use 
            self.measured_pose_timestamp_s = msg.header.stamp
            self.measured_pose_northings_m = msg.pose.position.x + noise_n
            self.measured_pose_eastings_m = msg.pose.position.y+noise_e
            _, _, self.measured_pose_yaw_rad = msg.pose.orientation.to_euler() +noise_y        
            self.measured_pose_yaw_rad = self.measured_pose_yaw_rad % (np.pi*2) # manage angle wrapping

            # logs the data            
            self.datalog.log(msg, topic_name="/aruco")

            #-------------- Guided-practicals -------------------------------
            # IMR_RF2_T1_INITIAL_POSE: On the first ArUco measurement, initialise
            # the estimated pose and motion-model timing here
            if self.initialise_pose == True and self.use_aruco_update:
                self.initialize_from_pose(self.measured_pose_northings_m, self.measured_pose_eastings_m, self.measured_pose_yaw_rad)
            #----------------------------------------------------------------
            # IMR_P2_T3_INITIAL_POSE: On the first ArUco measurement, initialise
            # the estimated pose and motion-model timing here
            #----------------------------------------------------------------
            # IMR_P3_T1_INITIALISE_TRAJECTORY: Inside the pose-initialisation
            # conditional, generate the trajectory after setting the initial pose            
            #----------------------------------------------------------------

        ###############################################################
        # > Think < #
        ###############################################################

        #-------------- Guided-practicals -------------------------------
        # IMR_P7_T2_RUN_GPC: Run corner detection once when a new LiDAR
        # scan is available.
        #---------------------------------------------------------------- 
        if not self.initialise_pose:
            self.apply_corner_result()
            if self.new_lidar_scan:
                self.new_lidar_scan = False
                self.start_corner_detection()     
        # IMR_P7_T3_RUN_GPR: Run GPR particle weighting once when a new
        # LiDAR scan is available.
        # IMR_P7_T3_MOVE_PARTICLES: In the GPR method After the specified elapsed time,
        # manually change two particle positions to investigate their weights.
        #----------------------------------------------------------------        
        
        ###############################################################
        #  Implement state estimation
        ###############################################################

        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_MOTION: Convert measured wheel rates to twist and
        # propagate the estimated pose over the current timestep
        #---------------------------------------------------------------- 
        # IMR_P2_T2_ESTIMATED_POSE: Change the estimated-pose attributes
        # below to verify that they are displayed and logged correctly.

        # task 2.3
        # self.est_pose_northings_m = 1 # modify value
        # self.est_pose_eastings_m = 2 # modify value
        # self.est_pose_yaw_rad = np.deg2rad(45) # modify value
        #---------------------------------------------------------------- 
        # IMR_P2_T3_MOTION_MODEL: Once the pose is initialised, convert the
        # measured wheel rates to robot twist, calculate the timestep and
        # propagate the previous pose estimate here. Keep the estimate logging
        # and subsequent Act section inside the initialisation conditional.
        if self.initialise_pose != True:
            q = Vector(2)

            if self.measured_wheelrate_right is not None:
                q[0] = self.measured_wheelrate_right

            if self.measured_wheelrate_left is not None:
                q[1] = self.measured_wheelrate_left

            u = self.ddrive.fwd_kinematics(q)
            t_now = datetime.utcnow().timestamp()

            # 计算 timestamp
            dt = t_now - self.t_prev
            self.t += dt
            self.t_prev = t_now

            # predict
            self.state, self.covariance = extended_kalman_filter_predict(self.state, self.covariance, u, motion_model, self.Q, dt)

            # update -> camera correction
            if self.new_camera_measurement and self.use_measurement_update:
                # update pos
                z_ne = Vector(2)
                z_ne[0, 0] = self.measured_pose_northings_m
                z_ne[1, 0] = self.measured_pose_eastings_m
                self.state, self.covariance = extended_kalman_filter_update(self.state, self.covariance, z_ne, h_ne_update, self.R_ne)

                # update gamma
                z_g = Vector(1)
                z_g[0, 0] = self.measured_pose_yaw_rad
                self.state, self.covariance = extended_kalman_filter_update(self.state, self.covariance, z_g, h_g_update, self.R_g, wrap_index = 0)

            # has been used
            self.new_camera_measurement = False

            p_robot = Vector(3)
            p_robot[0] = self.state[0]
            p_robot[1] = self.state[1]
            p_robot[2] = self.state[2]

            p_robot[2] = p_robot[2, 0] % (2 * np.pi)

            self.est_pose_northings_m = p_robot[0, 0]
            self.est_pose_eastings_m = p_robot[1, 0]
            self.est_pose_yaw_rad = p_robot[2, 0]

            self.cov = self.covariance

            # 判断是否需要加关键帧

                #print("pose0 now", self.graph.pose[0].T, " start", self.p0_ref.T)
        #----------------------------------------------------------------
            msg = self.pose_parse([datetime.utcnow().timestamp(),
                               self.est_pose_northings_m,
                               self.est_pose_eastings_m,
                               0,0,0,
                               self.est_pose_yaw_rad])
            self.datalog.log(msg, topic_name="/est_pose")

            # record sigma(5 * 5), vs pose error
            od = Odometry(header = msg.header, pose = PoseWithCovariance(pose = msg.pose, covariance = self.covariance.flatten().tolist()))
            self.datalog.log(od, topic_name = "/est_cov")

        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T2_FREESPACE_CALC: Determine freespace direction
        #----------------------------------------------------------------


        #################################################################
        #  Implement control 
        #################################################################

        #-------------- Guided-practicals -------------------------------
        # IMR_P3_T1_SAMPLE_TRAJECTORY: Update waypoint progress and sample
        # the reference pose and feedforward twist at the current elapsed time
            self.path.wp_progress(
                self.t,
                p_robot,
                self.wp_accept_radius
            )

            # add waypoint log
            wp_msg = Vector3Stamped()
            wp_msg.vector.x = self.path.wp_id  
            wp_msg.vector.y = float(self.path.P_arc[self.path.wp_id][0])   
            wp_msg.vector.z = float(self.path.P_arc[self.path.wp_id][1])   
            self.datalog.log(wp_msg, topic_name = "/wp")

            p_ref, u_ref = self.path.p_u_sample(self.t)

            # add p_ref log
            ref_msg = self.pose_parse([
                                      t_now, 
                                      float(p_ref[0, 0]),
                                      float(p_ref[1, 0]),
                                      0, 0, 0,
                                      float(p_ref[2, 0]),
                                      ])
            self.datalog.log(ref_msg, topic_name="/p_ref")
        # IMR_P3_T2_POSE_ERROR: Calculate the difference between the
        # reference and estimated poses, wrap the yaw error and express the
        # pose error in the robot body frame.
            dp = p_ref - p_robot
            # 将 yaw rad 设置在 [-π, π) 之间
            dp[2] = (dp[2] + np.pi) % (2 * np.pi) - np.pi

            # dp_xy = dp[0:2]
            # rotate e-frame error into robot body frame
            H_eb = HomogeneousTransformation(
                p_robot[0:2], p_robot[2]
            )
            # ds = Vector(3)  
            # ds[0:2] = Inverse(H_eb.H_R) @ dp_xy
            ds = Inverse(H_eb.H_R) @ dp
            # ds[2] = dp[2]
        # IMR_P3_T2_FEEDBACK_CONTROL: Initialise or update the control
        # gains, calculate the feedback correction and combine it with the
        # feedforward twist.

            # compute control gains
            self.k_s = 1 / self.tau_s
            if self.initialise_control == True:
                self.k_n = 2 * u_ref[0] / (self.L ** 2)
                self.k_g = u_ref[0] / self.L

                self.initialise_control = False

            # feedback correction
            du = feedback_control(ds, self.k_s, self.k_n, self.k_g)
            # feedforward + feedback
            u = u_ref + du

            # update gains for next iteration
            self.k_n = 2 * max(u[0], self.v_min) / (self.L ** 2)
            self.k_g = max(u[0], self.v_min) / self.L
            
            if abs(u[0, 0]) > 1e-3 or abs(u[1, 0]) > 1e-3:
                u_slam = u.copy()
                u_slam[1, 0] *= self.slam_turn_scale
                self.rel_state, self.rel_cov = extended_kalman_filter_predict(
                    self.rel_state, self.rel_cov, u_slam, motion_model, self.Q, dt)
            d = np.hypot(self.rel_state[N, 0], self.rel_state[E, 0])
            
            if d > 0.01 or abs(wrap_angle(self.rel_state[G, 0])) > np.deg2rad(1):
                self.c+=1
                if self.c==20:
                    self.add_keyframe()
                    self.c=0
            if self.loop_pending and self.t - self.t_last_opt > self.opt_interval:
                self.run_optimisation()
        #----------------------------------------------------------------

        #-------------- Guided-practicals -------------------------------
        # IMR_RF2_T1_WHEEL_COMMANDS: Change the right and left wheel rates
        # here to produce twist, linear and rotational motion.
        # IMR_RF2_T2_FREESPACE_STEER: Steer towards freespace direction
        # IMR_RF2_T2_TWIST_CMD: Convert modified twist to wheel rates
        # IMR_RF2_T3_BRAKING: Brake when obstacles approach
        # IMR_RF2_T3_TWIST_CMD: Convert modified twist to wheel rates
        # IMR_RF2_T4_ESCAPE: Check if trapped and escape
        #----------------------------------------------------------------
        # IMR_P3_T2_ACTUATOR_COMMANDS: Limit the commanded linear and
        # angular velocities, convert the resulting twist to wheel rates
        # and store the right and left wheel commands below
        # ensure within performance limitation
            if u[0] > self.v_max:
                u[0] = self.v_max

            # avoid backwards
            if u[0] < 0:
                u[0] = 0

            if u[1] > self.w_max:
                u[1] = self.w_max

            if u[1] < -self.w_max:
                u[1] = -self.w_max
            q = self.ddrive.inv_kinematics(u)
            
            u_msg = Vector3Stamped()
            u_msg.vector.x = u[0, 0]
            u_msg.vector.y = u[1, 0]

            self.datalog.log(u_msg, topic_name = "/u_log")
        #----------------------------------------------------------------
        # IMR_P2_T1_WHEEL_COMMANDS: Change the right and left wheel rates
        # here to produce twist, linear and rotational motion.

        #----------------------------------------------------------------              
        # IMR_P7_T1_STATIONARY: Set both wheel-rate commands to zero for
        # the stationary cognition experiments.  
        #----------------------------------------------------------------      

            wheel_speed_msg = Vector3Stamped()
            # wheel_speed_msg.vector.x = 2 * np.pi  # Right wheel 0.5 rev/s = 1*pi rad/s
            # wheel_speed_msg.vector.y = 1 * np.pi  # Left wheel 1 rev/s = 2*pi rad/s
            
            wheel_speed_msg.vector.x = q[0, 0]   # Right wheel
            wheel_speed_msg.vector.y = q[1, 0]   # Left wheel

            self.cmd_wheelrate_right = wheel_speed_msg.vector.x
            self.cmd_wheelrate_left = wheel_speed_msg.vector.y
        ################################################################################
        # > Act < #
        ################################################################################        
        # Send commands to the robot        
            if self.stop_flag == False: self.wheel_speed_pub.publish(wheel_speed_msg)
            self.datalog.log(wheel_speed_msg, topic_name="/wheel_speeds_cmd")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--time",
        type=float,
        default=-1,
        help="Time to run an experiment for. If negative, run forever.",
    )
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="Run in simulation mode. Defaults to False",
    )

    args = parser.parse_args()

    laptop_pilot = LaptopPilot(args.simulation)
    laptop_pilot.run(args.time)

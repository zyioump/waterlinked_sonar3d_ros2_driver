#!/usr/bin/env python3

import collections
import dataclasses
import ipaddress
import json
import math
import os
import socket
import time

from ament_index_python.packages import get_package_share_directory
import cv2 as cv
import numpy as np
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import Updater
import rclpy
import requests
import wlsonar
import wlsonar.range_image_protocol as rip
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage, Image, Imu, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, Header
from roller_interfaces.srv import GetFloat64, SetFloat64, StringTrigger
from std_srvs.srv import Trigger
import yaml

# Errors raised by the wlsonar HTTP client. RuntimeError is raised by the
# Sonar3D constructor when the sonar cannot be reached, VersionException by a
# request the sonar release does not support.
SONAR_ERRORS = (
    requests.exceptions.RequestException,
    RuntimeError,
    ValueError,
    KeyError,
    wlsonar.VersionException,
    wlsonar.ForceSyncAlreadyOngoing,
)


class Sonar3d_driver(Node):
    DOWNSAMPLING = 1
    THRESHOLD = 0

    def __init__(self):
        super().__init__("sonar3d_driver")

        self.declare_parameter("sonar.ip", "192.168.2.199")
        self.declare_parameter("health.check_interval", 3.0)
        self.declare_parameter("health.request_timeout", 1.0)
        self.declare_parameter("ntp.sync_timeout", 5.0)
        # window of the pointcloud rate in /diagnostics (shown by the UI) [s]
        self.declare_parameter("diagnostics.rate_window", 5.0)
        self.declare_parameter(
            "config_file",
            os.path.join(get_package_share_directory("sonar3d_driver"), "config", "sonar3d.yaml"),
        )

        self.sonar_ip = self.get_parameter("sonar.ip").value
        self.config_file = self.get_parameter("config_file").value
        self.health_check_interval = self.get_parameter(
            "health.check_interval"
        ).value
        self.health_request_timeout = self.get_parameter(
            "health.request_timeout"
        ).value
        self.ntp_sync_timeout = self.get_parameter("ntp.sync_timeout").value
        self.rate_window = self.get_parameter("diagnostics.rate_window").value
        # publication times of the pointclouds over the rate window, monotonic [s]
        self.pointcloud_times = collections.deque()
        # Created lazily so the driver can start while the sonar is down
        self.sonar = None

        # sonar state from the health check and the packets, None until known
        self.sonar_available = None
        self.time_synced = None
        # the NTP server the sonar time is synchronized to
        self.time_synced_to = None
        self.acoustics_enabled = None
        # [m/s], 0 when computed by the sonar from the salinity ("salt" or "fresh") and the water
        # temperature
        self.speed_of_sound = None
        self.salinity = None
        self.protocol = None
        self.desired_acoustics_enabled = None

        self.range_pub = self.create_publisher(Image, "sonar3d/range", 1)
        self.range_ui_pub = self.create_publisher(
            CompressedImage, "sonar3d/range/ui/compressed", 1
        )
        self.int_pub = self.create_publisher(Image, "sonar3d/intensity", 1)
        self.int_ui_pub = self.create_publisher(
            CompressedImage, "sonar3d/intensity/ui/compressed", 1
        )
        self.range_int_pub = self.create_publisher(Image, "sonar3d/range_intensity", 1)
        self.pointcloud_pub = self.create_publisher(
            PointCloud2, "sonar3d/pointcloud", 1
        )
        # IMU samples arrive in batches, keep enough history for a whole batch
        self.imu_pub = self.create_publisher(Imu, "sonar3d/imu", 100)
        # range setting of the sonar [m], the maximum of the range image colormap:
        # latched, published when it changes
        self.max_range_pub = self.create_publisher(
            Float32,
            "sonar3d/max_range",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        self.start_srv = self.create_service(Trigger, "sonar3d/acoustics/start", self.start_sonar)
        self.stop_srv = self.create_service(Trigger, "sonar3d/acoustics/stop", self.stop_sonar)
        self.status_srv = self.create_service(
            Trigger, "sonar3d/status/get", self.get_status
        )
        self.ip_srv = self.create_service(
            Trigger, "sonar3d/ip/get", self.get_sonar_ip
        )
        self.set_ip_srv = self.create_service(
            StringTrigger, "sonar3d/ip/apply", self.set_sonar_ip
        )
        self.get_ntp_srv = self.create_service(
            Trigger, "sonar3d/ntp/get", self.get_ntp
        )
        self.set_ntp_srv = self.create_service(
            StringTrigger, "sonar3d/ntp/apply", self.set_ntp
        )
        self.sync_ntp_srv = self.create_service(
            Trigger, "sonar3d/ntp/sync", self.sync_ntp
        )
        self.get_speed_of_sound_srv = self.create_service(
            GetFloat64, "sonar3d/speed_of_sound/get", self.get_speed_of_sound
        )
        self.set_speed_of_sound_srv = self.create_service(
            SetFloat64, "sonar3d/speed_of_sound/apply", self.set_speed_of_sound
        )
        self.get_salinity_srv = self.create_service(
            Trigger, "sonar3d/salinity/get", self.get_salinity
        )
        self.set_salinity_srv = self.create_service(
            StringTrigger, "sonar3d/salinity/apply", self.set_salinity
        )

        self.bridge = CvBridge()
        self.timer = self.create_timer(0.01, self.loop)
        self.health_timer = self.create_timer(
            self.health_check_interval,
            self.check_health,
        )

        self.interface_ip, self.sock = self.open_socket(self.sonar_ip)

        self.image_sync = []
        # range setting of the sonar [m], from the images, None until the first one
        self.MAX_RANGE = None

        # /diagnostics, statuses named "<node name>: <task>"
        self.diagnostics = Updater(self)
        self.diagnostics.setHardwareID("sonar3d")
        self.diagnostics.add("connection", self.connection_diagnostic)
        self.diagnostics.add("acoustics", self.acoustics_diagnostic)
        self.diagnostics.add("time sync", self.time_sync_diagnostic)
        self.diagnostics.add("protocol", self.protocol_diagnostic)
        self.diagnostics.add("rate", self.rate_diagnostic)

        self.get_logger().info(
            f"Sonar3d driver started for {self.sonar_ip} "
            f"via interface {self.interface_ip}"
        )

    def pointcloud_rate(self):
        """Pointclouds published per second over the rate window, 0 with less than two."""
        now = time.monotonic()
        times = self.pointcloud_times
        while times and now - times[0] > self.rate_window:
            times.popleft()
        if len(times) < 2 or times[-1] == times[0]:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def rate_diagnostic(self, status):
        # pointclouds published, "<rate> Hz" read by the UI; 0 when the sonar is stopped is not
        # a fault, the connection status says why
        status.summary(DiagnosticStatus.OK, f"{self.pointcloud_rate():.1f} Hz")
        return status

    def get_interface_ip(self, peer_ip):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route_sock:
                route_sock.connect((peer_ip, wlsonar.DEFAULT_MCAST_PORT))
                return route_sock.getsockname()[0]
        except OSError as exc:
            self.get_logger().error(
                f"Could not determine local interface IP for sonar: {exc}"
            )
            raise RuntimeError("Sonar3d is not available") from None

    def open_socket(self, sonar_ip):
        """The interface IP that reaches the sonar, and the multicast socket on it."""
        interface_ip = self.get_interface_ip(sonar_ip)
        sock = wlsonar.open_sonar_udp_multicast_socket(iface_ip=interface_ip)
        sock.settimeout(0.2)
        return interface_ip, sock

    def get_sonar(self):
        if self.sonar is None:
            sonar = wlsonar.Sonar3D(
                self.sonar_ip, timeout=self.health_request_timeout
            )
            # Send images to the multicast group the driver listens on
            sonar.set_udp_multicast()
            self.get_logger().info("Set Sonar3d UDP output to multicast")
            # The route to the sonar may have changed while it was unreachable (e.g. its link was
            # down at startup): listen on the interface that reaches it now
            interface_ip, sock = self.open_socket(self.sonar_ip)
            self.sock.close()
            self.interface_ip, self.sock = interface_ip, sock
            self.get_logger().info(f"Listening to Sonar3d images via interface {interface_ip}")
            self.sonar = sonar
        return self.sonar

    def set_acoustics(self, value):
        self.get_sonar().set_acoustics_enabled(value)

    def set_state(self, **state):
        """Update the sonar state, the diagnostics at once if it changed."""
        changed = any(getattr(self, name) != value for name, value in state.items())
        for name, value in state.items():
            setattr(self, name, value)
        if changed:
            self.diagnostics.force_update()

    def connection_diagnostic(self, status):
        if self.sonar_available is None:
            status.summary(DiagnosticStatus.WARN, "not checked yet")
        elif self.sonar_available:
            status.summary(DiagnosticStatus.OK, "connected")
        else:
            status.summary(DiagnosticStatus.ERROR, "not available")
        status.add("ip", self.sonar_ip)
        return status

    def acoustics_diagnostic(self, status):
        # the desired state, applied by the health check when the sonar is available
        desired = "enabled" if self.desired_acoustics_enabled else "disabled"
        actual = (
            "unknown" if self.acoustics_enabled is None
            else "enabled" if self.acoustics_enabled else "disabled"
        )
        mismatch = actual not in ("unknown", desired)
        status.summary(DiagnosticStatus.WARN if mismatch else DiagnosticStatus.OK, "")
        status.add("desired", desired)
        status.add("actual", actual)
        status.add("speed of sound", self.speed_of_sound_text())
        return status

    def speed_of_sound_text(self):
        """The speed of sound in m/s, or automatic with the water of its preset."""
        if self.speed_of_sound is None:
            return "unknown"
        if self.speed_of_sound != 0:
            return f"{self.speed_of_sound} m/s"
        if self.salinity is None:
            return "automatic"
        return f"automatic ({self.salinity} water)"

    def time_sync_diagnostic(self, status):
        if self.time_synced is None:
            status.summary(DiagnosticStatus.STALE, "unknown")
        elif self.time_synced:
            status.summary(DiagnosticStatus.OK, "synchronized")
        else:
            status.summary(DiagnosticStatus.ERROR, "not synchronized")
        if self.time_synced:
            status.add("server", self.time_synced_to)
        return status

    def protocol_diagnostic(self, status):
        if self.protocol is None:
            status.summary(DiagnosticStatus.OK, "no data yet")
        elif self.protocol == rip.ProtocolVersion.RIP1:
            status.summary(DiagnosticStatus.WARN, "RIP1 is deprecated")
        else:
            status.summary(DiagnosticStatus.OK, self.protocol.name)
        return status

    def check_health(self):
        # logged when the connection changes, the diagnostics carry the current state
        try:
            self.get_sonar().get_status()
            if self.sonar_available is False:
                self.get_logger().info("Sonar3d is available")
            self.set_state(sonar_available=True)
        except SONAR_ERRORS as exc:
            if self.sonar_available is not False:
                self.get_logger().error(f"Sonar3d status request failed: {exc}")
            # Recreate the client on recovery to refresh the sonar version
            self.sonar = None
            self.set_state(
                sonar_available=False, time_synced=None, time_synced_to=None,
                acoustics_enabled=None, speed_of_sound=None, salinity=None,
            )
            return

        try:
            time_status = self.sonar.get_time_status()
            if not isinstance(time_status.ntp_synced, bool):
                raise ValueError("invalid time status response")
            self.set_state(
                time_synced=time_status.ntp_synced,
                time_synced_to=time_status.ntp_synced_to,
            )
        except SONAR_ERRORS as exc:
            self.get_logger().error(
                f"Sonar3d time status request failed: {exc}"
            )

        try:
            self.set_state(
                speed_of_sound=self.sonar.get_speed_of_sound(),
                salinity=self.sonar.get_salinity(),
            )
        except SONAR_ERRORS as exc:
            self.get_logger().error(
                f"Sonar3d speed of sound request failed: {exc}"
            )

        self.ensure_imu_output()

        try:
            acoustics_enabled = self.sonar.get_acoustics_enabled()
        except SONAR_ERRORS as exc:
            self.get_logger().error(
                f"Sonar3d acoustics status request failed: {exc}"
            )
            return

        if self.desired_acoustics_enabled is None:
            self.desired_acoustics_enabled = acoustics_enabled

        if self.desired_acoustics_enabled and not acoustics_enabled:
            try:
                self.set_acoustics(True)
                acoustics_enabled = True
                self.get_logger().info(
                    "Re-enabled Sonar3d acoustics after sonar restart"
                )
            except SONAR_ERRORS as exc:
                self.get_logger().error(
                    f"Failed to re-enable Sonar3d acoustics: {exc}"
                )

        if self.desired_acoustics_enabled is False and acoustics_enabled:
            try:
                self.set_acoustics(False)
                acoustics_enabled = False
                self.get_logger().info(
                    "Disabled Sonar3d acoustics after sonar restart"
                )
            except SONAR_ERRORS as exc:
                self.get_logger().error(
                    f"Failed to disable Sonar3d acoustics: {exc}"
                )

        self.set_state(acoustics_enabled=acoustics_enabled)

    def ensure_imu_output(self):
        try:
            if not self.sonar.get_output_imu_batch_enabled():
                self.sonar.set_output_imu_batch_enabled(True)
                self.get_logger().info("Enabled Sonar3d IMU output")
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to enable Sonar3d IMU output: {exc}")

    def start_sonar(self, req, res):
        self.get_logger().info("Start pinging")
        # applied by the health check if the sonar is not available
        self.set_state(desired_acoustics_enabled=True)
        try:
            self.set_acoustics(True)
            res.success = True
            self.set_state(acoustics_enabled=True)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to start Sonar3d acoustics: {exc}")
            res.success = False
            res.message = (
                "Sonar3d is not available: the acoustics will be enabled when it is connected"
            )
        return res

    def stop_sonar(self, req, res):
        self.get_logger().info("Stop pinging")
        # applied by the health check if the sonar is not available
        self.set_state(desired_acoustics_enabled=False)
        try:
            self.set_acoustics(False)
            res.success = True
            self.set_state(acoustics_enabled=False)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to stop Sonar3d acoustics: {exc}")
            res.success = False
            res.message = (
                "Sonar3d is not available: the acoustics will be disabled when it is connected"
            )
        return res

    def get_status(self, req, res):
        try:
            status = self.get_sonar().get_status()
            res.success = True
            res.message = json.dumps(dataclasses.asdict(status), indent=2)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Sonar3d status request failed: {exc}")
            res.success = False
            res.message = "Sonar3d is not available"
        return res

    def get_sonar_ip(self, req, res):
        res.success = True
        res.message = self.sonar_ip
        return res

    def set_sonar_ip(self, req, res):
        """Point the driver to another sonar IP, saved in the config file."""
        try:
            sonar_ip = str(ipaddress.IPv4Address(req.data.strip()))
        except ipaddress.AddressValueError:
            res.success = False
            res.message = f'Invalid IP address "{req.data}"'
            return res
        try:
            interface_ip, sock = self.open_socket(sonar_ip)
        except (RuntimeError, OSError) as exc:
            res.success = False
            res.message = f"Cannot listen to {sonar_ip}, IP unchanged: {exc}"
            return res

        self.sock.close()
        self.sock = sock
        self.interface_ip = interface_ip
        self.sonar_ip = sonar_ip
        self.set_parameters([Parameter("sonar.ip", value=sonar_ip)])
        # a new client and state from the next health check
        self.sonar = None
        self.image_sync = []
        self.set_state(
            sonar_available=None, time_synced=None, time_synced_to=None,
            acoustics_enabled=None, speed_of_sound=None, salinity=None, protocol=None,
        )
        # the ip of the connection diagnostic
        self.diagnostics.force_update()

        with open(self.config_file, "r") as f:
            config = yaml.safe_load(f)
        config[self.get_name()]["ros__parameters"]["sonar.ip"] = sonar_ip
        with open(self.config_file, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        res.success = True
        res.message = (
            f"Sonar3d IP set to {sonar_ip} via interface {interface_ip}, "
            f"saved to {self.config_file}"
        )
        self.get_logger().info(res.message)
        return res

    def get_ntp(self, req, res):
        """The NTP server configured on the sonar, or "auto"."""
        try:
            res.message = self.get_sonar().get_time_ntp().ntp_address
            res.success = True
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Sonar3d NTP request failed: {exc}")
            res.success = False
            res.message = f"Sonar3d NTP request failed: {exc}"
        return res

    def set_ntp(self, req, res):
        """Set the NTP server of the sonar, an address or "auto": stored by the sonar."""
        address = req.data.strip()
        if not address:
            res.success = False
            res.message = "Empty NTP server"
            return res
        try:
            self.get_sonar().set_time_ntp(wlsonar.NTPConfiguration(ntp_address=address))
            res.success = True
            res.message = f'Sonar3d NTP server set to "{address}"'
            self.get_logger().info(res.message)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to set the Sonar3d NTP server: {exc}")
            res.success = False
            res.message = f"Failed to set the Sonar3d NTP server: {exc}"
        return res

    def sync_ntp(self, req, res):
        """Synchronize the sonar time now. Blocks the driver up to ntp.sync_timeout."""
        try:
            response = self.get_sonar().force_sync_ntp(self.ntp_sync_timeout)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Sonar3d time sync failed: {exc}")
            res.success = False
            res.message = f"Sonar3d time sync failed: {exc}"
            return res
        self.set_state(
            time_synced=response.status.ntp_synced,
            time_synced_to=response.status.ntp_synced_to,
        )
        res.success = response.success
        res.message = (
            f"Sonar3d time synchronized to {response.status.ntp_synced_to}"
            if response.success else f"Sonar3d time sync failed: {response.message}"
        )
        self.get_logger().info(res.message)
        return res

    def get_speed_of_sound(self, req, res):
        """The speed of sound of the sonar [m/s], 0 when computed from the salinity."""
        try:
            res.data = self.get_sonar().get_speed_of_sound()
            res.success = True
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Sonar3d speed of sound request failed: {exc}")
            res.success = False
            res.message = f"Sonar3d speed of sound request failed: {exc}"
        return res

    def set_speed_of_sound(self, req, res):
        """Set the speed of sound of the sonar [m/s], 0 to compute it from the salinity."""
        speed = req.data
        try:
            self.get_sonar().set_speed_of_sound(speed)
            self.set_state(speed_of_sound=speed)
            res.success = True
            res.message = (
                "Sonar3d speed of sound set to automatic" if speed == 0
                else f"Sonar3d speed of sound set to {speed} m/s"
            )
            self.get_logger().info(res.message)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to set the Sonar3d speed of sound: {exc}")
            res.success = False
            res.message = f"Failed to set the Sonar3d speed of sound: {exc}"
        return res

    def get_salinity(self, req, res):
        """The salinity of the automatic speed of sound: salt or fresh."""
        try:
            res.message = self.get_sonar().get_salinity()
            res.success = True
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Sonar3d salinity request failed: {exc}")
            res.success = False
            res.message = f"Sonar3d salinity request failed: {exc}"
        return res

    def set_salinity(self, req, res):
        """Set the salinity of the automatic speed of sound: salt or fresh."""
        salinity = req.data.strip()
        if salinity not in ("salt", "fresh"):
            res.success = False
            res.message = f'Invalid salinity "{req.data}": salt or fresh'
            return res
        try:
            self.get_sonar().set_salinity(salinity)
            self.set_state(salinity=salinity)
            res.success = True
            res.message = f"Sonar3d salinity set to {salinity} water"
            self.get_logger().info(res.message)
        except SONAR_ERRORS as exc:
            self.get_logger().error(f"Failed to set the Sonar3d salinity: {exc}")
            res.success = False
            res.message = f"Failed to set the Sonar3d salinity: {exc}"
        return res

    def to_np(self, img_obj, dtype):
        img = np.array(list(img_obj.image_pixel_data), dtype=dtype)
        img = img.reshape((img_obj.height, img_obj.width))
        return np.flip(img, 0)

    def pair2pc(self, range_img, int_img):
        range_img = np.flip(range_img, 1)
        int_img = np.flip(int_img, 1)
        pc = []
        for i in range(0, range_img.shape[0], self.DOWNSAMPLING):
            for j in range(0, range_img.shape[1], self.DOWNSAMPLING):
                radius = range_img[i, j]
                if radius == 0:
                    continue
                if int_img[i, j] < self.THRESHOLD:
                    continue
                yaw = (j / (range_img.shape[1] - 1)) * self.HFOV - (self.HFOV / 2)
                pitch = (i / (range_img.shape[0] - 1)) * self.VFOV - (self.VFOV / 2)
                x = radius * math.cos(pitch) * math.cos(yaw)
                y = radius * math.cos(pitch) * math.sin(yaw)
                z = -radius * math.sin(pitch)
                pc.append((x, y, z, int_img[i, j]))

        header = self.get_header()

        if len(pc) == 0:
            msg = PointCloud2()
            msg.header = header
            return msg

        pc = np.array(pc)

        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(
                name="intensity", offset=12, datatype=PointField.FLOAT32, count=1
            ),
        ]

        msg = point_cloud2.create_cloud(header, fields, pc)

        return msg

    def get_header(self):
        # The timestamp in the soanr3d msg is not sync by chrony
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "sonar3d"
        return header

    def loop(self):
        try:
            data, address = self.sock.recvfrom(wlsonar.UDP_MAX_DATAGRAM_SIZE)
        except TimeoutError:
            return
        if address[0] != self.sonar_ip:
            return

        try:
            msg_obj = rip.unpackb(data)
        except rip.UnknownProtobufTypeError:
            # The sonar also sends undocumented internal messages
            return
        except ValueError as exc:
            self.get_logger().warning(f"Invalid Sonar3d packet: {exc}")
            return

        if data[:4] == rip.ProtocolVersion.RIP1.bytes():
            self.get_logger().warning(
                "Sonar3d is sending RIP1 packets, RIP1 is deprecated", once=True
            )
            self.set_state(protocol=rip.ProtocolVersion.RIP1)
        elif data[:4] == rip.ProtocolVersion.RIP2.bytes():
            self.set_state(protocol=rip.ProtocolVersion.RIP2)

        if isinstance(msg_obj, rip.ImuBatch):
            self.publish_imu_batch(msg_obj)
            return

        if not isinstance(msg_obj, (rip.BitmapImageGreyscale8, rip.RangeImage)):
            return

        self.HFOV = math.radians(msg_obj.fov_horizontal)
        self.VFOV = math.radians(msg_obj.fov_vertical)
        if msg_obj.range != self.MAX_RANGE:
            self.max_range_pub.publish(Float32(data=float(msg_obj.range)))
        self.MAX_RANGE = msg_obj.range

        if isinstance(msg_obj, rip.BitmapImageGreyscale8):
            img = self.to_np(msg_obj, np.uint8)
            self.publish_img(
                img, img, self.int_pub, self.int_ui_pub, msg_obj.header.timestamp
            )

            if len(self.image_sync) == 0:
                return
            if self.image_sync[0] == msg_obj.header.sequence_id:
                self.process_img_pair(self.image_sync[1], img, msg_obj.header.timestamp)

        elif isinstance(msg_obj, rip.RangeImage):
            img = self.to_np(msg_obj, np.uint32).astype(float)
            img *= msg_obj.image_pixel_scale
            self.publish_img(
                img,
                (255 * img / self.MAX_RANGE).astype(np.uint8),
                self.range_pub,
                self.range_ui_pub,
                msg_obj.header.timestamp,
            )

            # Range message are received first
            self.image_sync = [msg_obj.header.sequence_id, img]

    def process_img_pair(self, range_img, int_img, timestamp):
        pc = self.pair2pc(range_img, int_img)
        pc.header.stamp.sec = timestamp.seconds
        pc.header.stamp.nanosec = timestamp.nanos
        self.pointcloud_pub.publish(pc)
        self.pointcloud_times.append(time.monotonic())
        self.pointcloud_rate()  # drops the old times while no diagnostics are sent

        new_shape = list(range_img.shape)
        new_shape.append(1)

        range_int_img = np.concatenate(
            (
                range_img.reshape(new_shape),
                int_img.reshape(new_shape),
                np.zeros(new_shape),
            ),
            axis=2,
        )
        msg = self.bridge.cv2_to_imgmsg(range_int_img)
        msg.header = pc.header

        self.range_int_pub.publish(msg)

    def publish_img(self, img, img_ui, pub, pub_ui, timestamp):
        msg = self.bridge.cv2_to_imgmsg(img)
        msg.header = self.get_header()
        msg.header.stamp.sec = timestamp.seconds
        msg.header.stamp.nanosec = timestamp.nanos
        img_ui = cv.applyColorMap(img_ui, cv.COLORMAP_JET)
        img_ui[img == 0] = (0, 0, 0)
        img_ui = cv.resize(
            img_ui, (int(img_ui.shape[1] * self.HFOV / self.VFOV), img_ui.shape[1])
        )
        msg_ui = self.bridge.cv2_to_compressed_imgmsg(img_ui)
        msg_ui.header = msg.header
        msg_ui.header.stamp.sec = timestamp.seconds
        msg_ui.header.stamp.nanosec = timestamp.nanos
        pub.publish(msg)
        pub_ui.publish(msg_ui)

    def publish_imu_batch(self, batch):
        if (
            len(batch.timestamp) != batch.samples
            or len(batch.specific_force) != 3 * batch.samples
            or len(batch.rate_of_turn) != 3 * batch.samples
        ):
            self.get_logger().warning(
                f"Invalid Sonar3d IMU batch {batch.batch_sequence_id}"
            )
            return

        for k in range(batch.samples):
            msg = Imu()
            msg.header = self.get_header()
            msg.header.stamp.sec = batch.timestamp[k].seconds
            msg.header.stamp.nanosec = batch.timestamp[k].nanos
            # The sonar does not provide orientation (REP 145)
            msg.orientation_covariance[0] = -1.0
            # Rotate 180 deg about x: sonar IMU is z down, ROS is z up
            fx, fy, fz = batch.specific_force[3 * k : 3 * k + 3]
            msg.linear_acceleration.x = fx
            msg.linear_acceleration.y = -fy
            msg.linear_acceleration.z = -fz
            wx, wy, wz = batch.rate_of_turn[3 * k : 3 * k + 3]
            msg.angular_velocity.x = wx
            msg.angular_velocity.y = -wy
            msg.angular_velocity.z = -wz
            self.imu_pub.publish(msg)

    def __del__(self):
        if hasattr(self, "sock"):
            self.sock.close()


def main(args=None):
    rclpy.init(args=args)
    driver = Sonar3d_driver()

    try:
        rclpy.spin(driver)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    # No pinging once the software is closed
    try:
        driver.set_acoustics(False)
        driver.get_logger().info("Stopped Sonar3d acoustics on exit")
    except SONAR_ERRORS as exc:
        driver.get_logger().error(f"Failed to stop Sonar3d acoustics on exit: {exc}")

    driver.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

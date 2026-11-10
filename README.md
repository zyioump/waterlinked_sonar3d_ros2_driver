# Waterlinked Sonar3d driver

The driver uses Water Linked's [wlsonar](https://github.com/waterlinked/wlsonar) library,
which is not available through rosdep. Install it with pip before running the driver:

```bash
pip install wlsonar
```

wlsonar requires protobuf >= 6.33.2, which is newer than the version shipped with
Ubuntu/ROS, so pip will install a newer protobuf alongside it.

Then start the driver and enable accoustics:
```bash
ros2 run sonar3d_driver sonar3d_driver
ros2 service call /sonar3d/acoustics/start std_srvs/srv/Trigger {}
```

Point the driver to another sonar IP, saved in its `config_file` parameter file (by default the
`config/sonar3d.yaml` of the package):
```bash
ros2 service call /sonar3d/ip/apply roller_interfaces/srv/StringTrigger "{data: 192.168.2.42}"
```

Set the NTP server of the sonar (an address or `auto`, stored by the sonar), and synchronize its
time now:
```bash
ros2 service call /sonar3d/ntp/get std_srvs/srv/Trigger
ros2 service call /sonar3d/ntp/apply roller_interfaces/srv/StringTrigger "{data: 192.168.2.1}"
ros2 service call /sonar3d/ntp/sync std_srvs/srv/Trigger
```

Get and set the speed of sound of the sonar [m/s]; 0 makes the sonar compute it from the
salinity (salt or fresh water) and the water temperature:
```bash
ros2 service call /sonar3d/speed_of_sound/get roller_interfaces/srv/GetFloat64
ros2 service call /sonar3d/speed_of_sound/apply roller_interfaces/srv/SetFloat64 "{data: 1481.0}"
ros2 service call /sonar3d/salinity/get std_srvs/srv/Trigger
ros2 service call /sonar3d/salinity/apply roller_interfaces/srv/StringTrigger "{data: salt}"
```

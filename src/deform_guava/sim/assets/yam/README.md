# I2RT YAM

`yam_linear_4310.xml`, `assets/` and `LICENSE` are `i2rt_yam` from
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) at commit
`c78175e250ba36b0c131b8886bdce64eb77bb22a`, unchanged: the YAM arm with the linear_4310 gripper (MIT, I2RT Robotics).
`sim/yam.py` loads the MJCF into Genesis with a few edits made at load time (finger range, IPC finger pads).

`yam.urdf` is the arm chain of that MJCF, from the base body `arm` to `link_6`, as a URDF for `sim/kinematics.py`:
the joint origins, axes and ranges, the actuator force ranges as effort limits, the inertials and the visual meshes.
It has no gripper joints or collision geometry, and no velocity limits (the MJCF gives none). Its forward kinematics
match the MJCF's to 1e-10 m.

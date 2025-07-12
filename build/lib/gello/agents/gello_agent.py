import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from gello.agents.agent import Agent
from gello.robots.dynamixel import DynamixelRobot


@dataclass
class DynamixelRobotConfig:
    joint_ids: Sequence[int]
    """The joint ids of GELLO (not including the gripper). Usually (1, 2, 3 ...)."""

    joint_offsets: Sequence[float]
    """The joint offsets of GELLO. There needs to be a joint offset for each joint_id and should be a multiple of pi/2."""

    joint_signs: Sequence[int]
    """The joint signs of GELLO. There needs to be a joint sign for each joint_id and should be either 1 or -1.

    This will be different for each arm design. Reference the examples below for the correct signs for your robot.
    """

    gripper_config: Tuple[int, float, float]
    """The gripper config of GELLO. This is a tuple of (gripper_joint_id, degrees in open_position, degrees in closed_position)."""

    def __post_init__(self):
        assert len(self.joint_ids) == len(self.joint_offsets)
        assert len(self.joint_ids) == len(self.joint_signs)

    def make_robot(
        self, port: str = "/dev/ttyUSB0", start_joints: Optional[np.ndarray] = None
    ) -> DynamixelRobot:
        return DynamixelRobot(
            joint_ids=self.joint_ids,
            joint_offsets=list(self.joint_offsets),
            real=True,
            joint_signs=list(self.joint_signs),
            port=port,
            gripper_config=self.gripper_config,
            start_joints=start_joints,
        )


# ################################################################### #
# ##############               参数已更新               ############## #
# ################################################################### #
PORT_CONFIG_MAP: Dict[str, DynamixelRobotConfig] = {
    "/dev/ttyUSB0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        # Values from script output:
        # best offsets               :  ['4.712', '4.712', '3.142', '3.142', '6.283', '1.571']
        # best offsets function of pi: [3*np.pi/2, 3*np.pi/2, 2*np.pi/2, 2*np.pi/2, 4*np.pi/2, 1*np.pi/2 ]
        joint_offsets=(
            3 * np.pi / 2,  # 4.712 - UPDATED
            3 * np.pi / 2,  # 4.712
            2 * np.pi / 2,  # 3.142 (np.pi)
            2 * np.pi / 2,  # 3.142 (np.pi)
            4 * np.pi / 2,  # 6.283 (2*np.pi)
            1 * np.pi / 2,  # 1.571 (np.pi/2)
        ),
        # joint_signs from script: --joint-signs 1 1 -1 1 1 1
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(
            7,  # Gripper joint ID
            # Values from script output:
            # gripper open (degrees)        296.8703125
            # gripper close (degrees)       255.0703125
            296.8703125,  # gripper open (degrees) - UPDATED
            255.0703125,  # gripper close (degrees) - UPDATED
        ),
    ),
}


class GelloAgent(Agent):
    def __init__(
        self,
        port: str,
        dynamixel_config: Optional[DynamixelRobotConfig] = None,
        start_joints: Optional[np.ndarray] = None,
    ):
        if dynamixel_config is not None:
            self._robot = dynamixel_config.make_robot(
                port=port, start_joints=start_joints
            )
        else:
            assert os.path.exists(port), f"Port {port} does not exist"
            assert port in PORT_CONFIG_MAP, f"Port {port} not in config map"
            config = PORT_CONFIG_MAP[port]
            self._robot = config.make_robot(port=port, start_joints=start_joints)

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        return self._robot.get_joint_state()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
迁移后的馈线组 bundle 集成测试。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DN_ROOT = PROJECT_ROOT / "DN_Maintenance"
if str(DN_ROOT) not in sys.path:
    sys.path.insert(0, str(DN_ROOT))

from main_application import MaintenanceTaskSystem
from task_env_yantian import GridMaintenanceEnvYantian, generate_yantian_maintenance_tasks
from utils.data_utils import load_network_data


class TestFeederGroupMigration(unittest.TestCase):
    """验证新馈线组 bundle 与现有编排链路兼容。"""

    @classmethod
    def setUpClass(cls):
        cls.bundle_dir = PROJECT_ROOT / "data" / "converted_feeder_groups" / "馈线组1"
        if not cls.bundle_dir.exists():
            raise unittest.SkipTest(f"缺少测试 bundle: {cls.bundle_dir}")

    def test_load_network_data_from_generic_bundle(self):
        net, feeders, feeder_map, inter_feeder_switch_map, load_data = load_network_data(str(self.bundle_dir))

        self.assertIsNotNone(net)
        self.assertGreater(len(net.bus), 0)
        self.assertGreater(len(net.line), 0)
        self.assertIsInstance(feeders, list)
        self.assertGreater(len(feeders), 0)
        self.assertIsInstance(feeder_map, dict)
        self.assertIsInstance(inter_feeder_switch_map, dict)
        self.assertIsInstance(load_data, dict)

    def test_task_env_initializes_with_generic_bundle(self):
        net, feeders, feeder_map, _, _ = load_network_data(str(self.bundle_dir))
        tasks = generate_yantian_maintenance_tasks(
            net,
            feeders,
            feeder_map,
            n_nodes=2,
            n_single_lines=0,
            n_single_switches=0,
        )

        env = GridMaintenanceEnvYantian(data_dir=str(self.bundle_dir), initial_tasks=tasks)
        self.assertGreater(env.agent_num, 0)
        self.assertEqual(len(env.tasks), len(tasks))

    def test_maintenance_system_can_skip_llm_for_batch_mode(self):
        system = MaintenanceTaskSystem(str(self.bundle_dir), enable_llm=False)
        self.assertIsNone(system.llm_service)

        tasks = system.generate_tasks(
            n_nodes=1,
            n_lines=1,
            n_switches=1,
            start_date="2025-05-01",
            planning_horizon_days=30,
        )
        self.assertEqual(len(tasks), 3)


if __name__ == "__main__":
    unittest.main()

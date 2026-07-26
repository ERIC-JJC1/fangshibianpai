#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配电网检修任务编排多智能体强化学习训练脚本
基于盐田区402数据的训练架构
"""

import datetime
import os
import sys
import yaml
import torch as th
import numpy as np
import random
from types import SimpleNamespace as SN

# 抑制PyTorch警告
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# 添加项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, '../pymarl2/src'))

class DNTrainingWorkflow:
    """配电网检修任务编排训练工作流"""
    
    def __init__(self, config_path):
        """初始化训练工作流"""
        self.config_path = config_path
        self.config = None
        self.config_obj = None
        self.logger = None
        self.env = None
        self.buffer = None
        self.mac = None
        self.runner = None
        self.learner = None
        self.device = None
    
    def load_config(self):
        """加载配置文件"""
        print(f"加载配置文件: {self.config_path}")
        
        if not os.path.exists(self.config_path):
            print(f"配置文件不存在: {self.config_path}")
            sys.exit(1)
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            print("配置文件加载成功")
        except Exception as e:
            print(f"读取配置文件失败: {e}")
            sys.exit(1)
        
        # 验证关键配置
        required_fields = ['env']
        for field in required_fields:
            if field not in self.config:
                print(f"错误：配置文件中缺少必需字段 '{field}'")
                sys.exit(1)
        
        # 将字典转换为SimpleNamespace对象
        self.config_obj = SN()
        for key, value in self.config.items():
            setattr(self.config_obj, key, value)
    
    def setup_logger(self):
        """设置日志"""
        import logging
        logging.basicConfig(
            level=logging.INFO,
            format='[%(levelname)s %(asctime)s] %(name)s %(message)s',
            datefmt='%H:%M:%S'
        )
        console_logger = logging.getLogger("root")
        
        # 使用PyMARL的Logger类
        from utils.logging import Logger
        self.logger = Logger(console_logger)
        
        # 创建结果目录
        results_path = self.config.get('local_results_path', 'results/dn_maintenance')
        os.makedirs(results_path, exist_ok=True)
        self.config['local_results_path'] = results_path
        
        # 创建TensorBoard日志目录
        tb_logs_direc = os.path.join(results_path, "tb_logs")
        os.makedirs(tb_logs_direc, exist_ok=True)
        
        # 初始化TensorBoard
        if self.config.get("use_tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                writer = SummaryWriter(log_dir=tb_logs_direc)
                self.logger.tb_writer = writer
                print("TensorBoard初始化成功")
            except Exception as e:
                console_logger.warning(f"无法启动TensorBoard: {e}")
    
    def setup_device(self):
        """设置设备"""
        cuda_available = th.cuda.is_available()
        use_cuda = self.config.get('use_cuda', False) and cuda_available
        if use_cuda:
            # 选择第一个可用的GPU
            self.device = "cuda:0"
            setattr(self.config_obj, 'device', self.device)
            setattr(self.config_obj, 'use_cuda', use_cuda)
            
            print(f"使用设备: {self.device}")
            print(f"CUDA设备数量: {th.cuda.device_count()}")
            print(f"GPU名称: {th.cuda.get_device_name(0)}")
            print(f"GPU内存: {th.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            self.device = "cpu"
            setattr(self.config_obj, 'device', self.device)
            setattr(self.config_obj, 'use_cuda', use_cuda)
            
            print(f"使用设备: {self.device}")
    
    def set_seed(self):
        """设置随机种子"""
        seed = self.config.get('seed', 12345)
        random.seed(seed)
        np.random.seed(seed)
        th.manual_seed(seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(seed)
        print(f"设置随机种子: {seed}")
    
    def set_defaults(self):
        """设置默认参数"""
        required_defaults = {
            # 核心组件
            'agent_output_type': 'q',
            'action_selector': 'epsilon_greedy',
            'agent': 'rnn',
            'mac': 'basic_mac',
            'learner': 'q_learner',
            'mixer': 'qmix',
            'runner': 'episode',
            
            # 网络参数
            'hidden_dim': 64,
            'rnn_hidden_dim': 64,
            'mixing_embed_dim': 32,
            'hypernet_layers': 2,
            'hypernet_embed': 64,
            
            # 优化器参数
            'optimizer': 'adam',
            'lr': 0.0005,
            'critic_lr': 0.0005,
            'agent_lr': 0.0005,
            'mixer_lr': 0.0005,
            'optim_alpha': 0.99,
            'optim_eps': 0.00001,
            'optim_weight_decay': 0,
            'grad_norm_clip': 10,
            
            # 强化学习参数
            'gamma': 0.99,
            'td_lambda': 0.8,
            'double_q': True,
            'target_update_interval': 200,
            
            # 探索参数
            'epsilon_start': 1.0,
            'epsilon_finish': 0.05,
            'epsilon_anneal_time': 50000,
            'epsilon_decay': 'linear',
            'test_epsilon': 0.0,
            'evaluation_epsilon': 0.0,
            
            # 训练参数
            'batch_size': 32,
            'batch_size_run': 1,
            'buffer_size': 32000,
            'buffer_cpu_only': True,
            'learning_starts': 1000,
            'train_freq': 4,
            'train_batch_size': 32,
            'use_replay_buffer': True,
            'replay_buffer_size': 32000,
            
            # 观测参数
            'obs_last_action': True,
            'obs_agent_id': True,
            'obs_individual_obs': False,
            'obs_instead_of_state': False,
            'state_last_action': True,
            
            # 设备和路径参数
            'local_results_path': 'results',
            'unique_token': 'dn_maintenance_experiment',
            'label': 'dn_maintenance_qmix',
            'log_train_stats_t': -1,
            'log_eval_stats_t': -1,
            'last_log_T': 0,
            'model_save_time': 0,
            
            # 其他参数
            'num_workers': 1,
            'render': False,
            'record': False,
            'use_tensorboard': False,
            'save_replay': False,
            'test_greedy': True,
            'test_nepisode': 32,
            'test_interval': 10000,
            'log_interval': 2000,
            'runner_log_interval': 2000,
            'learner_log_interval': 2000,
            't_max': 2000000,
            'save_model': True,
            'save_model_interval': 100000,
            'checkpoint_path': '',
            'load_step': 0,
            'evaluate': False,
            'seed': 12345,
        }
        
        # 设置缺失的默认参数
        missing_params = []
        for param, default_value in required_defaults.items():
            if not hasattr(self.config_obj, param):
                setattr(self.config_obj, param, default_value)
                missing_params.append(param)
        
        if missing_params:
            print(f"设置了 {len(missing_params)} 个默认参数")
    
    def create_env(self):
        """创建环境"""
        import train_dn_maintenance
        env_REGISTRY = train_dn_maintenance.env_REGISTRY
        
        env_name = getattr(self.config_obj, 'env', 'dn_maintenance')
        if env_name not in env_REGISTRY:
            available_envs = list(env_REGISTRY.keys())
            print(f"环境 '{env_name}' 未注册！")
            print(f"可用环境: {available_envs}")
            sys.exit(1)
        
        print(f"创建环境: {env_name}")
        env_args = getattr(self.config_obj, 'env_args', {})
        print(f"环境参数: {env_args}")
        
        try:
            self.env = env_REGISTRY[env_name](**env_args)
            print("环境创建成功")
        except Exception as e:
            print(f"环境创建失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        
        # 获取环境信息并更新配置
        env_info = self.env.get_env_info()
        for key, value in env_info.items():
            setattr(self.config_obj, key, value)
        
        print(f"环境信息: {env_info}")

    def create_buffer(self):
        """创建经验回放缓冲区"""
        from components.episode_buffer import ReplayBuffer
        from components.transforms import OneHot
        
        # 设置数据格式
        scheme = {
            "state": {"vshape": self.config_obj.state_shape},
            "obs": {"vshape": self.config_obj.obs_shape, "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "avail_actions": {"vshape": (self.config_obj.n_actions,), "group": "agents", "dtype": th.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
        }
        
        groups = {"agents": self.config_obj.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=self.config_obj.n_actions)])}
        
        # 创建缓冲区
        buffer_size = getattr(self.config_obj, 'buffer_size', 32000)
        buffer_cpu_only = getattr(self.config_obj, 'buffer_cpu_only', True)
        
        # 创建一个scheme的副本，避免修改原始scheme
        buffer_scheme = scheme.copy()
        self.buffer = ReplayBuffer(
            buffer_scheme, groups, buffer_size, 
            self.config_obj.episode_limit + 1,
            preprocess=preprocess,
            device="cpu" if buffer_cpu_only else self.device
        )
        
        # 保存原始scheme供runner使用
        self.scheme = scheme
        
        print(f"缓冲区创建成功: 大小={buffer_size}, CPU-only={buffer_cpu_only}")

    def create_mac(self):
        """创建多智能体控制器"""
        from controllers import REGISTRY as mac_REGISTRY
        
        mac_name = getattr(self.config_obj, 'mac', 'basic_mac')
        try:
            self.mac = mac_REGISTRY[mac_name](self.buffer.scheme, self.buffer.groups, self.config_obj)
            print(f"多智能体控制器创建成功: {mac_name}")
        except Exception as e:
            print(f"多智能体控制器创建失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def create_runner(self):
        """创建运行器"""
        from runners import REGISTRY as r_REGISTRY
        
        runner_name = getattr(self.config_obj, 'runner', 'episode')
        try:
            self.runner = r_REGISTRY[runner_name](args=self.config_obj, logger=self.logger)
            self.runner.setup(scheme=self.scheme, groups=self.buffer.groups, 
                             preprocess=self.buffer.preprocess, mac=self.mac)
            print(f"运行器创建成功: {runner_name}")
        except Exception as e:
            print(f"运行器创建失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def create_learner(self):
        """创建学习器"""
        from learners import REGISTRY as le_REGISTRY
        
        learner_name = getattr(self.config_obj, 'learner', 'q_learner')
        try:
            self.learner = le_REGISTRY[learner_name](self.mac, self.buffer.scheme, self.logger, self.config_obj)
            print(f"学习器创建成功: {learner_name}")
        except Exception as e:
            print(f"学习器创建失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        
        if getattr(self.config_obj, 'use_cuda', False):
            self.learner.cuda()
            print("学习器已移动到GPU")

    def load_checkpoint(self):
        """加载检查点"""
        checkpoint_path = getattr(self.config_obj, 'checkpoint_path', "")
        if checkpoint_path and checkpoint_path != "":
            timesteps = []
            timestep_to_load = 0
            if not os.path.isdir(checkpoint_path):
                print(f"检查点路径不存在: {checkpoint_path}")
                setattr(self.config_obj, 'checkpoint_path', "")
            else:
                # 寻找最新检查点
                for name in os.listdir(checkpoint_path):
                    full_name = os.path.join(checkpoint_path, name)
                    if os.path.isdir(full_name):
                        try:
                            timestep = int(name)
                            timesteps.append(timestep)
                        except ValueError:
                            continue
                
                load_step = getattr(self.config_obj, 'load_step', 0)
                if load_step != 0:
                    timestep_to_load = load_step
                elif timesteps:
                    timestep_to_load = max(timesteps)
                
                if timestep_to_load > 0:
                    model_path = os.path.join(checkpoint_path, str(timestep_to_load))
                    print(f"从检查点加载模型: {model_path}")
                    try:
                        self.learner.load_models(model_path)
                        self.runner.t_env = timestep_to_load
                        print(f"成功加载检查点: t_env={timestep_to_load}")
                    except Exception as e:
                        print(f"加载检查点失败: {e}")

    def train(self):
        """训练主循环"""
        # 训练参数
        t_max = getattr(self.config_obj, 't_max', 2000000)
        test_interval = getattr(self.config_obj, 'test_interval', 10000)
        test_nepisode = getattr(self.config_obj, 'test_nepisode', 32)
        log_interval = getattr(self.config_obj, 'log_interval', 2000)
        save_model = getattr(self.config_obj, 'save_model', False)
        save_model_interval = getattr(self.config_obj, 'save_model_interval', 100000)
        batch_size = getattr(self.config_obj, 'batch_size', 32)
        
        # 开始训练
        episode = 0
        last_test_T = -test_interval - 1
        last_log_T = 0
        model_save_time = 0
        
        start_time = datetime.datetime.now()
        
        print("="*60)
        print("开始训练...")
        print(f"最大训练步数: {t_max}")
        print(f"测试间隔: {test_interval}")
        print(f"日志间隔: {log_interval}")
        print(f"批次大小: {batch_size}")
        print("="*60)
        
        try:
            while self.runner.t_env <= t_max:
                # 运行一个episode
                try:
                    episode_batch = self.runner.run(test_mode=False)
                    self.buffer.insert_episode_batch(episode_batch)
                    
                    # 训练
                    if self.buffer.can_sample(batch_size):
                        episode_sample = self.buffer.sample(batch_size)
                        max_ep_t = episode_sample.max_t_filled()
                        episode_sample = episode_sample[:, :max_ep_t]
                        
                        if episode_sample.device != self.device:
                            episode_sample.to(self.device)
                        
                        # 记录训练损失
                        loss = self.learner.train(episode_sample, self.runner.t_env, episode)
                        if self.logger and loss is not None:
                            self.logger.log_stat("train_loss", loss, self.runner.t_env)
                    
                except Exception as e:
                    print(f"Episode {episode} 运行失败: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
                
                # 执行测试
                if (self.runner.t_env - last_test_T) / test_interval >= 1.0:
                    # 计算剩余时间
                    current_time = datetime.datetime.now()
                    elapsed = (current_time - start_time).total_seconds()
                    if self.runner.t_env > 0:
                        estimated_total = elapsed * t_max / self.runner.t_env
                        remaining = estimated_total - elapsed
                        remaining_str = str(datetime.timedelta(seconds=int(remaining)))
                        print(f"预计剩余时间: {remaining_str}")
                    
                    last_test_T = self.runner.t_env
                    n_test_runs = max(1, test_nepisode // self.runner.batch_size)
                    test_returns = []
                    test_stats = {}
                    
                    for _ in range(n_test_runs):
                        try:
                            episode_batch = self.runner.run(test_mode=True)
                            test_returns.extend(episode_batch.data.transition_data["reward"].sum(axis=1).cpu().numpy())
                            
                            # 收集测试统计数据
                            for key in episode_batch.data.episode_data:
                                if key in test_stats:
                                    test_stats[key] += episode_batch.data.episode_data[key].sum()
                                else:
                                    test_stats[key] = episode_batch.data.episode_data[key].sum()
                            test_stats["n_episodes"] = self.runner.batch_size + test_stats.get("n_episodes", 0)
                        except Exception as e:
                            print(f"测试过程中出现错误: {e}")
                            import traceback
                            traceback.print_exc()
                    
                    # 记录测试日志
                    avg_return = np.mean(test_returns) if test_returns else 0
                    std_return = np.std(test_returns) if test_returns else 0
                    print(f"测试完成 | t_env: {self.runner.t_env} | 平均回报: {avg_return:.4f} | 回报标准差: {std_return:.4f}")
                    
                    # 使用logger记录统计信息
                    if self.logger:
                        self.logger.log_stat("test_return_mean", avg_return, self.runner.t_env)
                        if test_returns:
                            self.logger.log_stat("test_return_std", np.std(test_returns), self.runner.t_env)
                        
                        # 记录其他统计信息
                        for key, value in test_stats.items():
                            if key != "n_episodes" and test_stats.get("n_episodes", 0) > 0:
                                self.logger.log_stat(f"test_{key}_mean", value / test_stats["n_episodes"], self.runner.t_env)
                
                # 保存模型
                if save_model and (self.runner.t_env - model_save_time >= save_model_interval):
                    model_save_time = self.runner.t_env
                    
                    results_path = getattr(self.config_obj, 'local_results_path', 'results')
                    unique_token = getattr(self.config_obj, 'unique_token', 'default')
                    save_path = os.path.join(results_path, "models", unique_token, str(self.runner.t_env))
                    
                    try:
                        os.makedirs(save_path, exist_ok=True)
                        print(f"保存模型到: {save_path}")
                        self.learner.save_models(save_path)
                        print("模型保存成功")
                    except Exception as e:
                        print(f"模型保存失败: {e}")
                
                episode += 1
                
                # 定期日志
                if (self.runner.t_env - last_log_T) >= log_interval:
                    progress = self.runner.t_env / t_max * 100
                    print(f"训练进度: Episode {episode}, t_env {self.runner.t_env}/{t_max} ({progress:.1f}%)")
                    
                    # 记录学习率
                    if hasattr(self.learner, 'optimizer'):
                        lr = self.learner.optimizer.param_groups[0]['lr']
                        print(f"当前学习率: {lr:.6f}")
                        if self.logger:
                            self.logger.log_stat("learning_rate", lr, self.runner.t_env)
                    
                    last_log_T = self.runner.t_env
                    
        except KeyboardInterrupt:
            print("训练被用户中断")
        except Exception as e:
            print(f"训练过程中出现严重错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            try:
                if hasattr(self.runner, 'close_env'):
                    self.runner.close_env()
                    print("环境已关闭")
            except:
                pass
            
            end_time = datetime.datetime.now()
            total_time = end_time - start_time
            print(f"训练总时间: {total_time}")
            
            # 记录最终统计信息
            if self.logger and hasattr(self.logger, 'stats') and 'episode' in self.logger.stats and len(self.logger.stats['episode']) > 0:
                self.logger.print_recent_stats()
            print("训练完成！")

    def run(self):
        """运行完整训练流程"""
        print("=" * 60)
        print("     配电网检修任务编排多智能体强化学习训练")
        print("=" * 60)
        
        # 步骤1: 加载配置
        self.load_config()
        
        # 步骤2: 设置日志
        self.setup_logger()
        
        # 步骤3: 设置设备
        self.setup_device()
        
        # 步骤4: 设置随机种子
        self.set_seed()
        
        # 步骤5: 设置默认参数
        self.set_defaults()
        
        # 步骤6: 创建环境
        self.create_env()
        
        # 步骤7: 创建缓冲区
        self.create_buffer()
        
        # 步骤8: 创建多智能体控制器
        self.create_mac()
        
        # 步骤9: 创建运行器
        self.create_runner()
        
        # 步骤10: 创建学习器
        self.create_learner()
        
        # 步骤11: 加载检查点
        self.load_checkpoint()
        
        # 步骤12: 开始训练
        self.train()

# 导出环境注册表供测试使用
try:
    from envs import REGISTRY as env_REGISTRY
except ImportError:
    env_REGISTRY = {}

def main():
    """主函数"""
    # 配置文件路径
    config_path = os.path.join(project_root, 'config', 'dn_maintenance.yaml')
    
    # 如果配置文件不存在，使用默认配置
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        print("创建默认配置文件...")
        
        # 创建配置目录
        config_dir = os.path.dirname(config_path)
        os.makedirs(config_dir, exist_ok=True)
        
        # 默认配置
        default_config = {
            'env': 'dn_maintenance',
            'env_args': {
                'data_dir': project_root,
                'target_horizon_days': 30,
                'planning_horizon_days': 30,
                'eval_window_days': 7,
                'window_size': 3
            },
            'use_cuda': True,
            'use_tensorboard': True,
            't_max': 2000000,
            'test_interval': 10000,
            'log_interval': 2000,
            'save_model': True,
            'save_model_interval': 100000,
            'batch_size': 32,
            'buffer_size': 32000,
            'hidden_dim': 64,
            'rnn_hidden_dim': 64,
            'mixing_embed_dim': 32,
            'lr': 0.0005,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_finish': 0.05,
            'epsilon_anneal_time': 50000,
            'test_nepisode': 32,
            'seed': 12345
        }
        
        # 保存默认配置
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"默认配置文件已创建: {config_path}")
    
    # 创建并运行训练工作流
    workflow = DNTrainingWorkflow(config_path)
    workflow.run()

if __name__ == "__main__":
    main()

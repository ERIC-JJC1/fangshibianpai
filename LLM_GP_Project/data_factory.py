# LLM_GP_Project/data_factory_v4.py
import pandas as pd
import pandapower as pp
import pandapower.topology as ppt
import numpy as np
from tqdm import tqdm
import random
import warnings
import copy
import os
import sys
import toy_network_jjc_179 as tn
from task_generator import MaintenanceTaskGenerator

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from DN_Maintenance.utils.llm_context import build_risk_context, render_risk_prompt

# 抑制 Pandapower 输出
warnings.filterwarnings("ignore")

def get_element_physics_info(net, element_type, element_id):
    info = ""
    if element_type == 'line':
        length = net.line.at[element_id, 'length_km']
        r = net.line.at[element_id, 'r_ohm_per_km'] * length
        info = f"Len:{length:.1f}km,R:{r:.2f}"
    return info

def check_grid_status(net):
    """
    辅助函数：快速检查电网状态
    返回: (是否收敛, 最小电压, 最大负载)
    """
    try:
        # 孤岛检查
        if ppt.unsupplied_buses(net):
            return False, 0.0, 999.0
        
        pp.runpp(net)
        min_vm = net.res_bus.vm_pu.min()
        max_load = net.res_line.loading_percent.max()
        return True, min_vm, max_load
    except:
        return False, 0.0, 999.0

def run_data_factory(num_samples=30000, output_file="dataset_multitask_v4.csv"):
    net = tn.net 
    task_gen = MaintenanceTaskGenerator(net)
    
    dataset = []
    print(f"🏭 [V4 智能工厂启动] 目标：生成 {num_samples} 条高成功率样本")
    print("   -> 启用 Oracle Retry (上帝视角重试) 机制")
    print("   -> 目标成功率：> 50%")
    
    stats = {"success": 0, "fail": 0, "rescued": 0} # rescued 表示通过重试救回来的样本
    
    for _ in tqdm(range(num_samples)):
        # --- A. 场景注入 ---
        load_scale = np.random.uniform(0.6, 1.3)
        pv_scale = np.random.uniform(0.0, 1.0)
        
        # 备份状态
        orig_load = net.load.p_mw.copy()
        orig_sgen = net.sgen.p_mw.copy()
        orig_line = net.line.in_service.copy()
        orig_switch = net.switch.closed.copy()
        
        net.load.p_mw = orig_load * load_scale
        net.sgen.p_mw = orig_sgen * pv_scale
        
        # --- B. 任务生成 ---
        n_tasks = np.random.choice([1, 2, 3], p=[0.5, 0.4, 0.1])
        tasks = task_gen.generate_tasks(n_tasks)
        
        # 执行断线
        for task in tasks:
            net.line.at[task['element_id'], 'in_service'] = False
            
        # --- C. 策略搜索 (核心升级) ---
        
        # 1. 先随机生成一个初始策略
        active_actions = {} # {task_id: action_str}
        touched_switches = set()
        
        for task in tasks:
            candidates = task['transfer_candidates']
            # 默认激进转供
            valid_opts = [c for c in candidates if not net.switch.at[c['switch_id'], 'closed']]
            
            if valid_opts and random.random() > 0.1: # 90% 概率尝试转供
                choice = random.choice(valid_opts)
                sw_id = choice['switch_id']
                net.switch.at[sw_id, 'closed'] = True
                touched_switches.add(sw_id)
                active_actions[task['task_id']] = f"Act{task['task_id']}:Close_Tie_{sw_id}"
            else:
                active_actions[task['task_id']] = f"Act{task['task_id']}:Islanding"
        
        # 2. 第一次检查
        success, min_vm, max_load = check_grid_status(net)
        
        # 3. 如果失败，触发“上帝视角救援”
        if not success:
            # 复原开关状态（保持断线状态）
            net.switch.closed = orig_switch.copy() 
            touched_switches.clear()
            
            # 尝试遍历寻找可行解 (贪婪搜索)
            # 对每个任务，尝试所有备选开关，直到找到一个能让 grid 收敛的组合
            # 为简化计算，这里只对第一个失败的任务尝试所有单步修正
            found_rescue = False
            
            # 重新构建策略列表
            new_actions = {}
            
            # 简单尝试：对每个任务，轮询它的所有 candidates
            # 注意：这里只做简单的一层搜索，防止死循环
            for task in tasks:
                task_success = False
                candidates = task['transfer_candidates']
                
                # 如果没有备选，只能孤岛
                if not candidates:
                    new_actions[task['task_id']] = f"Act{task['task_id']}:Islanding"
                    continue
                
                # 轮询尝试
                random.shuffle(candidates) # 打乱顺序增加多样性
                for opt in candidates:
                    sw_id = opt['switch_id']
                    # 尝试闭合
                    prev_state = net.switch.at[sw_id, 'closed']
                    net.switch.at[sw_id, 'closed'] = True
                    
                    # 检查
                    is_ok, _, _ = check_grid_status(net)
                    if is_ok:
                        task_success = True
                        new_actions[task['task_id']] = f"Act{task['task_id']}:Close_Tie_{sw_id}"
                        # 保持闭合，去处理下一个任务
                        break 
                    else:
                        # 还原，试下一个
                        net.switch.at[sw_id, 'closed'] = prev_state
                
                if not task_success:
                    # 实在救不活，维持孤岛
                    new_actions[task['task_id']] = f"Act{task['task_id']}:Islanding"
            
            # 最终检查救援结果
            success, min_vm, max_load = check_grid_status(net)
            if success:
                active_actions = new_actions
                stats["rescued"] += 1
        
        # --- D. 记录数据 ---
        # 构造 Prompt
        task_strs = []
        for task in tasks:
            phy = get_element_physics_info(net, 'line', task['element_id'])
            task_strs.append(f"T{task['task_id']}:Line_{task['element_id']}({phy},Fdr{task['feeder_id']})")
            
        action_strs = [active_actions[t['task_id']] for t in tasks]
        
        synthetic_task = {
            "task_id": tasks[0]["task_id"] if tasks else 0,
            "task_type": "line",
            "line_id": tasks[0]["element_id"] if tasks else -1,
            "feeder_id": tasks[0]["feeder_id"] if tasks else 0,
            "priority": 2,
            "duration_h": 4,
            "transfer_options": [{"id": 0, "desc": "synthetic_default", "switch_ops": []}],
        }
        synthetic_context = build_risk_context(
            task=synthetic_task,
            time_slot=0,
            transfer_option=0,
            load_data={
                "p_active_peak": [float(net.load.p_mw.sum() * 1000.0)],
                "pv_output_peak": [float(net.sgen.p_mw.sum() * 1000.0)],
            },
            scheduled_tasks=[
                {"task_id": task["task_id"], "task_type": "line", "element_id": task["element_id"], "feeder_id": task["feeder_id"], "start_slot": 0, "duration_h": 4}
                for task in tasks
            ],
            last_risk_summary={
                "successful_slots": int(success),
                "total_slots": 1,
                "avg_voltage_deviation": float(abs(min_vm - 1.0)) if success else 0.1,
                "total_voltage_violations": int(0 if 0.95 <= min_vm <= 1.05 else 1),
                "total_line_overloads": int(max_load > 100.0),
                "max_line_loading": float(max_load),
            },
        )
        prompt = (
            f"{render_risk_prompt(synthetic_context)} || "
            f"SyntheticScene:LoadScale={load_scale:.2f},PVScale={pv_scale:.2f} || "
            f"Tasks:{' & '.join(task_strs)} || Acts:{' & '.join(action_strs)}"
        )
                  
        if success: stats["success"] += 1
        else: stats["fail"] += 1
            
        dataset.append({
            "prompt": prompt,
            "min_voltage": min_vm,
            "max_loading": max_load,
            "converged": 1 if success else 0,
            "num_tasks": n_tasks
        })
        
        # --- E. 复原 ---
        net.line.in_service = orig_line
        net.switch.closed = orig_switch
        net.load.p_mw = orig_load
        net.sgen.p_mw = orig_sgen

    # 保存
    df = pd.DataFrame(dataset)
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ 生成完成！")
    print(f"📊 总样本: {num_samples}")
    print(f"✅ 成功样本: {stats['success']} (成功率: {stats['success']/num_samples:.1%})")
    print(f"🚑 救援挽回: {stats['rescued']} (这部分原本是失败的)")
    print(f"❌ 失败样本: {stats['fail']}")

if __name__ == "__main__":
    run_data_factory()

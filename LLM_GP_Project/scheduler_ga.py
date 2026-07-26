import torch
import gpytorch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import random
import matplotlib.pyplot as plt

# --- 配置 ---
MODEL_PATH = "/home/wzseu/.cache/modelscope/hub/models/qwen/Qwen2___5-1___5B-Instruct"
CHECKPOINT_PATH = "checkpoints/qwen_dkl_v1.pth"
DAYS = 7
HOURS = 24 * DAYS

# 定义任务列表 (模拟用户输入)
# 假设我们有 5 个待排任务
TASKS = [
    {"id": "T1", "line_id": 15,  "duration": 4, "desc": "Main Line Maint"},
    {"id": "T2", "line_id": 88,  "duration": 6, "desc": "Branch Upgrade"},
    {"id": "T3", "line_id": 102, "duration": 3, "desc": "Switch Repair"},
    {"id": "T4", "line_id": 45,  "duration": 8, "desc": "Trafo Link Maint"},
    {"id": "T5", "line_id": 180, "duration": 4, "desc": "Emergency Check"}
]

# --- 1. 加载 AI 代理模型 ---
class GPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

class AISurrogate:
    def __init__(self):
        print("🤖 正在加载 AI 调度员 (Qwen-DKL)...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载参数
        state = torch.load(CHECKPOINT_PATH)
        self.y_mean = state['y_mean']
        self.y_std = state['y_std']
        
        # 初始化 GP
        dummy_x = torch.zeros(500, 1536) # 1.5B dim
        self.gp = GPModel(dummy_x).to(self.device)
        self.gp.load_state_dict(state['model'])
        self.gp.eval()
        
        # 初始化 LLM
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
        )
        self.llm.eval()
        
    def predict_risk(self, prompt):
        """
        输入 Prompt，输出 (风险值, 不确定性)
        风险值越低越安全 (目标电压 1.0)
        """
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.llm(**inputs, output_hidden_states=True)
            # Mean Pooling
            last_hidden = outputs.hidden_states[-1]
            mask = inputs.attention_mask.unsqueeze(-1)
            feat = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            feat = feat.float()
            
            # GP 预测
            dist = self.gp(feat)
            
            # 反归一化
            pred_mu = dist.mean.item() * self.y_std + self.y_mean
            pred_sigma = dist.stddev.item() * self.y_std
            
            return pred_mu, pred_sigma

# --- 2. 遗传算法引擎 ---
class GeneticScheduler:
    def __init__(self, tasks, ai_model, pop_size=50, generations=30):
        self.tasks = tasks
        self.ai = ai_model
        self.pop_size = pop_size
        self.generations = generations
        self.population = []
        
    def init_population(self):
        # 染色体：每个任务一个 (start_time, transfer_strategy_id)
        # 简化：这里只优化 start_time (0 ~ 168-duration)
        for _ in range(self.pop_size):
            individual = []
            for t in self.tasks:
                max_start = HOURS - t['duration']
                start = random.randint(0, max_start)
                # 简单转供策略：0=Islanding, 1=Auto_Tie (简化处理，实际应对应具体开关)
                strategy = random.choice([0, 1]) 
                individual.append({"start": start, "strategy": strategy})
            self.population.append(individual)

    def calculate_fitness(self, individual):
        """
        核心函数：评估排班表的优劣
        """
        total_risk = 0
        overlap_penalty = 0
        
        # 1. 构建时间轴，检查并发
        timeline = [[] for _ in range(HOURS)]
        for i, gene in enumerate(individual):
            task = self.tasks[i]
            for h in range(gene['start'], gene['start'] + task['duration']):
                timeline[h].append((task, gene['strategy']))
        
        # 2. 遍历时间轴，评估风险
        # 为了速度，只评估有任务的时段，且跳跃评估 (每 2 小时测一次)
        for h in range(0, HOURS, 2):
            active_tasks = timeline[h]
            if not active_tasks:
                continue
                
            # 如果同时超过 3 个任务，直接罚死 (硬约束)
            if len(active_tasks) > 3:
                total_risk += 10000
                continue
            
            # 构造 Prompt 喂给 AI
            # 这里需要模拟当时的负荷 (简单用正弦波模拟)
            load_factor = 0.8 + 0.4 * np.sin(h * np.pi / 12) # 白天高晚上低
            
            task_strs = []
            act_strs = []
            for t, strat in active_tasks:
                # 注意：这里需要真实的物理属性，简单起见 hardcode 演示
                task_strs.append(f"T{t['id']}:Line_{t['line_id']}(Len:1km,R:0.1,Fdr1)")
                if strat == 1:
                    act_strs.append(f"Act{t['id']}:Close_Tie_Auto")
                else:
                    act_strs.append(f"Act{t['id']}:Islanding")
            
            prompt = f"Grid:Load={load_factor:.2f}x,PV=0.5x || {' & '.join(task_strs)} || {' & '.join(act_strs)}"
            
            # AI 预测
            mu, sigma = self.ai.predict_risk(prompt)
            
            # 惩罚函数
            # 目标电压 1.0。越低越危险。
            # 引入不确定性惩罚：如果在未知区域(sigma大)，也要罚
            voltage_penalty = max(0, 0.95 - mu) * 1000 # 电压低于 0.95 开始重罚
            uncertainty_penalty = sigma * 100 
            
            total_risk += (voltage_penalty + uncertainty_penalty)
            
        # 适应度 = 负的风险值 (GA 求最大值)
        return -total_risk

    def evolve(self):
        print(f"🧬 开始进化 (代数: {self.generations}, 种群: {self.pop_size})...")
        self.init_population()
        
        best_score = -float('inf')
        best_plan = None
        
        history = []
        
        for gen in tqdm(range(self.generations)):
            # 1. 计算适应度
            scores = [self.calculate_fitness(ind) for ind in self.population]
            
            # 记录最佳
            max_score = max(scores)
            if max_score > best_score:
                best_score = max_score
                best_idx = scores.index(max_score)
                best_plan = self.population[best_idx]
            
            history.append(max_score)
            
            # 2. 选择 (锦标赛)
            new_pop = []
            # 保留精英
            new_pop.append(self.population[scores.index(max_score)])
            
            while len(new_pop) < self.pop_size:
                parent1 = self.population[random.randint(0, self.pop_size-1)]
                parent2 = self.population[random.randint(0, self.pop_size-1)]
                # 交叉
                child = []
                for i in range(len(self.tasks)):
                    if random.random() > 0.5:
                        child.append(parent1[i])
                    else:
                        child.append(parent2[i])
                # 变异
                if random.random() < 0.1: # 10% 变异率
                    idx = random.randint(0, len(self.tasks)-1)
                    child[idx]['start'] = random.randint(0, HOURS - self.tasks[idx]['duration'])
                
                new_pop.append(child)
            
            self.population = new_pop
            
        return best_plan, history

# --- 主程序 ---
if __name__ == "__main__":
    # 1. 准备 AI
    ai = AISurrogate()
    
    # 2. 运行调度
    scheduler = GeneticScheduler(TASKS, ai)
    best_plan, history = scheduler.evolve()
    
    # 3. 输出结果
    print("\n🏆 === 最优排班表 === 🏆")
    print(f"{'TaskID':<10} | {'Line':<10} | {'Start Time':<20} | {'End Time':<20} | {'Action'}")
    print("-" * 80)
    
    for i, gene in enumerate(best_plan):
        task = TASKS[i]
        start_h = gene['start']
        end_h = start_h + task['duration']
        
        day = start_h // 24 + 1
        hour = start_h % 24
        time_str = f"Day {day} {hour:02d}:00"
        
        end_day = end_h // 24 + 1
        end_hour = end_h % 24
        end_str = f"Day {end_day} {end_hour:02d}:00"
        
        action = "Transfer" if gene['strategy'] == 1 else "Islanding"
        
        print(f"{task['id']:<10} | {task['line_id']:<10} | {time_str:<20} | {end_str:<20} | {action}")

    # 绘制收敛曲线
    plt.plot(history)
    plt.title("Genetic Algorithm Convergence (AI-Guided)")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (Safety Score)")
    plt.savefig("scheduler_convergence.png")
    print("\n📈 收敛曲线已保存至 scheduler_convergence.png")
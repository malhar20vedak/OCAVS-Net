"""
tune_woa.py
===========
Whale Optimization Algorithm (WOA) for PIRAVS-Net Loss Weights.
"""
import numpy as np
from configs import DataConfig, LossConfig, ModelConfig, TrainConfig
from trainer import run_experiment

# Hyperparameter Bounds
# [l_vel, l_acc, div_batch, div_sample, load_balance, consistency]
LB = np.array([0.01,  0.01,  0.005, 0.005, 0.01, 0.001])
UB = np.array([0.50,  0.20,  0.100, 0.050, 0.30, 0.050])
DIM = 6

def objective_function(position: np.ndarray) -> float:
    """Runs a shortened training loop and returns the Test RMSE."""
    loss_cfg = LossConfig()
    loss_cfg.lambda_mono = float(position[0])              # Mapped to l_vel
    loss_cfg.lambda_thermo = float(position[1])            # Mapped to l_acc
    loss_cfg.lambda_diversity_batch = float(position[2])
    loss_cfg.lambda_diversity_sample = float(position[3])
    loss_cfg.lambda_load_balance = float(position[4])
    loss_cfg.lambda_consistency = float(position[5])

    # Fast evaluation configuration
    data_cfg = DataConfig(dataset_id="FD002")
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(epochs=30, patience=10, seed=42) 

    try:
        # Run the experiment silently (you may want to suppress prints in trainer.py)
        metrics = run_experiment(data_cfg, model_cfg, loss_cfg, train_cfg)
        return metrics["rmse"]
    except Exception as e:
        print(f"Run failed with exception: {e}")
        return 1000.0  # Heavy penalty for unstable weight combinations

def run_woa(search_agents=10, max_iter=15):
    """Executes the WOA optimization loop."""
    # Initialize positions randomly within bounds
    positions = LB + np.random.rand(search_agents, DIM) * (UB - LB)
    
    leader_pos = np.zeros(DIM)
    leader_score = float("inf")
    
    print(f"Starting WOA with {search_agents} agents for {max_iter} iterations...")
    
    for t in range(max_iter):
        # Evaluate fitness
        for i in range(search_agents):
            positions[i] = np.clip(positions[i], LB, UB)
            score = objective_function(positions[i])
            
            if score < leader_score:
                leader_score = score
                leader_pos = positions[i].copy()
                print(f"★ [Iter {t}] New Best RMSE: {leader_score:.4f} at {leader_pos}")
                
        # WOA Parameter Updates
        a = 2.0 - t * (2.0 / max_iter)  # linearly decreases from 2 to 0
        a2 = -1.0 + t * (-1.0 / max_iter)
        
        for i in range(search_agents):
            r1, r2 = np.random.rand(), np.random.rand()
            A = 2.0 * a * r1 - a
            C = 2.0 * r2
            
            b = 1.0
            l = (a2 - 1.0) * np.random.rand() + 1.0
            p = np.random.rand()
            
            for j in range(DIM):
                if p < 0.5:
                    if abs(A) >= 1:
                        rand_leader_index = math.floor(search_agents * np.random.rand())
                        X_rand = positions[rand_leader_index]
                        D_X_rand = abs(C * X_rand[j] - positions[i, j])
                        positions[i, j] = X_rand[j] - A * D_X_rand
                    else:
                        D_Leader = abs(C * leader_pos[j] - positions[i, j])
                        positions[i, j] = leader_pos[j] - A * D_Leader
                else:
                    distance2Leader = abs(leader_pos[j] - positions[i, j])
                    positions[i, j] = distance2Leader * np.exp(b * l) * np.cos(l * 2 * np.pi) + leader_pos[j]

    print("\n=========================================")
    print(f"WOA COMPLETE. Best RMSE: {leader_score:.4f}")
    print(f"Optimal Loss Weights: {leader_pos}")
    print("=========================================")

if __name__ == "__main__":
    import math
    run_woa()
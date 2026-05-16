#!/usr/bin/env python
# coding: utf-8

# # Assignment 1: Neural Network for Regression
# **Course:** AI61002:- Deep Learning Foundations and Applications (Spring 2026)  
# **Name:** Biswas Tuhin Manik  
# **Roll Number:** 22MT3AI38
# 
# ## Introduction & Setup
# We build a Fully Connected Neural Network (FNN) to predict the **Total UPDRS** score of Parkinson's patients based on biomedical voice measurements. We use **PyTorch** for constructing and training  of the model, and utilize GPU acceleration (CUDA) wherever available for faster computations.

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import copy
import time

# PyTorch library for tensor computation and automatic differentiation
# used to construct and train neural networks.
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Scikit-learn is used here for data preprocessing and standard metric calculations.
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# to have reproducibility for stochastic processes, we use random weight initialization, 
# data shuffling. Setting a fixed seed ensures that results can be replicated exactly
torch.manual_seed(42)
np.random.seed(42)

# hardware acceleration using GPUs (CUDA) optimized for parallel processing, 
# significantly speeding up training 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Computation Device: {device}")
if device.type == 'cuda':
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")


# ## Question 1: Dataset Loading and Splitting
# 
# **Objective:** Load the Parkinsons Telemonitoring dataset and partition it to ensure a robust evaluation.
# 
# **Methodology:**
# 1.  **Data Cleaning:** We remove the `subject#` column as it is a non-predictive identifier. We also drop `motor_UPDRS`, since `motor_UPDRS` is a sub-component of our target `total_UPDRS`, including it would constitute **data leakage** (giving the model the answer), rendering the prediction task trivial.
# 2.  **Stratified Splitting** we employ a 70% - 15% - 15% split:
#     * **Training Set (70%)** used for gradient descent to update model weights.
#     * **Validation Set (15%)** used to tune hyperparameters and monitor for overfitting during training.
#     * **Test Set (15%)** a completely seperate set used *only* for the final performance report.

# In[2]:


# --- Data Preprocessing ---

filename = 'parkinsons_updrs.data'
try:
    df = pd.read_csv(filename)
    print(f"Dataset successfully loaded. Samples: {df.shape[0]}, Features: {df.shape[1]}")
except FileNotFoundError:
    print(f"Error: '{filename}' not found.")

# Feature Selection:
# 1. drop 'subject#'
# 2. drop 'motor_UPDRS'
X = df.drop(columns=['subject#', 'motor_UPDRS', 'total_UPDRS']).values
y = df['total_UPDRS'].values

# Splitting Strategy (70% Train - 15% Val - 15% Test):

# separating Training data (70%)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)

# spliting the remaining 30% equally into Validation (15%) and Test (15%)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

print(f"Train Shape: {X_train.shape} | Val Shape: {X_val.shape} | Test Shape: {X_test.shape}")


# ## Question 2: Feature Scaling & DataLoaders
# 
# **Standardization**
# Neural networks converges faster when input features are of similar value. We use **Standard Scaling** (Z-score normalization) to transform features such that they have a mean 0 and standard deviation 1.
# * *Crucial info:* We `fit` the scaler **only on the Training Set**. The Validation and Test sets are then transformed using the Training set's statistics. This prevents information from the test set "leaking" into the training process.
# 
# **DataLoaders**
# We convert the data into PyTorch Tensors and wrap them in `DataLoaders`, allowing us to process data in **batches** (e.g., 64 samples at a time) rather than all at once. Batching provides noisy estimate of the gradient (SGD), which helps the model escape sharp local minima and generalize better.

# In[3]:


# --- Normalization & Batching ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # learn mean/std from Train
X_val_scaled = scaler.transform(X_val)         # apply Train mean/std
X_test_scaled = scaler.transform(X_test)       # apply Train mean/std

# Tensor Conversion:- moving from CPU-based numpy arrays to pytorch tensors
train_dataset = TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train).view(-1, 1))
val_dataset = TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val).view(-1, 1))
test_dataset = TensorDataset(torch.FloatTensor(X_test_scaled), torch.FloatTensor(y_test).view(-1, 1))

# helper to generate loaders (allowing quick experimentation with batch sizes done later)
def create_dataloaders(batch_size):
    # Shuffle=True for Train, breaks correlations between consecutive samples, helping in learning.
    t_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    v_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return t_loader, v_loader, test_loader

# creating standard loaders
train_loader_std, val_loader_std, test_loader_std = create_dataloaders(batch_size=64)
print("DataLoaders initialized (Batch Size: 64).")


# ## Question 3 & 4: Model Architecture & Complexity
# 
# **Design Choice:**
# 1.  **Hidden Layers:-** we employ a flexible architecture defined by `DynamicNet`, the baseline uses 2 hidden layers (`[64, 32]`) to capture non-linear relationships in the voice data.
# 2.  **Activation Function (ReLU):-** we used the Rectified Linear Unit (`ReLU`) for hidden layers. ReLU introduces non-linearity while mitigating the vanishing gradient problem common with Sigmoid/Tanh activations in deeper networks.
# 3.  **Output Activation (Linear):-** since this is a **regression** task where the target (`total_UPDRS`) is a positive continuous value (ranging ~0 to 60), we use a **Linear (Identity)** activation at the output. Constraining the output with Sigmoid (0-1) or Tanh (-1 to 1) would be inappropriate for this value range.
# 
# 1.  **Model Summary:** We print the structure of `model_std`. This reveals the sequence of layers:
#     * **Input Layer:** 19 features (biomedical measurements).
#     * **Hidden Layer 1:** Linear (19 $\to$ 64) followed by ReLU.
#     * **Hidden Layer 2:** Linear (64 $\to$ 32) followed by ReLU.
#     * **Output Layer:** Linear (32 $\to$ 1) for the final regression score.
# 
# **Complexity Analysis:-**
# We calculate the **Parameters** (weights + biases) to measure memory footprint and **FLOPs** (Floating Point Operations) to estimate computational cost. This helps us trade off between model accuracy and efficiency.

# In[4]:


# --- Model Architecture & Summary ---
# Define the Dynamic Network Class
class DynamicNet(nn.Module):
    def __init__(self, input_dim, hidden_layers=[64, 32], output_act='linear'):
        super(DynamicNet, self).__init__()
        layers = []
        in_features = input_dim
        
        # iteratively build hidden layers with ReLU
        for h_dim in hidden_layers:
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.ReLU())
            in_features = h_dim
            
        # output layer (1 unit for regression)
        layers.append(nn.Linear(in_features, 1))
        
        if output_act == 'relu':
            layers.append(nn.ReLU())
            
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

# instantiate the Standard Model
input_dim = X_train.shape[1] # Should be 19
model_std = DynamicNet(input_dim, [64, 32]).to(device)

# print Model Architecture (layers & dimensions)
print("--- Model Architecture Summary ---")
print(model_std)
print("-" * 50)

# detailed Layer-wise Dimension Check (Manual Summary)
print(f"{'Layer':<20} | {'Input Shape':<15} | {'Output Shape':<15}")
print("-" * 50)
# A dummy input to trace shapes
dummy_input = torch.zeros(1, input_dim).to(device)
x = dummy_input
for name, layer in model_std.network.named_children():
    input_shape = list(x.shape)
    x = layer(x)
    output_shape = list(x.shape)
    print(f"{name + ' (' + layer.__class__.__name__ + ')':<20} | {str(input_shape):<15} | {str(output_shape):<15}")
print("-" * 50)

# complexity analysis (Params & FLOPs)
def get_model_complexity(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_flops = 0
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            # 2 ops (Multiply+Add) per weight element
            total_flops += 2 * layer.in_features * layer.out_features
    return total_params, total_flops

params, flops = get_model_complexity(model_std)
print(f"Total Trainable Parameters: {params}")
print(f"Approximate FLOPs per inference: {flops}")

# define Loss Function
criterion = nn.MSELoss()


# ## Question 5: Training Strategy
# 
# **Optimization Algorithm:-**
# we use **Stochastic Gradient Descent (SGD)** with Momentum (0.9). Momentum helps to accelerate gradients in the right direction and dampens oscillations, leading to faster convergence than standard SGD.
# 
# **Loss Function:-**
# we use **Mean Squared Error (MSE)** loss: $L = \frac{1}{N} \sum (y_{pred} - y_{true})^2$. MSE heavily penalizes large outliers, which guides the model to minimize significant deviations from the true UPDRS score.
# 
# **Learning Rate Scheduler:-**
# to prevent the model from getting stuck in local minima, we use `ReduceLROnPlateau`. If the Validation Loss stops improving for a set number of epochs (`patience`), the scheduler reduces the learning rate by a `factor` (e.g., 0.5), allowing the model to take smaller, more precise steps toward the global minimum.

# In[5]:


# --- Training Loop ---
# Forward Pass:- input data flows through the network to generate predictions.
# Loss Calculation:- we compare predictions vs truth using MSE.
# Backward Pass (Backpropagation):- we calculate the gradient of the loss with respect 
#                                   to every weight using the chain rule.
# Optimization Step:- we update weights in the opposite direction of the gradient 
#                     to minimize loss.
# Validation Check: we evaluate on unseen data after every epoch to monitor for 
#                   overfitting (where Training Loss drops, but Validation Loss rises).

def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, 
                       num_epochs=50, device=device):
    model = model.to(device)
    train_hist = []
    val_hist = []
    best_loss = float('inf')
    best_wts = copy.deepcopy(model.state_dict())
    
    # calculating print interval to show ~50 updates during the process
    print_interval = max(1, num_epochs // 50)
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # --- Training ---
        model.train() # enable gradient tracking
        run_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad() # clear previous gradients
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()       # compute gradients
            optimizer.step()      # update weights
            
            run_loss += loss.item() * inputs.size(0)
        
        epoch_train_loss = run_loss / len(train_loader.dataset)
        train_hist.append(epoch_train_loss)
        
        # --- Validation ---
        model.eval() # disable gradient tracking (saves memory/compute)
        run_val = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                run_val += loss.item() * inputs.size(0)
        
        epoch_val_loss = run_val / len(val_loader.dataset)
        val_hist.append(epoch_val_loss)
        
        # --- Scheduler ---
        # adjusts learning rate if validation loss stagnates (finding the local minima)
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(epoch_val_loss)
            else:
                scheduler.step()

        # save best model
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            best_wts = copy.deepcopy(model.state_dict())
        
        # live processing output
        if (epoch + 1) % print_interval == 0 or (epoch + 1) == num_epochs:
            print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

    total_time = time.time() - start_time
    print(f"Done. Time: {total_time:.2f}s | Best Val Loss: {best_loss:.4f}")
    return train_hist, val_hist, best_wts

# --- Execution: Standard Model ---
print("--- Training Standard Baseline Model (500 Epochs) ---")
torch.manual_seed(42)
np.random.seed(42)

model_std = DynamicNet(input_dim, [64, 32])
optimizer_std = optim.SGD(model_std.parameters(), lr=0.001, momentum=0.9)

# Scheduler Strategy: Patience=10, Factor=0.5 (decay by half)
# allowing for fine-grained convergence.
scheduler_std = optim.lr_scheduler.ReduceLROnPlateau(optimizer_std, mode='min', factor=0.5, patience=10)

hist_train_std, hist_val_std, best_wts_std = train_and_evaluate(
    model_std, train_loader_std, val_loader_std, criterion, optimizer_std, scheduler_std, num_epochs=500
)


# ### Learning Curve Analysis
# The plot below visualizes the **Training Loss** vs. **Validation Loss** over 500 epochs.
# * **Convergence:-** a steady decrease in both curves indicates the model is learning.
# * **Generalization:-** a small gap between Training and Validation loss suggests good generalization. If the Training loss continues to drop while Validation loss rises, the model is **overfitting** (memorizing noise).
# * **Plateaus:-** step-like drops in the loss usually correspond to the Scheduler reducing the learning rate.

# In[6]:


# --- Interpreting Learning Curves ---
# 1. Underfitting: Both Train and Val loss remain high (Need more capacity/epochs).
# 2. Overfitting: Train loss decreases, but Val loss diverges (increases).
# 3. Good Fit: Both decrease and stabilize, with a small gap between them.

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(hist_train_std)+1), hist_train_std, label='Training Loss', color='blue')
plt.plot(range(1, len(hist_val_std)+1), hist_val_std, label='Validation Loss', color='orange', linestyle='--')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.title('Question 5: Learning Dynamics (Standard Model)')
plt.legend()
plt.grid(True, alpha=0.5)
plt.show()


# ## Supplementary Analysis: Hyperparameter Sensitivity
# To ensure our "Standard" model is optimal, we conduct a series of comparative experiments.
# 
# ### Experiment 1: Batch Size
# * **Small Batch (32):** Provides noisier gradients, acting as a form of regularization. This often leads to better generalization but slower training times.
# * **Large Batch (128):** Provides smoother gradients and faster computation (due to vectorization) but risks converging to sharp, unstable minima.
# 
# ### Experiment 2: Training Duration (Epochs)
# * **100 Epochs:** Likely insufficient for the model to fully converge (**Underfitting**).
# * **500 Epochs:** Our baseline, aiming for a balance where the loss stabilizes.
# 
# ### Experiment 3: Model Capacity (Architecture)
# * **Small ([32]):** A shallow network may lack the capacity to capture complex biomedical patterns (High Bias).
# * **Deep ([128, 64, 32]):** A deeper network can learn more intricate features but requires more data to avoid overfitting (High Variance).
# 
# ### Experiment 4: Optimizer Settings
# * **High LR (0.01):** We test a high learning rate to demonstrate **Gradient Explosion**. Without gradient clipping, large updates can cause weights to spiral to infinity (NaN loss).
# * **Zero Momentum:** Demonstrates that without momentum, SGD struggles to navigate flat areas of the loss landscape, leading to slower convergence.
# 
# ### Experiment 5: Schedulers
# * **Aggressive:** Drops LR quickly. Good for fast results but might trap the model in a local minimum too early.
# * **Patient:** Waits longer before dropping LR. Allows the model to fully explore the current loss basin.
# 
# ### Experiment 6: Loss Functions
# * **L1 Loss (MAE):** Penalizes errors linearly ($|y_{pred} - y_{true}|$). It is more robust to outliers than MSE but may have difficulty converging exactly to 0 due to constant gradients.

# In[7]:


# --- Batch Size Impact ---
# - Small Batch (32) 
# - Large Batch (128)

print("\n--- Exp 1: Batch Size 32 ---")
torch.manual_seed(42)
np.random.seed(42)

# re-creating loaders for specific batch size
train_loader_bs32, val_loader_bs32, _ = create_dataloaders(32)
model_bs32 = DynamicNet(input_dim, [64, 32])
optimizer_bs32 = optim.SGD(model_bs32.parameters(), lr=0.001, momentum=0.9)
scheduler_bs32 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_bs32, mode='min', factor=0.5, patience=10)

_, hist_val_bs32, best_wts_bs32 = train_and_evaluate(
    model_bs32, train_loader_bs32, val_loader_bs32, nn.MSELoss(), optimizer_bs32, scheduler_bs32, num_epochs=500
)

print("\n--- Exp 1: Batch Size 128 ---")
torch.manual_seed(42)
np.random.seed(42)

train_loader_bs128, val_loader_bs128, _ = create_dataloaders(128)
model_bs128 = DynamicNet(input_dim, [64, 32])
optimizer_bs128 = optim.SGD(model_bs128.parameters(), lr=0.001, momentum=0.9)
scheduler_bs128 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_bs128, mode='min', factor=0.5, patience=10)

_, hist_val_bs128, best_wts_bs128 = train_and_evaluate(
    model_bs128, train_loader_bs128, val_loader_bs128, nn.MSELoss(), optimizer_bs128, scheduler_bs128, num_epochs=500
)


# In[8]:


# --- Training Duration ---
# Neural networks need sufficient iterations to descend the loss landscape.
# Comparison: We compare 100 epochs against the standard 500 epochs.

print("\n--- Exp 2: Short Training (100 Epochs) ---")
torch.manual_seed(42)
np.random.seed(42)

model_ep100 = DynamicNet(input_dim, [64, 32])
optimizer_ep100 = optim.SGD(model_ep100.parameters(), lr=0.001, momentum=0.9)
scheduler_ep100 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_ep100, mode='min', factor=0.5, patience=10)

_, hist_val_ep100, best_wts_ep100 = train_and_evaluate(
    model_ep100, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_ep100, scheduler_ep100, num_epochs=100
)


# In[9]:


# --- Model Capacity ---
# Capacity refers to the complexity of functions a model can learn.
# - Shallow / Narrow
# - Deep / Wide

print("\n--- Exp 3: Small Architecture [32] ---")
torch.manual_seed(42)
np.random.seed(42)

model_small = DynamicNet(input_dim, hidden_layers=[32])
optimizer_small = optim.SGD(model_small.parameters(), lr=0.001, momentum=0.9)

_, hist_val_small, best_wts_small = train_and_evaluate(
    model_small, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_small, None, num_epochs=500
)

print("\n--- Exp 3: Deep Architecture [128, 64, 32] ---")
torch.manual_seed(42)
np.random.seed(42)

model_deep = DynamicNet(input_dim, hidden_layers=[128, 64, 32])
optimizer_deep = optim.SGD(model_deep.parameters(), lr=0.001, momentum=0.9)

_, hist_val_deep, best_wts_deep = train_and_evaluate(
    model_deep, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_deep, None, num_epochs=500
)


# In[10]:


# --- Optimizer Dynamics ---
# 1. Learning Rate (LR): The step size in the loss landscape.
#    - High (0.01): can overshoot the minima and cause divergence (Exploding Gradient).
# 2. Momentum: accumulates past gradients to smooth the update trajectory.
#    - Zero Momentum: updates are jittery and slower to navigate flat plateaus in the loss surface.

print("\n--- Exp 4: High Learning Rate (LR=0.01) ---")
torch.manual_seed(42)
np.random.seed(42)

model_lr_high = DynamicNet(input_dim, [64, 32])
optimizer_lr_high = optim.SGD(model_lr_high.parameters(), lr=0.01, momentum=0.9) 

_, hist_val_lr_high, best_wts_lr_high = train_and_evaluate(
    model_lr_high, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_lr_high, None, num_epochs=500
)

print("\n--- Exp 4: Zero Momentum ---")
torch.manual_seed(42)
np.random.seed(42)

model_mom_zero = DynamicNet(input_dim, [64, 32])
optimizer_mom_zero = optim.SGD(model_mom_zero.parameters(), lr=0.001, momentum=0.0)

_, hist_val_mom_zero, best_wts_mom_zero = train_and_evaluate(
    model_mom_zero, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_mom_zero, None, num_epochs=500
)


# In[11]:


# --- Adaptive Learning Rates ---
# Schedulers reduce LR when learning stalls. 
# - Aggressive (Patience=2)
# - Patient (Patience=20)

print("\n--- Exp 5: Aggressive Scheduler (Pat=2) ---")
torch.manual_seed(42)
np.random.seed(42)

model_sched_agg = DynamicNet(input_dim, [64, 32])
# start with slightly higher LR to test the decay mechanism
optimizer_sched_agg = optim.SGD(model_sched_agg.parameters(), lr=0.002, momentum=0.9) 
scheduler_agg = optim.lr_scheduler.ReduceLROnPlateau(optimizer_sched_agg, mode='min', patience=2, factor=0.5)

_, hist_val_sched_agg, best_wts_sched_agg = train_and_evaluate(
    model_sched_agg, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_sched_agg, scheduler_agg, num_epochs=500
)

print("\n--- Exp 5: Very Patient Scheduler (Pat=20) ---")
torch.manual_seed(42)
np.random.seed(42)

model_sched_pat = DynamicNet(input_dim, [64, 32])
optimizer_sched_pat = optim.SGD(model_sched_pat.parameters(), lr=0.002, momentum=0.9) 
scheduler_pat = optim.lr_scheduler.ReduceLROnPlateau(optimizer_sched_pat, mode='min', patience=20, factor=0.5)

_, hist_val_sched_pat, best_wts_sched_pat = train_and_evaluate(
    model_sched_pat, train_loader_std, val_loader_std, nn.MSELoss(), optimizer_sched_pat, scheduler_pat, num_epochs=500
)


# In[12]:


# --- Loss Landscape ---
# - MSE (L2 Norm) 
# - L1 Loss (MAE)

print("\n--- Exp 6: L1 Loss Function ---")
torch.manual_seed(42)
np.random.seed(42)

model_l1 = DynamicNet(input_dim, [64, 32])
criterion_l1 = nn.L1Loss()
optimizer_l1 = optim.SGD(model_l1.parameters(), lr=0.001, momentum=0.9)

_, hist_val_l1, best_wts_l1 = train_and_evaluate(
    model_l1, train_loader_std, val_loader_std, criterion_l1, optimizer_l1, None, num_epochs=500
)


# In[13]:


# Visualization of all experiments side-by-side to understand trade-offs.

fig, axes = plt.subplots(2, 3, figsize=(18, 10)) # 2 Rows, 3 Columns
fig.suptitle('Comparative Validation Loss Across All Experiments', fontsize=16)

# 1. Batch Size
axes[0, 0].plot(hist_val_bs32, label='Batch 32', linewidth=1.5)
axes[0, 0].plot(hist_val_std, label='Batch 64 (Std)', linewidth=2)
axes[0, 0].plot(hist_val_bs128, label='Batch 128', linewidth=1.5)
axes[0, 0].set_title('Batch Size Variation')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Epochs
axes[0, 1].plot(hist_val_ep100, label='100 Epochs', linewidth=1.5)
axes[0, 1].plot(hist_val_std, label='500 Epochs (Std)', linewidth=2)
axes[0, 1].set_title('Training Duration')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Architecture
axes[0, 2].plot(hist_val_small, label='Small [32]', linewidth=1.5)
axes[0, 2].plot(hist_val_std, label='Base [64, 32]', linewidth=2)
axes[0, 2].plot(hist_val_deep, label='Deep [128, 64, 32]', linewidth=1.5)
axes[0, 2].set_title('Architecture Capacity')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# 4. Hyperparameters
axes[1, 0].plot(hist_val_std, label='Base (LR=1e-3)', linewidth=2)
axes[1, 0].plot(hist_val_lr_high, label='High LR (1e-2)', linewidth=1.5)
axes[1, 0].plot(hist_val_mom_zero, label='Zero Mom', linewidth=1.5)
axes[1, 0].set_title('Optimization Params')
axes[1, 0].set_ylabel('Loss')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 5. Schedulers
axes[1, 1].plot(hist_val_sched_agg, label='Aggressive (Pat=2)', linewidth=1.5)
axes[1, 1].plot(hist_val_sched_pat, label='Patient (Pat=20)', linewidth=1.5)
axes[1, 1].set_title('Schedulers')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# 6. Loss Function
axes[1, 2].plot(hist_val_std, label='MSE Loss', linewidth=2)
axes[1, 2].plot(hist_val_l1, label='L1 Loss', linewidth=1.5)
axes[1, 2].set_title('Objectives')
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()


# ## Question 6 & 7: Final Evaluation
# 
# **Methodology**
# We load the saved weights from the epoch that achieved the **lowest Validation Loss** (not necessarily the final epoch). This ensures we use the best version of the model.
# 
# **Metrics:**
# 1.  **Scatter Plot:** Visualizes the correlation between Ground Truth and Predictions. Ideally, points should cluster tightly around the red $y=x$ line. A wide spread indicates high variance (uncertainty).
# 2.  **R2 Score:** The Coefficient of Determination.
#     * $R^2 = 1.0$: Perfect prediction.
#     * $R^2 = 0.0$: The model predicts the mean of the data (no learning).
#     * $R^2 < 0.0$: The model performs worse than a simple horizontal line (likely due to high LR or poor hyperparameters).
# 
# **Comparative Results:**
# The bar chart below summarizes the Test Set performance across all experimental configurations. We generally expect the **Standard** or **Deep** architectures with **Patient Scheduling** to perform best, while **High LR** configurations will likely fail (negative R2).

# In[14]:


# --- Final Evaluation ---
# 1. Loading Best Weights
# 2. Test Set Evaluation
# 3. R2 Score (Coefficient of Determination)

# Loading the best weights
model_std.load_state_dict(best_wts_std)
model_std.eval()

# generate predictions on test set
test_preds = []
test_targets = []
with torch.no_grad():
    for inputs, targets in test_loader_std:
        inputs = inputs.to(device)
        outputs = model_std(inputs)
        test_preds.extend(outputs.cpu().numpy())
        test_targets.extend(targets.numpy())

test_preds = np.array(test_preds)
test_targets = np.array(test_targets)

# generate predictions on training set (for visualization)
train_preds = []
train_targets = []
with torch.no_grad():
    for inputs, targets in train_loader_std:
        inputs = inputs.to(device)
        outputs = model_std(inputs)
        train_preds.extend(outputs.cpu().numpy())
        train_targets.extend(targets.numpy())

# visualization using Scatter Plot
plt.figure(figsize=(8, 8))
plt.scatter(train_targets, train_preds, alpha=0.3, color='blue', label='Data Points')
# Ideal Fit Line (y=x)
lims = [min(train_targets), max(train_targets)]
plt.plot(lims, lims, 'r--', lw=2, label='Ideal Fit')

plt.xlabel('Ground Truth (Total UPDRS)')
plt.ylabel('Model Predictions')
plt.title('Question 7: Predictions vs Ground Truth (Training Set)')
plt.legend()
plt.grid(True, alpha=0.5)
plt.show()

# Metric:- R2 Score
r2_final = r2_score(test_targets, test_preds)
print(f"Final Test Set R2 Score (Standard Model): {r2_final:.4f}")


# In[15]:


# Aggregating results from all experiments to draw final conclusions.
# We compare the Mean Squared Error (MSE) and R2 Score on the Test Set for every configuration.

experiments = [
    ("Standard (Ep=500, BS=64, Arch=[64,32], LR=1e-3, Sched=Pat10)", model_std, best_wts_std),
    ("Batch 32 (Ep=500, BS=32, Arch=[64,32], LR=1e-3, Sched=Pat10)", model_bs32, best_wts_bs32),
    ("Batch 128 (Ep=500, BS=128, Arch=[64,32], LR=1e-3, Sched=Pat10)", model_bs128, best_wts_bs128),
    ("Epochs 100 (Ep=100, BS=64, Arch=[64,32], LR=1e-3, Sched=Pat10)", model_ep100, best_wts_ep100),
    ("Small Arch (Ep=500, BS=64, Arch=[32], LR=1e-3, No Sched)", model_small, best_wts_small),
    ("Deep Arch (Ep=500, BS=64, Arch=[128,64,32], LR=1e-3, No Sched)", model_deep, best_wts_deep),
    ("High LR (Ep=500, BS=64, Arch=[64,32], LR=1e-2, No Sched)", model_lr_high, best_wts_lr_high),
    ("Zero Mom (Ep=500, BS=64, Arch=[64,32], LR=1e-3, Mom=0.0)", model_mom_zero, best_wts_mom_zero),
    ("Aggressive Sched (Ep=500, LR=2e-3, Sched=Pat2/Fac0.5)", model_sched_agg, best_wts_sched_agg),
    ("Patient Sched (Ep=500, LR=2e-3, Sched=Pat20/Fac0.5)", model_sched_pat, best_wts_sched_pat),
    ("L1 Loss (Ep=500, BS=64, Arch=[64,32], LR=1e-3, No Sched)", model_l1, best_wts_l1),
]

results_data = []

print(f"{'Model Configuration':<75} | {'MSE':<10} | {'R2 Score':<10}")
print("-" * 100)

for name, model, weights in experiments:
    model.load_state_dict(weights)
    model.eval()
    
    test_preds = []
    test_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader_std:
            inputs = inputs.to(device)
            outputs = model(inputs)
            test_preds.extend(outputs.cpu().numpy())
            test_targets.extend(targets.numpy())
            
    mse = mean_squared_error(test_targets, test_preds)
    r2 = r2_score(test_targets, test_preds)
    
    results_data.append({"Model": name, "MSE": mse, "R2 Score": r2})
    print(f"{name:<75} | {mse:.4f}     | {r2:.4f}")

# Bar Chart Visualization
names = [x['Model'] for x in results_data]
r2_scores = [x['R2 Score'] for x in results_data]

plt.figure(figsize=(12, 12))
bars = plt.barh(names, r2_scores, color='skyblue', edgecolor='black')

# Handle negative R2 scores in graph scaling (typically from High LR explosion)
min_score = min(r2_scores)
if min_score < -1.0:
    plt.xlim(-1.0, 1.1) 
else:
    plt.xlim(min_score * 1.1, 1.1)

plt.xlabel('R2 Score (Higher is Better, 1.0 is Perfect)')
plt.title('Final Model Performance Comparison (Test Set)')
plt.grid(axis='x', linestyle='--', alpha=0.7)

for bar, score in zip(bars, r2_scores):
    width = bar.get_width()
    if width < -1.0:
        label_x = -0.95; color = 'red'; text = f'{score:.2f}'; align = 'left'
    else:
        label_x = width + 0.02; color = 'black'; text = f'{score:.4f}'; align = 'left' if width > 0 else 'right'
        
    plt.text(label_x, bar.get_y() + bar.get_height()/2, text, va='center', ha=align, color=color, fontweight='bold')

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


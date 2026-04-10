import torch
import torch.nn as nn
import random

class PCGrad:
    """
    Projected Conflicting Gradients (PCGrad).
    Mitigates gradient conflict in multi-task (or multi-teacher) learning.
    
    If two gradients g_i and g_j conflict (dot product < 0), 
    g_i is modified by subtracting its projection onto g_j.
    """
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def backward(self, losses: list, retain_graph=True):
        """
        Calculates and projects conflicting gradients.
        Args:
            losses (List[Tensor]): A list of scalar loss tensors for each task/teacher.
        """
        # Calculate gradients for each loss individually, but don't accumulate yet
        task_grads = []
        
        # 1. Compute un-accumulated task gradients
        for i, loss in enumerate(losses):
            # To compute d(loss)/d(param), autograd.grad is needed
            # For parameters with requires_grad=True
            valid_params = [p for p in self.optimizer.param_groups[0]['params'] if p.requires_grad]
            
            grads = torch.autograd.grad(
                loss, 
                valid_params, 
                retain_graph=retain_graph if i < len(losses)-1 else False,
                allow_unused=True
            )
            
            # None grads are replaced by 0 tensors for simplicity during projection
            clean_grads = []
            for g, p in zip(grads, valid_params):
                if g is None:
                    clean_grads.append(torch.zeros_like(p))
                else:
                    clean_grads.append(g)
            
            task_grads.append(clean_grads)

        # 2. Iterate and project conflicting gradients
        num_tasks = len(task_grads)
        
        # We need a random shuffle of tasks as per PCGrad paper to avoid order bias
        task_order = list(range(num_tasks))
        random.shuffle(task_order)
        
        modified_grads = [None] * num_tasks
        
        for idx in range(num_tasks):
            task_i = task_order[idx]
            g_i = [g.clone() for g in task_grads[task_i]]
            
            # Check against previously processed tasks in the random order
            for prev_idx in range(idx):
                task_j = task_order[prev_idx]
                g_j = modified_grads[task_j]
                
                # Compute dot product
                dot_product = sum((g_i_param * g_j_param).sum() for g_i_param, g_j_param in zip(g_i, g_j))
                
                # Conflict!
                if dot_product < 0:
                    norm_sq_j = sum((g_j_param * g_j_param).sum() for g_j_param in g_j)
                    if norm_sq_j > 1e-8:
                        factor = dot_product / norm_sq_j
                        for k in range(len(g_i)):
                            g_i[k] = g_i[k] - factor * g_j[k]
                            
            modified_grads[task_i] = g_i

        # 3. Sum everything into the parameter's .grad attribute
        valid_params = [p for p in self.optimizer.param_groups[0]['params'] if p.requires_grad]
        for p in valid_params:
            if hasattr(p, 'grad') and p.grad is not None:
                p.grad.zero_()
                
        for g_i in modified_grads:
            for p, gp in zip(valid_params, g_i):
                if p.grad is None:
                    p.grad = gp.clone()
                else:
                    p.grad += gp

    def step(self):
        self.optimizer.step()

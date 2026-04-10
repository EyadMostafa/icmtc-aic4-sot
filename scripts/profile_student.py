import torch
import time

try:
    from thop import profile
    THOP_AVAILABLE = True
except ImportError:
    print("Warning: thop not installed. FLOPs profiling will be skipped. Run `pip install thop`")
    THOP_AVAILABLE = False

from aero.tier2.student import StudentTracker
from aero.config import BudgetConfig

def profile_model():
    print("--- AeroOrchestra-SOT Student Profiling ---\n")
    
    student = StudentTracker()
    student.eval()

    # 1. Parameter count
    total_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params:,}")
    print(f"Max Budget:       {BudgetConfig.MAX_PARAMS:,}")
    if total_params <= BudgetConfig.MAX_PARAMS:
        print("[OK] PARAMETER BUDGET: PASSED\n")
    else:
        print("[FAIL] PARAMETER BUDGET: FAILED\n")

    # Mock inputs
    search_mock = torch.randn(1, 12, 128, 128)
    template_mock = torch.randn(1, 12, 64, 64)
    h_prev_mock = torch.randn(1, 128)

    # 2. FLOPs profiling
    if THOP_AVAILABLE:
        # We profile initialization first 
        macs_init, _ = profile(student.backbone, inputs=(template_mock, 'template'), verbose=False)
        
        # We profile one tracking step 
        # (Since student.forward takes named args for template/h_prev, we wrap it)
        class TrackStep(torch.nn.Module):
            def __init__(self, s):
                super().__init__()
                self.s = s
            def forward(self, search, h_prev):
                return self.s(search, h_prev)
        
        step_wrapper = TrackStep(student)
        student.initialize(template_mock)
        macs_step, _ = profile(step_wrapper, inputs=(search_mock, h_prev_mock), verbose=False)
        
        # GFLOPs = MACs * 2 / 1e9 roughly
        gflops_step = (macs_step * 2) / 1e9
        
        print(f"Step GFLOPs: {gflops_step:.3f}")
        print(f"Max Budget:  {BudgetConfig.MAX_GFLOPS:.3f}")
        if gflops_step <= BudgetConfig.MAX_GFLOPS:
            print("[OK] FLOPs BUDGET: PASSED\n")
        else:
            print("[FAIL] FLOPs BUDGET: FAILED\n")

    # 3. Latency timing (pure CPU timing just as a sanity check, real GPU latency differs)
    student.initialize(template_mock)
    
    # Warmup
    for _ in range(10):
        _ = student(search_mock, h_prev_mock)
        
    start = time.perf_counter()
    iters = 100
    for _ in range(iters):
        _ = student(search_mock, h_prev_mock)
    end = time.perf_counter()
    
    avg_latency_ms = ((end - start) / iters) * 1000
    print(f"CPU Latency Estimate (Single Thread): {avg_latency_ms:.2f} ms")
    print(f"Note: This is pure PyTorch Python latency. TensorRT on GPU will be significantly faster.")

if __name__ == '__main__':
    profile_model()

# -----------------------------------------------------------------------------
# HYPERPARAMETERS & CONFIGURATION
# -----------------------------------------------------------------------------

class StudentConfig:
    # --- Architecture ---
    BACKBONE_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
    IN_CHANNELS = 12                # Modified stem for RGB(3) + Depth(3) + Thermal(3) + Event(3) logic/equivalent S2D
    FEATURE_DIM = 128               # Depth of backbone bottleneck features
    TEMPLATE_SIZE = 64              # Template patch side length
    SEARCH_SIZE = 128               # Search patch side length
    CORR_SIZE = 15                  # Correlation map side length
    
    # --- Distillation ---
    DKD_ALPHA = 1.0                 # Target-class KD weight
    DKD_BETA = 8.0                  # Non-target class KD weight
    DKD_TEMPERATURE = 4.0           # Softmax temperature for DKD
    TAD_TARGET_WEIGHT = 5.0         # Spatial weight boost on target region
    AMTW_INIT_SIGMA = 1.0           # Initial log-variance for multi-teacher weighting
    
    # --- Losses ---
    LAMBDA_CLS = 1.0                # Classification weight (Focal Loss)
    LAMBDA_REG = 3.5                # Regression weight (GIoU)
    LAMBDA_CTR = 1.0                # Centerness weight (BCE)
    LAMBDA_IOU = 1.5                # IoU head weight (MSE)
    
    # --- Anchor-free Head ---
    # Points generated for 15x15 map. Standard strides are determined by backbone reduction.
    # Assuming output stride = 8 (128 / 15 ≈ 8.5)
    STRIDE = 8

class BudgetConfig:
    # --- Hardware Allocations ---
    MAX_PARAMS = 3_800_000          # 3.8M parameters maximum
    MAX_GFLOPS = 6.0                # 6.0 GFLOPs maximum
    MAX_LATENCY_MS = 4.2            # 4.2ms maximum on T4 / Orin

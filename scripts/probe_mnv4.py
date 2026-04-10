import torch
import timm

def probe_backbone():
    print("Loading MobileNetV4-Small...")
    # MobileNetV4 Small from timm
    model = timm.create_model('mobilenetv4_conv_small.e2400_r224_in1k', pretrained=False, features_only=True)
    
    # Let's inspect the shapes
    x_search = torch.randn(1, 3, 128, 128)
    x_template = torch.randn(1, 3, 64, 64)
    
    print("\n--- Search Input: 128x128 ---")
    features_search = model(x_search)
    for i, feat in enumerate(features_search):
        print(f"Stage {i}: {feat.shape}")
        
    print("\n--- Template Input: 64x64 ---")
    features_template = model(x_template)
    for i, feat in enumerate(features_template):
        print(f"Stage {i}: {feat.shape}")

if __name__ == '__main__':
    probe_backbone()

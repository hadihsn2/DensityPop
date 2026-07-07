import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.encoder import InceptionBlock, Flatten
from src.models.multi_modal import SimpleViT

class MultiModalRobustTreeModel(nn.Module):
    def __init__(self, 
                 s2_channels=10, 
                 ps_channels=4, 
                 embed_dim=128, 
                 n_classes=20):
        super().__init__()
        self.embed_dim = embed_dim
        
        # -------------------------------------------------------------
        # 1. Encoders (Architecture V2 configuration)
        # -------------------------------------------------------------
        
        # Branch 1: Sentinel-2
        self.s2_encoder = nn.Sequential(
            InceptionBlock(in_channels=s2_channels, n_filters=32),
            InceptionBlock(in_channels=32*4, n_filters=32),
            nn.AdaptiveAvgPool1d(1),
            Flatten(out_features=32*4),
            nn.Linear(32*4, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Branch 2: PlanetScope
        self.ps_encoder = nn.Sequential(
            InceptionBlock(in_channels=ps_channels, n_filters=32),
            InceptionBlock(in_channels=32*4, n_filters=32),
            nn.AdaptiveAvgPool1d(1),
            Flatten(out_features=32*4),
            nn.Linear(32*4, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Branch 3: Aerial (BD ORTHO 64x64)
        self.aerial_encoder = SimpleViT(
            img_size=64, 
            patch_size=8, 
            in_channels=3, 
            embed_dim=128,
            n_heads=8,
            n_layers=6,
            out_dim=embed_dim
        )
        
        # Branch 4: Panoramax (Street Level - 512x512)
        self.pano_encoder = SimpleViT(
            img_size=512, 
            patch_size=16, 
            in_channels=3, 
            embed_dim=128,
            n_heads=8,
            n_layers=6,
            out_dim=embed_dim
        )
        
        # -------------------------------------------------------------
        # 2. Missing Modality Tokens
        # -------------------------------------------------------------
        # These tokens are learned embeddings representing the "absence" of a modality.
        self.missing_s2 = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.missing_ps = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.missing_aerial = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.missing_pano = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        
        # -------------------------------------------------------------
        # 3. Fusion & Downstream Heads (Separated)
        # -------------------------------------------------------------
        
        # The input to fusion: 4 embeddings (4 * embed_dim) + 4 mask bits (4)
        fusion_input_dim = (embed_dim * 4) + 4
        fused_dim = embed_dim * 2
        
        # Fusion Encoder: Transforms multi-modal + mask into a unified, compact space
        self.fusion_encoder = nn.Sequential(
            nn.Linear(fusion_input_dim, fused_dim),
            nn.BatchNorm1d(fused_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fused_dim, fused_dim),
            nn.BatchNorm1d(fused_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Downstream Classifier
        self.classifier = nn.Linear(fused_dim, n_classes)

    def forward(self, s2_data, ps_data, aerial_img, pano_img, mask):
        """
        Args:
            s2_data: (B, C_s2, T_s2)
            ps_data: (B, C_ps, T_ps)
            aerial_img: (B, 3, 64, 64)
            pano_img: (B, 3, H, W)
            mask: (B, 4) tensor containing 1 if modality is present, 0 if missing.
                  Order: [S2, PS, Aerial, Pano]
        """
        B = s2_data.shape[0]
        
        # Initialize an empty list to hold final embeddings
        # We process each modality dynamically based on the mask to save computation.
        
        # --- 1. Sentinel-2 ---
        z_s2 = self.missing_s2.expand(B, -1).clone() # Default to missing
        m_s2 = mask[:, 0].bool()
        if m_s2.any(): # Only compute if at least one sample has S2
            z_s2[m_s2] = self.s2_encoder(s2_data[m_s2])
            
        # --- 2. PlanetScope ---
        z_ps = self.missing_ps.expand(B, -1).clone()
        m_ps = mask[:, 1].bool()
        if m_ps.any(): # Short-circuit heavy encoder if fully absent in batch
            z_ps[m_ps] = self.ps_encoder(ps_data[m_ps])
            
        # --- 3. Aerial ---
        z_aerial = self.missing_aerial.expand(B, -1).clone()
        m_aerial = mask[:, 2].bool()
        if m_aerial.any():
            z_aerial[m_aerial] = self.aerial_encoder(aerial_img[m_aerial])
            
        # --- 4. Panoramax ---
        z_pano = self.missing_pano.expand(B, -1).clone()
        m_pano = mask[:, 3].bool()
        if m_pano.any():
            # Resize batch subset before entering ViT to save memory
            pano_present = pano_img[m_pano]
            if pano_present.shape[-1] != 512 or pano_present.shape[-2] != 512:
                pano_present = F.interpolate(pano_present, size=(512, 512), mode='bilinear', align_corners=False)
            z_pano[m_pano] = self.pano_encoder(pano_present)
            
        # --- 5. Fusion & Classification ---
        # Concatenate embeddings AND the mask
        combined = torch.cat([z_s2, z_ps, z_aerial, z_pano, mask], dim=1)
        
        # Produce compact fused representation
        fused_latent = self.fusion_encoder(combined)
        
        # Predict logits
        logits = self.classifier(fused_latent)
        
        return logits

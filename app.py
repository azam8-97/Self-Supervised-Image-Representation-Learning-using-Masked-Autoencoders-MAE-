import torch
import torch.nn as nn
import torchvision.transforms as transforms
import gradio as gr


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_ch=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        bsz, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, num_tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        x = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(bsz, num_tokens, channels)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MAE(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_ch=3,
        enc_dim=768,
        enc_layers=12,
        enc_heads=12,
        dec_dim=384,
        dec_layers=12,
        dec_heads=6,
        mask_ratio=0.75,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.num_patches = (img_size // patch_size) ** 2
        patch_dim = in_ch * patch_size ** 2

        self.patch_embed = PatchEmbed(img_size, patch_size, in_ch, enc_dim)
        self.enc_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, enc_dim))
        self.enc_blocks = nn.ModuleList([TransformerBlock(enc_dim, enc_heads) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(enc_dim)

        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dec_dim))
        self.dec_blocks = nn.ModuleList([TransformerBlock(dec_dim, dec_heads) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, patch_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def patchify(self, imgs):
        p = self.patch_size
        bsz, channels, height, width = imgs.shape
        h_patches, w_patches = height // p, width // p
        return imgs.reshape(bsz, channels, h_patches, p, w_patches, p).permute(0, 2, 4, 3, 5, 1).reshape(
            bsz, h_patches * w_patches, p * p * channels
        )

    def unpatchify(self, x):
        p = self.patch_size
        grid = int(self.num_patches ** 0.5)
        return x.reshape(-1, grid, grid, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(-1, 3, grid * p, grid * p)

    def random_masking(self, x):
        bsz, num_tokens, dim = x.shape
        keep = int(num_tokens * (1 - self.mask_ratio))
        noise = torch.rand(bsz, num_tokens, device=x.device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :keep]

        x_vis = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, dim))

        mask = torch.ones(bsz, num_tokens, device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return x_vis, mask, ids_restore, ids_keep

    def forward_encoder(self, x):
        x = self.patch_embed(x) + self.enc_pos_embed
        x, mask, ids_restore, ids_keep = self.random_masking(x)
        for blk in self.enc_blocks:
            x = blk(x)
        return self.enc_norm(x), mask, ids_restore, ids_keep

    def forward_decoder(self, x, ids_restore):
        x = self.enc_to_dec(x)
        bsz, visible_tokens, dim = x.shape
        mask_tokens = self.mask_token.expand(bsz, self.num_patches - visible_tokens, -1)
        full = torch.cat([x, mask_tokens], dim=1)
        full = torch.gather(full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, dim))
        full = full + self.dec_pos_embed
        for blk in self.dec_blocks:
            full = blk(full)
        return self.dec_pred(self.dec_norm(full))

    def forward(self, imgs, mask_ratio=None):
        original_ratio = self.mask_ratio
        if mask_ratio is not None:
            self.mask_ratio = float(mask_ratio)

        try:
            latent, mask, ids_restore, ids_keep = self.forward_encoder(imgs)
            pred = self.forward_decoder(latent, ids_restore)
            target = self.patchify(imgs)
            loss = ((pred - target) ** 2).mean(dim=-1)
            loss = (loss * mask).sum() / mask.sum()
            recon = self.unpatchify(pred)
            return loss, recon, mask, ids_keep
        finally:
            self.mask_ratio = original_ratio


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = MAE(
    img_size=224,
    patch_size=16,
    enc_dim=768,
    enc_layers=12,
    enc_heads=12,
    dec_dim=384,
    dec_layers=12,
    dec_heads=6,
    mask_ratio=0.75,
).to(DEVICE)

state_dict = torch.load("mae_model.pth", map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def unnormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)


def reconstruct(image, mask_ratio):
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        _, recon, mask, _ = model(img_tensor, mask_ratio=mask_ratio)

    patch_size = model.patch_size
    num_patches_side = 224 // patch_size

    original = unnormalize(img_tensor[0]).cpu()
    recon_img = unnormalize(recon[0]).cpu()

    masked = original.clone()
    mask_grid = mask[0].reshape(num_patches_side, num_patches_side)
    for i in range(num_patches_side):
        for j in range(num_patches_side):
            if bool(mask_grid[i, j]):
                masked[:, i * patch_size : (i + 1) * patch_size, j * patch_size : (j + 1) * patch_size] = 0.5

    to_pil = transforms.ToPILImage()
    return to_pil(masked), to_pil(recon_img), to_pil(original)


demo = gr.Interface(
    fn=reconstruct,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Slider(0.1, 0.9, value=0.75, step=0.05, label="Mask Ratio"),
    ],
    outputs=[
        gr.Image(label="Masked Input"),
        gr.Image(label="Reconstruction"),
        gr.Image(label="Original"),
    ],
    title="Masked Autoencoder (MAE) Demo",
    description="Upload any image to see MAE reconstruction with selectable masking ratio.",
)


if __name__ == "__main__":
    demo.launch()

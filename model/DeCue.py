import torch
import torch.nn as nn
import torch.nn.functional as F
from .dinov3 import backbones
import math
import logging
logger = logging.getLogger("dinov3")

class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=4, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.rank = rank
        
        self.lora_A = nn.Parameter(torch.zeros((rank, in_dim)))
        self.lora_B = nn.Parameter(torch.zeros((out_dim, rank)))
        
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
    def forward(self, x):
        lora_out = torch.einsum('...d, rd -> ...r', x, self.lora_A)  # x @ A.T
        lora_out = torch.einsum('...r, or -> ...o', lora_out, self.lora_B)  # (x @ A.T) @ B.T
        
        return lora_out * (self.alpha / self.rank)


class LoRALinear(nn.Module):
    def __init__(self, original_layer, rank=4, alpha=1.0, trainable_orig=False):
        super().__init__()
        self.original_layer = original_layer
        
        if not trainable_orig:
            for param in self.original_layer.parameters():
                param.requires_grad = False
                
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        
        self.lora = LoRALayer(self.in_features, self.out_features, rank, alpha)
        
    def forward(self, x):
        original_output = self.original_layer(x)
        lora_output = self.lora(x)
        
        if original_output.shape != lora_output.shape:
            raise ValueError(f"dimension mismatch: original output {original_output.shape}, LoRA output {lora_output.shape}")
            
        return original_output + lora_output
    
    def __getattr__(self, name):
        if name == 'weight':
            return self.original_layer.weight
        elif name == 'bias':
            return self.original_layer.bias
        else:
            return super().__getattr__(name)

def apply_lora_to_linear_layers(model, rank=4, alpha=1.0, target_modules=None, trainable_orig=False):
  
    for name, module in model.named_modules():
        if target_modules is not None and not any(target in name for target in target_modules):
            continue
            
        if isinstance(module, nn.Linear):
            parent_name = name.rsplit('.', 1)[0] if '.' in name else ''
            child_name = name.rsplit('.', 1)[1] if '.' in name else name
            parent = model if parent_name == '' else get_submodule(model, parent_name)
            
            setattr(parent, child_name, LoRALinear(module, rank, alpha, trainable_orig))
            
    return model

def get_submodule(model, submodule_name):
    """Helper function to get a submodule from a model"""
    if not submodule_name:
        return model
        
    parts = submodule_name.split('.')
    current_module = model
    
    for part in parts:
        if part.isdigit():  
            current_module = current_module[int(part)]
        else:  
            current_module = getattr(current_module, part)
            
    return current_module

def get_lora_params(model):
    lora_params = []
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALayer):
            lora_params.extend(module.parameters())
        elif isinstance(module, LoRALinear):
            lora_params.extend(module.lora.parameters())

    return lora_params

class DINO(nn.Module):
    def __init__(self, set_lora=False, use_pretrained_weight=True):
        super().__init__()
        if use_pretrained_weight:
            self.model = backbones.dinov3_vitl16(weights="./model/dinov3_pretrained_weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        else:
            self.model = backbones.dinov3_vitl16(pretrained=False)
        self._freeze_backbone()
        if set_lora:
            lora_targets = ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
            self.model = apply_lora_to_linear_layers(self.model, rank=8, alpha=1.0, target_modules=lora_targets, trainable_orig=False)
        self._get_lora_params = lambda: get_lora_params(self.model)
        
    def get_trainable_params(self):
        """
        Get trainable parameters for optimization.
        
        Returns:
            list: List of parameters that should be updated during training
        """
        lora_params = self._get_lora_params()
        logger.info(f"Number of LoRA parameters: {len(lora_params)}")
        return list(lora_params)


    def _freeze_backbone(self):
        for param in self.model.parameters():
            param.requires_grad = False  

    def forward(self, x):
        return self.model(x)


class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, grid_eps=0.02, grid_range=[-1, 1]):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = ((torch.arange(-spline_order, grid_size + spline_order + 1) * h) + grid_range[0]).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        
        with torch.no_grad():
            noise = (torch.rand(self.grid_size + self.spline_order, self.in_features, self.out_features) - 1 / 2) * self.scale_noise / self.grid_size
            self.spline_weight.data.copy_(noise.permute(2, 1, 0))

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid = self.grid  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:-k])
                * bases[:, :, 1:]
            )

        assert bases.size() == (x.size(0), self.in_features, self.grid_size + self.spline_order)
        return bases.contiguous()

    def forward(self, x):
        original_shape = x.shape
        x = x.view(-1, self.in_features)

        splines = self.b_splines(x) # (batch_size, in_features, grid_size + spline_order)

        spline_output = torch.einsum("bij,oij->bo", splines, self.spline_weight) # (batch_size, out_features)

        base_output = F.linear(F.silu(x), self.base_weight)

        output = base_output + spline_output
        
        output = output.view(*original_shape[:-1], self.out_features)
        return output


class KAN(nn.Module):
    def __init__(self, layers_hidden, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, grid_eps=0.02, grid_range=[-1, 1]):
        super(KAN, self).__init__()
        self.layers = nn.ModuleList()
        
        for in_features, out_features in zip(layers_hidden[:-1], layers_hidden[1:]):
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class GLUBlock(nn.Module):

    def __init__(self, dim, hidden_dim=None, dropout=0.0):
        super(GLUBlock, self).__init__()
        hidden_dim = hidden_dim or dim * 2 
        
        self.fc = nn.Linear(dim, hidden_dim * 2) 
        self.proj = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc(x)
        x, gate = x.chunk(2, dim=-1) 
        x = x * torch.sigmoid(gate) 
        x = self.proj(x)
        return self.dropout(x)

class DeCue(nn.Module):
    def __init__(self, input_dim=1024, output_dim=1024, hidden_dim=1024, num_layers=3, dropout=0.1, num_classes=1):
        super(DeCue, self).__init__()
        
        assert input_dim == output_dim, "the input dimension must be equal to the output dimension"
        
        self.input_dim = input_dim
        
        self.subnet1 = nn.ModuleList()
        self.subnet2 = nn.ModuleList()
        
        for _ in range(num_layers):
            self.subnet1.append(GLUBlock(input_dim, hidden_dim, dropout))
            self.subnet2.append(GLUBlock(input_dim, hidden_dim, dropout))
        

        self.out_proj1 = KAN([input_dim, input_dim*2, input_dim])
        
        self.out_proj2 = KAN([input_dim, input_dim*2, input_dim])
        
        self.attention = nn.MultiheadAttention(input_dim, 16, dropout=dropout)
        self.classifier = KAN([input_dim, num_classes])

    def forward(self, x):
        x1 = x
        for layer in self.subnet1:
            x1 = x1 + layer(x1)
        out1 = self.out_proj1(x1)
        
        x2 = x
        for layer in self.subnet2:
            x2 = x2 + layer(x2)
        out2 = self.out_proj2(x2)

        x_recon = out1 + out2

        residual = x - x_recon

        clf_input = self.attention(out2, residual, residual)[0]

        logits = self.classifier(clf_input)
        
        return out1, out2, logits


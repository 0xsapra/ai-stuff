# simpler deepseek
"""
DeepSeek V2 - Simple Learning Version
Easy to understand implementation focusing on core concepts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ================================
# 1. Simple RMSNorm
# ================================

class SimpleRMSNorm(nn.Module):
    """Just normalize by root mean square - simpler than LayerNorm"""
    
    def __init__(self, hidden_size):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))
    
    def forward(self, x):
        # Calculate root mean square
        mean_square = torch.mean(x * x, dim=-1, keepdim=True)
        rms = torch.sqrt(mean_square + 1e-6)
        
        # Normalize and scale
        normalized = x / rms
        return self.scale * normalized

# ================================
# 2. Rotary Position Embeddings
# ================================

class SimpleRotaryEmbedding(nn.Module):
    """Encode position by rotating vectors"""
    
    def __init__(self, head_dim, max_length=2048): # max_length is like context window
        super().__init__()
        
        # Create rotation frequencies for each dimension pair
        # head_dim=16 means 8 pairs, each rotates at different speed 
        freqs = []
        for i in range(0, head_dim, 2):
            freq = 1.0 / (10000 ** (i / head_dim))
            freqs.append(freq)
        
        self.register_buffer('freqs', torch.tensor(freqs))
        
        # Pre-compute cos/sin for all positions
        positions = torch.arange(max_length)
        angles = torch.outer(positions, self.freqs)  # (max_length, head_dim//2)
        
        # Store cos/sin for each frequency (no duplication needed for our method)
        cos_vals = torch.cos(angles)  # (max_length, head_dim//2)
        sin_vals = torch.sin(angles)  # (max_length, head_dim//2)


        
        self.register_buffer('cos_cache', cos_vals)
        self.register_buffer('sin_cache', sin_vals)
    
    def get_cos_sin(self, seq_length):
        return self.cos_cache[:seq_length], self.sin_cache[:seq_length]

def apply_rotation(x, cos, sin):
    """Apply rotation to vector pairs"""

    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]  # positions 0, 1,2,3 ... first half
    x2 = x[..., half_dim:]   # positions 4,5, 6, 7 ... 2nd half
    
    # Apply 2D rotation: new_x1 = cos*x1 - sin*x2, new_x2 = sin*x1 + cos*x2
    rotated_x1 = cos[..., :half_dim] * x1 - sin[..., :half_dim] * x2
    rotated_x2 = sin[..., :half_dim] * x1 + cos[..., :half_dim] * x2
    
    return torch.cat([rotated_x1, rotated_x2], dim=-1)

# ================================
# 3. Multi-Query Attention (Simple Version)
# ================================

class SimpleMultiQueryAttention(nn.Module):
    """Multiple query heads, but shared key/value - saves memory!"""
    
    def __init__(self, hidden_size, num_heads, head_dim):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # SEPARATE query projection for each head (your idea!)
        self.query_heads = nn.ModuleList([
            nn.Linear(hidden_size, head_dim, bias=False)
            for _ in range(num_heads)
        ])
        
        # SHARED key and value projections (this saves memory!)
        self.key_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.value_proj = nn.Linear(hidden_size, head_dim, bias=False)
        
        # Output projection
        self.output_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        # Position embeddings
        self.rotary = SimpleRotaryEmbedding(head_dim)
    
    def forward(self, x):
        batch_size, seq_length, hidden_size = x.shape
        
        # 1. Create queries for each head separately
        queries = []
        for head_idx, query_proj in enumerate(self.query_heads):
            q = query_proj(x)  # (batch, seq_length, head_dim)
            queries.append(q)
        
        # Stack queries: (batch, seq_length, num_heads, head_dim)
        all_queries = torch.stack(queries, dim=2)
        
        # 2. Create shared keys and values (same for all heads!)
        keys = self.key_proj(x)    # (batch, seq_length, head_dim)
        values = self.value_proj(x)  # (batch, seq_length, head_dim)
        
        # 3. Apply rotary position embeddings
        cos, sin = self.rotary.get_cos_sin(seq_length)
        
        # Apply to queries (each head gets rotated)
        rotated_queries = []
        for head_idx in range(self.num_heads):
            q = all_queries[:, :, head_idx, :]  # (batch, seq_length, head_dim)
            q_rotated = apply_rotation(q, cos, sin)
            rotated_queries.append(q_rotated)
        
        all_queries = torch.stack(rotated_queries, dim=2)
        
        # Apply to keys (shared across heads)
        keys = apply_rotation(keys, cos, sin) # keys = (B, T, head_dim) cos = (T, T)
        
        # 4. Reshape for attention computation
        # Queries: (batch, num_heads, seq_length, head_dim)
        q = all_queries.transpose(1, 2)
        
        # Keys/Values: (batch, 1, seq_length, head_dim) - will broadcast!
        k = keys.unsqueeze(1)    # Add head dimension for broadcasting
        v = values.unsqueeze(1)  # Add head dimension for broadcasting
        
        # 5. Compute attention scores
        scale = 1.0 / math.sqrt(self.head_dim)
        
        # (batch, num_heads, seq_length, seq_length)
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        
        # 6. Apply causal mask (can't see future tokens)
        mask = torch.triu(torch.ones(seq_length, seq_length), diagonal=1)
        attention_scores = attention_scores.masked_fill(mask == 1, float('-inf'))
        
        # 7. Apply softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # 8. Apply attention to values
        # (batch, num_heads, seq_length, head_dim)
        output = torch.matmul(attention_weights, v)
        
        # 9. Reshape and project output
        # (batch, seq_length, num_heads * head_dim)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, self.num_heads * self.head_dim)
        
        return self.output_proj(output)

# ================================
# 4. Simple Expert (for MoE)
# ================================

class SimpleExpert(nn.Module):
    """One expert - just a 2-layer neural network"""
    
    def __init__(self, hidden_size, expert_size):
        super().__init__()
        self.layer1 = nn.Linear(hidden_size, expert_size, bias=False)
        self.layer2 = nn.Linear(hidden_size, expert_size, bias=False)
        self.output = nn.Linear(expert_size, hidden_size, bias=False)
    
    def forward(self, x):
        # SwiGLU activation: layer1(x) * swish(layer2(x))
        gate = self.layer1(x)
        up = self.layer2(x)
        activated = gate * F.silu(up)  # silu = swish
        return self.output(activated)

# ================================
# 5. Simple Mixture of Experts
# ================================

class SimpleMixtureOfExperts(nn.Module):
    """Route each token to the best experts"""
    
    def __init__(self, hidden_size, num_experts=4, experts_per_token=2):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        
        # Create experts
        self.experts = nn.ModuleList([
            SimpleExpert(hidden_size, hidden_size * 4)
            for _ in range(num_experts)
        ])
        
        # Router - decides which expert to use
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
    
    def forward(self, x):
        batch_size, seq_length, hidden_size = x.shape
        
        # Flatten for easier processing
        x_flat = x.view(-1, hidden_size)  # (batch*seq_length, hidden_size)
        
        # 1. Decide which experts to use for each token
        router_scores = self.router(x_flat)  # (batch*seq_length, num_experts)
        router_probs = F.softmax(router_scores, dim=-1)
        
        # 2. Pick top experts for each token
        top_probs, top_indices = torch.topk(router_probs, self.experts_per_token, dim=-1)
        
        # Normalize probabilities
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
        
        # 3. Process tokens through selected experts
        output = torch.zeros_like(x_flat)
        
        for token_idx in range(x_flat.shape[0]):
            token = x_flat[token_idx:token_idx+1]  # (1, hidden_size)
            
            # Get this token's expert choices
            expert_indices = top_indices[token_idx]  # (experts_per_token,)
            expert_weights = top_probs[token_idx]    # (experts_per_token,)
            
            # Process through each selected expert
            token_output = torch.zeros_like(token)
            for i in range(self.experts_per_token):
                expert_idx = expert_indices[i]
                weight = expert_weights[i]
                
                expert_result = self.experts[expert_idx](token)
                token_output += weight * expert_result
            
            output[token_idx] = token_output.squeeze(0)
        
        return output.view(batch_size, seq_length, hidden_size)

# ================================
# 6. Simple Transformer Block
# ================================

class SimpleTransformerBlock(nn.Module):
    """One transformer layer with attention and MLP/MoE"""
    
    def __init__(self, hidden_size, num_heads, head_dim, use_moe=False):
        super().__init__()
        
        # Layer norms
        self.attention_norm = SimpleRMSNorm(hidden_size)
        self.mlp_norm = SimpleRMSNorm(hidden_size)
        
        # Multi-query attention
        self.attention = SimpleMultiQueryAttention(hidden_size, num_heads, head_dim)
        
        # MLP or MoE
        if use_moe:
            self.mlp = SimpleMixtureOfExperts(hidden_size)
        else:
            # Regular MLP
            mlp_size = hidden_size * 4
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, mlp_size, bias=False),
                nn.SiLU(),
                nn.Linear(mlp_size, hidden_size, bias=False)
            )
    
    def forward(self, x):
        # Attention with residual connection
        attention_input = self.attention_norm(x)
        attention_output = self.attention(attention_input)
        x = x + attention_output # Residual connection
        
        # MLP with residual connection
        mlp_input = self.mlp_norm(x)
        mlp_output = self.mlp(mlp_input)
        x = x + mlp_output
        
        return x

# ================================
# 7. Simple DeepSeek V2 Model
# ================================

class SimpleDeepSeekV2(nn.Module):
    """Complete model - put it all together!"""
    
    def __init__(self, vocab_size, hidden_size, num_heads, num_layers, head_dim, moe_layers=None):
        super().__init__()
        
        # Token embeddings
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        
        # Transformer blocks
        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            use_moe = moe_layers is not None and layer_idx in moe_layers
            layer = SimpleTransformerBlock(hidden_size, num_heads, head_dim, use_moe)
            self.layers.append(layer)
        
        # Final layer norm
        self.final_norm = SimpleRMSNorm(hidden_size)
        
        # Output projection to vocabulary
        self.output_proj = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # Tie input and output embeddings (saves parameters)
        self.output_proj.weight = self.embeddings.weight
    
    def forward(self, input_ids):
        # 1. Convert tokens to embeddings
        x = self.embeddings(input_ids)  # (batch, seq_length, hidden_size)
        
        # 2. Pass through transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # 3. Final normalization
        x = self.final_norm(x)
        
        # 4. Project to vocabulary logits
        logits = self.output_proj(x)  # (batch, seq_length, vocab_size)
        
        return logits

# ================================
# 8. Create and Test Model
# ================================

def create_simple_model():
    """Create a small model for testing"""
    return SimpleDeepSeekV2(
        vocab_size=1000,    # Small vocabulary
        hidden_size=256,    # Hidden dimension
        num_heads=4,        # Number of attention heads
        num_layers=6,       # Number of transformer layers
        head_dim=64,        # Dimension per attention head
        moe_layers=[2, 4]   # Use MoE in layers 2 and 4
    )

if __name__ == "__main__":
    # Create model
    model = create_simple_model()
    
    # Test input
    batch_size = 2
    seq_length = 10
    input_tokens = torch.randint(0, 1000, (batch_size, seq_length))
    
    # Forward pass
    print("Testing Simple DeepSeek V2...")
    print(f"Input shape: {input_tokens.shape}")
    
    with torch.no_grad():
        output = model(input_tokens)
        
    print(f"Output shape: {output.shape}")
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    print("✅ Model works!")
    
    # Show the memory savings of Multi-Query Attention
    print(f"\n💡 Memory Savings:")
    print(f"Traditional Multi-Head: {4} heads × {64} dim × 2 (K,V) = {4*64*2} parameters per token")
    print(f"Multi-Query Attention: {1} shared × {64} dim × 2 (K,V) = {1*64*2} parameters per token")
    print(f"Savings: {(4*64*2)/(1*64*2):.0f}x less memory for K,V cache!")
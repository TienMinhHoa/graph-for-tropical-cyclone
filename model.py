import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from torch.optim import AdamW
import torchmetrics
from typing import Optional
import math
from torch.nn.parameter import Parameter
from torch.nn import Module


class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True, learnable_coef=None):
        super(GraphConvolution, self).__init__()
        if learnable_coef is None:
            self.register_buffer('input_coef', torch.tensor(0.458))
        else:
            self.input_coef = Parameter(torch.tensor(learnable_coef))
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        """
        input: (B, N, F) or (N, F)
        adj: (B, N, N) or (N, N)
        """
        residual = input.clone()
        residual = self.linear(residual)
        
        # Handle batched or unbatched input
        if input.dim() == 3:  # Batched: (B, N, F)
            batch_size = input.size(0)
            # Reshape for batch matrix multiplication
            support = torch.matmul(input, self.weight)  # (B, N, out_features)
            
            if adj.dim() == 2:  # Shared adjacency matrix
                output = torch.matmul(adj, support)  # Broadcast over batch
            else:  # Batched adjacency matrices (B, N, N)
                output = torch.bmm(adj, support)  # (B, N, out_features)
        else:  # Unbatched: (N, F)
            support = torch.mm(input, self.weight)
            if adj.is_sparse:
                output = torch.spmm(adj, support)
            else:
                output = torch.mm(adj, support)
        
        coef = F.sigmoid(self.input_coef)
        if self.bias is not None:
            return (1-coef)*(output + self.bias) + coef*residual
        else:
            return (1-coef)*output + coef*residual

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class GCN(nn.Module):
    """
    GCN with residual connections and learnable mixing coefficients
    """
    def __init__(self, input_dim=228, hidden_dims=[128, 64], num_classes=2, dropout: float = 0.5, learnable_coef=None):
        super(GCN, self).__init__()
        
        # Output 32-dimensional features to feed into GRU
        output_dim = 32
        
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            in_feat = input_dim if i == 0 else hidden_dims[i-1]
            self.layers.append(GraphConvolution(in_feat, hidden_dims[i], learnable_coef=learnable_coef))
        self.layers.append(GraphConvolution(hidden_dims[-1], output_dim, learnable_coef=learnable_coef))
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, input_dim)
        adj: (N, N) or (B, N, N)
        """
        for idx, layer in enumerate(self.layers[:-1]):
            x = layer(x, adj)
            x = self.relu(x)
            x = self.dropout(x)
        x = self.layers[-1](x, adj)
        
        return x

class MERRA2GCN(L.LightningModule):
    """
    Lightning module for MERRA2 typhoon detection using GCN
    """
    
    def __init__(self,
                 input_dim: int = 228,
                 hidden_dims: list = [128, 64],
                 num_classes: int = 2,
                 dropout: float = 0,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-4,
                 pos_weight: Optional[float] = None,
                 num_patches: int = 12,
                 patch_bias: Optional[torch.Tensor] = None,
                 use_bias: bool = False,
                 normalize_adj: bool = True,
                 cnn_encode: bool = True,
                 crop_image_size: int = 8,
                 use_A: int = 0,
                 init_A_weights: Optional[torch.Tensor] = None,
                 learnable_coef: Optional[bool] = False
    ):
        """
        Initialize MERRA2 GCN model
        
        Args:
            input_dim: Input feature dimension (228 channels)
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of classes (2 for binary)
            dropout: Dropout probability
            learning_rate: Learning rate
            weight_decay: L2 regularization weight
            pos_weight: Weight for positive class. Use (Nneg/Npos)
            num_patches: Number of patches
            patch_bias: Pre-computed patch bias (num_patches,) with typhoon probability for each patch
            use_bias: Whether to use patch bias at all (if False, no bias parameter/buffer is created)
            normalize_adj: Whether to normalize combined adjacency matrix (default: True)
        """
        super().__init__()
        self.save_hyperparameters(ignore=['patch_bias'])
        
        self.normalize_adj = normalize_adj
        self.use_bias = use_bias
        self.crop_image_size = crop_image_size
        self.use_A = use_A
        # Learnable weights for combining 3 adjacency matrices
        # Initialize with equal weights (will be softmax normalized)
        if self.use_A == 3 and init_A_weights is not None:
            if learnable_coef:
                self.adj_weights_raw = nn.Parameter(init_A_weights).requires_grad_(True)  # Will be softmax normalized
            else: 
                self.register_buffer('adj_weights_raw', init_A_weights)  # Not learnable, just a fixed buffer
            print(f"Adjacency combination: LEARNED_WEIGHTED (3 learnable weights, softmax normalized)")
        elif self.use_A != 0:
            self.adj_weights_raw = nn.Parameter(torch.ones(use_A))  # Will be softmax normalized
            print(f"Adjacency combination: LEARNED_WEIGHTED (3 learnable weights, softmax normalized)")
        else:
            self.adj_weights_raw = None
        # CNN encoder to compress (channels, ysize, xsize) to 128 features
        # Input: (batch*timesteps*num_patches, channels, ysize, xsize)
        # Output: (batch*timesteps*num_patches, 128)
        self.cnn_encode = cnn_encode
        if self.cnn_encode:
            self.cnn_encoder = nn.Sequential(
                # First conv block: channels -> 64
                nn.Conv2d(input_dim, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # Reduce spatial size by 2x
                
                # Second conv block: 64 -> 128
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # Reduce spatial size by 2x
                
                # Third conv block: 128 -> 128
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),  # Global average pooling -> (batch, 128, 1, 1)
            )
            print(f"CNN Encoder: Compressing (channels={input_dim}, ysize, xsize) -> 128 features")
        
        # Model - GCN now expects 128-dim input from CNN encoder
        self.gcn = GCN(
            input_dim=128 if self.cnn_encode else (self.crop_image_size**2)*228,  # Changed from input_dim to 128 (CNN output)
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=dropout,
            learnable_coef=None,  # Use default 0.458 or set to specific value to make it learnable
        )
        
        # GRU for temporal aggregation
        # Input: (batch, timesteps, num_patches, 32) -> reshape to (batch*num_patches, timesteps, 32)
        # Output: (batch*num_patches, gru_hidden_dim)
        self.gru_hidden_dim = 32
        self.gru = nn.GRU(
            input_size=32,  # Each timestep has 32 features from GCN output
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.5
        )
        
        # Temporal features: sin/cos day-of-year with K frequencies + month embedding
        # K frequencies: captures annual, semi-annual, quarterly, etc. cycles
        self.K_temporal_freq = 4  # Number of frequencies for sin/cos encoding
        self.month_emb_dim = 4    # Month embedding dimension
        
        # Month embedding: 12 months -> month_emb_dim vector (learnable)
        self.month_emb = nn.Embedding(12, self.month_emb_dim)
        
        # Total temporal features: 2*K (sin/cos pairs) + month_emb_dim
        self.temporal_feature_dim = 2 * self.K_temporal_freq + self.month_emb_dim
        print(f"Temporal features: {self.temporal_feature_dim} dims (sin/cos K={self.K_temporal_freq}: {2*self.K_temporal_freq} dims + month_emb: {self.month_emb_dim} dims)")
        
        # FiLM (Feature-wise Linear Modulation): modulate GRU features based on temporal context
        # This allows patch features to be adjusted differently based on season/time
        # FiLM generates gamma (scale) and beta (shift) from temporal features
        self.film_layer = nn.Sequential(
            nn.Linear(self.temporal_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2 * self.gru_hidden_dim)  # Output: [gamma, beta] each of size gru_hidden_dim
        )
        print(f"FiLM layer: ENABLED (temporal {self.temporal_feature_dim} -> gamma/beta {self.gru_hidden_dim} for feature modulation)")
        
        # Final prediction layer: FiLM-modulated GRU features (32) + temporal features (12) -> 1
        # Note: When use_bias=True, bias is gated and added to model logit (not concatenated)
        if self.use_bias:
            final_input_dim = self.gru_hidden_dim + self.temporal_feature_dim
        else:
            final_input_dim = self.gru_hidden_dim
        
        self.final_layer = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(final_input_dim, 1)
        )
        
        # Bias gating network (context-aware): decides when to trust the prior bias
        # Input: GRU features + temporal features -> Output: gate value in [0,1]
        if use_bias:
            self.bias_gate = nn.Sequential(
                nn.Linear(self.gru_hidden_dim + self.temporal_feature_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
            print(f"Bias gating network: ENABLED (context-aware gating with {self.gru_hidden_dim + self.temporal_feature_dim} -> 32 -> 1)")
        else:
            self.bias_gate = None
        
        # Patch bias: (num_patches,)
        if self.use_bias:
            if patch_bias is not None:
                # Convert probability to logit: logit(p) = log(p / (1-p))
                # Handle edge cases: clip probability to avoid log(0) or division by zero
                p_clipped = torch.clamp(patch_bias, min=1e-7, max=1-1e-7)
                logit_bias = torch.log(p_clipped / (1.0 - p_clipped))
                
                # Always register as fixed buffer - will be used as feature
                self.register_buffer('patch_bias', logit_bias)
                print(f"Patch bias mode: FEATURE (buffer, concatenated to input features)")
                print(f"  Shape: {logit_bias.shape}, Logit range: [{logit_bias.min():.4f}, {logit_bias.max():.4f}]")
            else:
                # Initialize with zeros (neutral bias in logit space)
                self.register_buffer('patch_bias', torch.zeros(num_patches))
                print(f"Patch bias mode: FEATURE (initialized to zeros)")
        else:
            # No bias at all - don't create any parameter or buffer
            self.patch_bias = None
            print(f"Patch bias: DISABLED (no bias parameter/buffer created)")
        
        # Note: Adjacency matrices are now provided by the data loader
        # No need to create static grid adjacency matrix
        
        # Loss function with sqrt-scale weighting for class imbalance
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)
            self.register_buffer('pos_weight_tensor', pos_weight_tensor)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
            self.threshold = 0.5  # Default threshold
        else:
            self.criterion = nn.BCEWithLogitsLoss()
            self.threshold = 0.5  # Default threshold
        
        # Metrics
        self.train_acc = torchmetrics.Accuracy(task="binary")
        self.val_acc = torchmetrics.Accuracy(task="binary")
        self.test_acc = torchmetrics.Accuracy(task="binary")
        
        # Use multiclass task with num_classes=2 to get per-class metrics
        self.train_f1 = torchmetrics.F1Score(task="multiclass", num_classes=2, average=None)
        self.val_f1 = torchmetrics.F1Score(task="multiclass", num_classes=2, average=None)
        self.test_f1 = torchmetrics.F1Score(task="multiclass", num_classes=2, average=None)
        
        self.train_precision = torchmetrics.Precision(task="multiclass", num_classes=2, average=None)
        self.val_precision = torchmetrics.Precision(task="multiclass", num_classes=2, average=None)
        self.test_precision = torchmetrics.Precision(task="multiclass", num_classes=2, average=None)
        
        self.train_recall = torchmetrics.Recall(task="multiclass", num_classes=2, average=None)
        self.val_recall = torchmetrics.Recall(task="multiclass", num_classes=2, average=None)
        self.test_recall = torchmetrics.Recall(task="multiclass", num_classes=2, average=None)
    

    def _normalize_adjacency_matrix(self, adj_matrix: torch.Tensor) -> torch.Tensor:
        num_nodes = adj_matrix.shape[0]
        
        # Add self-loops
        adj = adj_matrix + torch.eye(num_nodes, dtype=adj_matrix.dtype, device=adj_matrix.device)

        # Degree
        degree = adj.sum(dim=1)

        # D^{-1/2}
        degree_inv_sqrt = degree.pow(-0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.

        # Normalize: D^{-1/2} A D^{-1/2}
        adj = adj * degree_inv_sqrt.unsqueeze(0)
        adj = adj * degree_inv_sqrt.unsqueeze(1)

        return adj

        
    def forward(self, x: torch.Tensor, adj_matrices: tuple, filenames: list = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input features (batch_size, timesteps, channels, ysize, xsize, num_patches)
            adj_matrices: Tuple of (cosine_matrix, spatial_matrix, temporal_matrix, normalize_flag)
                - Each matrix has shape (batch_size, num_nodes, num_nodes)
                - normalize_flag: Boolean indicating whether to normalize combined matrix
            filenames: List of filenames (batch_size,) in format 'merra2_YYYYMMDD_HH_MM.pt'
            
        Returns:
            Raw logits (batch_size, num_patches, 1) for binary classification
            Note: Apply sigmoid to get probabilities
            
        Node Indexing Convention (must match adjacency matrix calculation):
            Nodes are indexed as: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
            - First all patches at timestep 0, then all patches at timestep 1, etc.
            - This ensures alignment with adjacency matrices computed in the same order
            
        """

        # Input: (batch_size, timesteps, channels, ysize, xsize, num_patches) 
        batch_size, timesteps, channels, ysize, xsize, num_patches = x.shape
        
        # Step 1: Rearrange to (batch_size, timesteps, num_patches, channels, ysize, xsize)
        x = x.permute(0, 1, 5, 2, 3, 4)  # (B, T, P, C, Y, X)
        
        # Step 2: Reshape to (batch_size*timesteps*num_patches, channels, ysize, xsize) for CNN
        x = x.reshape(batch_size * timesteps * num_patches, channels, ysize, xsize)
        
        # Step 3: Apply CNN encoder to compress to 128 features
        if self.cnn_encode:
            x = self.cnn_encoder(x)  # (batch*timesteps*num_patches, 128, 1, 1)
            x = x.squeeze(-1).squeeze(-1)  # (batch*timesteps*num_patches, 128)
            num_features = 128
        else:
            x = x.reshape(batch_size * timesteps * num_patches, channels * ysize * xsize)
            num_features = channels * ysize * xsize
        
        # Step 4: Reshape to (batch_size, timesteps*num_patches, 128)
        # This creates order: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
        num_nodes = timesteps * num_patches
        x = x.reshape(batch_size, num_nodes, num_features)
        
        # Debug print (only occasionally to avoid spam)
        if hasattr(self, '_debug_matrix_count'):
            self._debug_matrix_count += 1
        else:
            self._debug_matrix_count = 0
            
        # Combine 3 adjacency matrices into 1
        # adj_matrices is a tuple: (cosine_sim, spatial_dist, temporal_dist)
        # Each matrix has shape: (batch_size, num_nodes, num_nodes)
        if self.use_A == 0:
            adj_combined = torch.eye(adj_matrices[0].shape[-1], device=adj_matrices[0].device)  # Identity matrix
        elif self.use_A == 1:
            cosine_adj = adj_matrices[0]
            adj_combined = cosine_adj
        elif self.use_A == 2:
            cosine_adj, spatial_adj = adj_matrices[:2]
            adj_weights = F.softmax(self.adj_weights_raw, dim=0)
            adj_combined = (adj_weights[0] * cosine_adj +
                        adj_weights[1] * spatial_adj)
        elif self.use_A == 3:
            cosine_adj, spatial_adj, temporal_adj = adj_matrices            
            # Apply softmax to get normalized weights that sum to 1
            adj_weights = F.softmax(self.adj_weights_raw, dim=0)
            
            # Weighted combination of adjacency matrices
            # adj = w1 * cosine + w2 * spatial + w3 * temporal
            adj_combined = (adj_weights[0] * cosine_adj + 
                        adj_weights[1] * spatial_adj + 
                        adj_weights[2] * temporal_adj)
        elif self.use_A == 4:
            cosine_adj, _, temporal_adj = adj_matrices
            adj_weights = F.softmax(torch.tensor([self.adj_weights_raw[0], self.adj_weights_raw[2]]), dim=0)
            adj_combined = (adj_weights[0] * cosine_adj +
                        adj_weights[1] * temporal_adj)
        # Apply normalization to combined matrix if requested
        if self.normalize_adj and self.use_A != 0:
            # Normalize each matrix in the batch
            if adj_combined.dim() == 3:  # Batched: (B, N, N)
                normalized_adjs = []
                for i in range(adj_combined.size(0)):
                    normalized_adj = self._normalize_adjacency_matrix(adj_combined[i])
                    normalized_adjs.append(normalized_adj)
                adj_combined = torch.stack(normalized_adjs, dim=0)
            else:  # Single matrix: (N, N)
                adj_combined = self._normalize_adjacency_matrix(adj_combined)
        
        # if self._debug_matrix_count < 3:  # Print only first few times
        #     print(f"DEBUG: Input reshaped to: {x.shape}")
        #     print(f"DEBUG: Adjacency matrices shapes: cosine={cosine_adj.shape}, spatial={spatial_adj.shape}, temporal={temporal_adj.shape}")
        #     print(f"DEBUG: Adjacency weights: {adj_weights.detach().cpu().numpy()} (cosine, spatial, temporal)")
        #     print(f"DEBUG: Combined adjacency shape: {adj_combined.shape}")
        #     print(f"DEBUG: Normalize combined matrix: {self.normalize_adj}")
        #     print(f"DEBUG: num_nodes={num_nodes} (timesteps={timesteps} * num_patches={num_patches})")
        #     print(f"DEBUG: num_features={num_features} (channels={channels} * ysize={ysize} * xsize={xsize})")
        #     print(f"DEBUG: Node order: [patch0_t0, patch1_t0, ..., patch{num_patches-1}_t0, patch0_t1, ...]")
        
        adj = adj_combined
        
        # Apply GCN
        output = self.gcn(x, adj)  # (batch, timesteps*num_patches, 32)
        
        # Reshape output to (batch, timesteps, num_patches, 32)
        output = output.reshape(batch_size, timesteps, num_patches, -1)
        
        # Reverse timesteps: currently [t-1, t-2, ..., t-7] -> need [t-7, t-6, ..., t-1]
        # Flip along timesteps dimension (dim=1)
        output = torch.flip(output, dims=[1])  # (batch, timesteps, num_patches, 32)
        
        # Aggregate across timesteps using GRU
        # Reshape for GRU: (batch*num_patches, timesteps, 32)
        output_for_gru = output.permute(0, 2, 1, 3).reshape(batch_size * num_patches, timesteps, 32)
        
        # Apply GRU - take last hidden state
        gru_output, _ = self.gru(output_for_gru)  # gru_output: (batch*num_patches, timesteps, gru_hidden_dim)
        gru_last = gru_output[:, -1, :]  # Take last timestep: (batch*num_patches, gru_hidden_dim)
        
        # Reshape back to (batch, num_patches, gru_hidden_dim)
        gru_features = gru_last.reshape(batch_size, num_patches, self.gru_hidden_dim)
        
        # Extract temporal features from filenames
        if filenames is not None and self.use_bias:
            temporal_features = self._extract_temporal_features(filenames)  # (batch, temporal_feature_dim)
            # Expand to (batch, num_patches, temporal_feature_dim) - same for all patches
            temporal_features = temporal_features.unsqueeze(1).expand(-1, num_patches, -1)
        else:
            # If no filenames, use zeros
            temporal_features = torch.zeros(
                batch_size, num_patches, self.temporal_feature_dim,
                device=gru_features.device, dtype=gru_features.dtype
            )
        
        # Apply FiLM (Feature-wise Linear Modulation):
        # Temporal features modulate GRU features differently for each patch
        # This captures seasonal/temporal variations in typhoon patterns across different regions
        
        # Generate FiLM parameters from temporal features
        # temporal_features: (batch, num_patches, temporal_feature_dim)
        if self.use_bias:
            film_params = self.film_layer(temporal_features)  # (batch, num_patches, 2*gru_hidden_dim)
            
            # Split into gamma (scale) and beta (shift)
            gamma, beta = torch.chunk(film_params, 2, dim=-1)  # Each: (batch, num_patches, gru_hidden_dim)
            
            # Apply FiLM modulation: modulated_features = gamma * gru_features + beta
            gru_features_modulated = gamma * gru_features + beta  # (batch, num_patches, gru_hidden_dim)
            
            # Concatenate modulated GRU features with temporal features
            x0 = torch.cat([gru_features_modulated, temporal_features], dim=-1)  # (batch, num_patches, gru_hidden_dim + temporal_feature_dim)
        else:
            x0 = gru_features
        # Apply final layer to get model logit
        model_logit = self.final_layer(x0)  # (batch, num_patches, 1)
        
        # Apply context-aware bias gating if use_bias is True
        if self.use_bias:
            # Compute gate: decides how much to trust the prior bias based on context
            gate = torch.sigmoid(self.bias_gate(x0))  # (batch, num_patches, 1) in [0,1]
            
            # Expand patch bias to match batch size: (num_patches,) -> (1, num_patches, 1) -> (batch, num_patches, 1)
            bias = self.patch_bias.view(1, -1, 1).expand_as(model_logit)
            
            # Final logit = model_logit + gate * bias
            # When gate=1, fully trust the prior bias; when gate=0, ignore the bias
            output = model_logit + gate * bias  # (batch, num_patches, 1)
        else:
            output = model_logit
        
        # Return output and None for bias_batch (no longer used in loss)
        return output, None
    
    def _extract_temporal_features(self, filenames: list) -> torch.Tensor:
        """
        Extract temporal features from filenames.
        
        Args:
            filenames: List of filenames (batch_size,) in format 'merra2_YYYYMMDD_HH_MM.pt'
            
        Returns:
            Temporal features tensor (batch_size, temporal_feature_dim)
            - Sin/cos encoding of day-of-year with K frequencies: 2*K dims
            - Month embedding (learned): month_emb_dim dims
            Total: 2*K + month_emb_dim dims
        """
        import datetime
        import math
        
        batch_size = len(filenames)
        day_of_year_list = []
        month_idx_list = []
        
        for filename in filenames:
            # Parse filename: 'merra2_19800628_18_00.pt' -> '19800628'
            date_str = filename.split('_')[1]  # '19800628'
            year = int(date_str[0:4])
            month = int(date_str[4:6])
            day = int(date_str[6:8])
            
            # Calculate day of year (1-366)
            date_obj = datetime.date(year, month, day)
            day_of_year = date_obj.timetuple().tm_yday
            
            day_of_year_list.append(day_of_year)
            month_idx_list.append(month - 1)  # 0-indexed (0-11)
        
        # Get device from model parameters
        device = next(self.gcn.parameters()).device if hasattr(self, 'gcn') else 'cpu'
        
        # Convert to tensors
        day_of_year_tensor = torch.tensor(day_of_year_list, dtype=torch.float32, device=device)  # (batch_size,)
        month_idx_tensor = torch.tensor(month_idx_list, dtype=torch.long, device=device)  # (batch_size,)
        
        # Compute sin/cos features for day-of-year with multiple frequencies
        # Normalized day: d ∈ [0, 1]
        d_normalized = (day_of_year_tensor - 1) / 365.0  # 0-indexed, normalize to [0, 1]
        
        sincos_features = []
        for k in range(1, self.K_temporal_freq + 1):
            # Frequency k: captures cycles with period 365/k days
            # k=1: annual cycle, k=2: semi-annual, k=4: quarterly, etc.
            angle = 2 * math.pi * k * d_normalized
            sincos_features.append(torch.sin(angle))  # (batch_size,)
            sincos_features.append(torch.cos(angle))  # (batch_size,)
        
        # Stack sin/cos features: (batch_size, 2*K)
        sincos_features = torch.stack(sincos_features, dim=1)  # (batch_size, 2*K)
        
        # Get month embeddings: (batch_size,) -> (batch_size, month_emb_dim)
        month_embeddings = self.month_emb(month_idx_tensor)  # (batch_size, month_emb_dim)
        
        # Concatenate sin/cos features with month embeddings
        temporal_features = torch.cat([sincos_features, month_embeddings], dim=1)  # (batch_size, 2*K + month_emb_dim)
        
        return temporal_features
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        x, y, adj_matrices, filenames = batch
        
        # Forward pass
        logits, _ = self(x, adj_matrices, filenames)  # (batch, patches, 1), None
        
        # Flatten for loss calculation
        logits_flat = logits.view(-1)  # (batch*patches,)
        y_flat = y.view(-1).float()  # (batch*patches,) - convert to float for BCE
        
        # Debug prints
        if batch_idx < 3:  # Only print for first few batches to avoid spam
            print(f"TRAIN Step {batch_idx}:")
            print(f"  logits shape: {logits.shape}, logits_flat shape: {logits_flat.shape}")
            print(f"  y shape: {y.shape}, y_flat shape: {y_flat.shape}")
            print(f"  logits_flat range: [{logits_flat.min():.4f}, {logits_flat.max():.4f}]")
            print(f"  y_flat values: {y_flat.unique()} (counts: {[(y_flat == v).sum().item() for v in y_flat.unique()]})")
            print(f"  sigmoid(logits_flat) range: [{torch.sigmoid(logits_flat).min():.4f}, {torch.sigmoid(logits_flat).max():.4f}]")
        
        # Calculate BCE loss (no KL loss needed since bias is now a feature)
        loss = self.criterion(logits_flat, y_flat)
        
        # Log loss
        batch_size = x.size(0)
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        # Get predictions (apply sigmoid then threshold at optimal threshold)
        preds = (torch.sigmoid(logits_flat) > self.threshold).long()
        
        # Debug predictions
        if batch_idx < 3:
            probs = torch.sigmoid(logits_flat)
            print(f"  predictions: {preds.unique()} (counts: {[(preds == v).sum().item() for v in preds.unique()]})")
            print(f"  prob > {self.threshold:.3f}: {(probs > self.threshold).sum().item()}/{len(probs)} ({100*(probs > self.threshold).float().mean():.1f}%)")
        
       
        # Update metrics
        # For binary accuracy, use float targets
        # For multiclass metrics, convert targets to long
        y_long = y_flat.long()

        self.train_acc(preds, y_long)
        self.train_f1(preds, y_long)
        self.train_precision(preds, y_long)
        self.train_recall(preds, y_long)
        
        # Log accuracy metric
        self.log('train_acc', self.train_acc, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_train_epoch_end(self):
        """Called at the end of training epoch to log per-class metrics."""
        print(f"Model: on_train_epoch_end called")
        

        # Compute and log per-class metrics
        f1_scores = self.train_f1.compute()
        precision_scores = self.train_precision.compute()
        recall_scores = self.train_recall.compute()
        
        print(f"Train F1 scores shape: {f1_scores.shape}, values: {f1_scores}")
        print(f"Train precision scores shape: {precision_scores.shape}, values: {precision_scores}")
        print(f"Train recall scores shape: {recall_scores.shape}, values: {recall_scores}")
        
        # With multiclass task, should always get 2 values for 2 classes
        if f1_scores.numel() >= 2:
            self.log('train_f1_class0', f1_scores[0], on_epoch=True, sync_dist=True)
            self.log('train_f1_class1', f1_scores[1], on_epoch=True, sync_dist=True)
            
        if precision_scores.numel() >= 2:
            self.log('train_precision_class0', precision_scores[0], on_epoch=True, sync_dist=True)
            self.log('train_precision_class1', precision_scores[1], on_epoch=True, sync_dist=True)
            
        if recall_scores.numel() >= 2:
            self.log('train_recall_class0', recall_scores[0], on_epoch=True, sync_dist=True)
            self.log('train_recall_class1', recall_scores[1], on_epoch=True, sync_dist=True)
        
        # Reset per-class metrics manually since we used .compute()
        self.train_f1.reset()
        self.train_precision.reset()
        self.train_recall.reset()

        
        if self.use_A == 4:
            adj_weights = F.softmax(torch.tensor([self.adj_weights_raw[0], self.adj_weights_raw[2]]), dim=0)
            self.log(f'adj_weight_Sim', adj_weights[0].item(), on_epoch=True, prog_bar=True)
            self.log(f'adj_weight_Temporal', adj_weights[1].item(), on_epoch=True, prog_bar=True)
    
        elif self.use_A > 0:
            dict_A = {
                0: "Sim",
                1: "Spatial",
                2: "Temporal"
            }
            adj_weights = F.softmax(self.adj_weights_raw, dim=0)
            for i in range(self.use_A):
                self.log(f'adj_weight_{dict_A[i]}', adj_weights[i].item(), on_epoch=True, prog_bar=True)
        
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        x, y, adj_matrices, filenames = batch
        
        # Forward pass
        logits, _ = self(x, adj_matrices, filenames)
        
        # Flatten for loss calculation
        logits_flat = logits.view(-1)
        y_flat = y.view(-1).float()
        
        # Debug prints
        if batch_idx < 2:  # Only print for first few batches
            print(f"VAL Step {batch_idx}:")
            print(f"  logits_flat shape: {logits_flat.shape}, y_flat shape: {y_flat.shape}")
            print(f"  logits_flat range: [{logits_flat.min():.4f}, {logits_flat.max():.4f}]")
            print(f"  y_flat values: {y_flat.unique()} (counts: {[(y_flat == v).sum().item() for v in y_flat.unique()]})")
            print(f"  sigmoid(logits_flat) range: [{torch.sigmoid(logits_flat).min():.4f}, {torch.sigmoid(logits_flat).max():.4f}]")
        
        # Calculate loss
        loss = self.criterion(logits_flat, y_flat)
        # Get predictions
        preds = (torch.sigmoid(logits_flat) > self.threshold).long()
        
        # Debug predictions
        if batch_idx < 2:
            probs = torch.sigmoid(logits_flat)
            print(f"  predictions: {preds.unique()} (counts: {[(preds == v).sum().item() for v in preds.unique()]})")
            print(f"  prob > {self.threshold:.3f}: {(probs > self.threshold).sum().item()}/{len(probs)} ({100*(probs > self.threshold).float().mean():.1f}%)")
        
        # Update metrics      
        
        # For multiclass metrics, convert targets to long
        y_long = y_flat.long()

        self.val_acc(preds, y_long)
        self.val_f1(preds, y_long)
        self.val_precision(preds, y_long)
        self.val_recall(preds, y_long)
        
        # Log metrics
        batch_size = x.size(0)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log('val_acc', self.val_acc, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch to log per-class metrics."""
        print(f"Model: on_validation_epoch_end called")
        
        # Compute and log per-class metrics
        f1_scores = self.val_f1.compute()
        precision_scores = self.val_precision.compute()
        recall_scores = self.val_recall.compute()
        
        print(f"Val F1 scores shape: {f1_scores.shape}, values: {f1_scores}")
        print(f"Val precision scores shape: {precision_scores.shape}, values: {precision_scores}")
        print(f"Val recall scores shape: {recall_scores.shape}, values: {recall_scores}")
        
        # Log per-class metrics if they have multiple values
        if f1_scores.numel() >= 2:
            self.log('val_f1_class0', f1_scores[0], on_epoch=True, sync_dist=True)
            self.log('val_f1_class1', f1_scores[1], on_epoch=True, sync_dist=True)
            
        if precision_scores.numel() >= 2:
            self.log('val_precision_class0', precision_scores[0], on_epoch=True, sync_dist=True)
            self.log('val_precision_class1', precision_scores[1], on_epoch=True, sync_dist=True)
            
        if recall_scores.numel() >= 2:
            self.log('val_recall_class0', recall_scores[0], on_epoch=True, sync_dist=True)
            self.log('val_recall_class1', recall_scores[1], on_epoch=True, sync_dist=True)
        
        # Reset per-class metrics manually since we used .compute()
        self.val_f1.reset()
        self.val_precision.reset()
        self.val_recall.reset()
    
    def test_step(self, batch, batch_idx):
        """Test step"""
        x, y, adj_matrices, filenames = batch
        
        # Forward pass
        logits, _ = self(x, adj_matrices, filenames)
        
        # Flatten for loss calculation
        logits_flat = logits.view(-1)
        y_flat = y.view(-1).float()
        
        # Debug prints
        if batch_idx < 2:  # Only print for first few batches
            print(f"TEST Step {batch_idx}:")
            print(f"  logits_flat shape: {logits_flat.shape}, y_flat shape: {y_flat.shape}")
            print(f"  logits_flat range: [{logits_flat.min():.4f}, {logits_flat.max():.4f}]")
            print(f"  y_flat values: {y_flat.unique()} (counts: {[(y_flat == v).sum().item() for v in y_flat.unique()]})")
            print(f"  sigmoid(logits_flat) range: [{torch.sigmoid(logits_flat).min():.4f}, {torch.sigmoid(logits_flat).max():.4f}]")
        
        # Calculate loss
        loss = self.criterion(logits_flat, y_flat)
        
        # Get predictions
        preds = (torch.sigmoid(logits_flat) > self.threshold).long()
        
        # Debug predictions
        if batch_idx < 2:
            probs = torch.sigmoid(logits_flat)
            print(f"  predictions: {preds.unique()} (counts: {[(preds == v).sum().item() for v in preds.unique()]})")
            print(f"  prob > {self.threshold:.3f}: {(probs > self.threshold).sum().item()}/{len(probs)} ({100*(probs > self.threshold).float().mean():.1f}%)")
        
        # Update metrics
        
        # For multiclass metrics, convert targets to long
        y_long = y_flat.long()

        self.test_acc(preds, y_long)
        self.test_f1(preds, y_long)
        self.test_precision(preds, y_long)
        self.test_recall(preds, y_long)
        
        
        # Log metrics
        batch_size = x.size(0)
        self.log('test_loss', loss, on_step=False, on_epoch=True, batch_size=batch_size)
        self.log('test_acc', self.test_acc, on_step=False, on_epoch=True, batch_size=batch_size)
        
        return {'test_loss': loss, 'preds': preds, 'targets': y_flat}
    
    def on_test_epoch_end(self):
        """Called at the end of test epoch to log per-class metrics."""
        # Compute and log per-class metrics
        f1_scores = self.test_f1.compute()
        precision_scores = self.test_precision.compute()
        recall_scores = self.test_recall.compute()
        
        # Log per-class metrics if they have multiple values  
        if f1_scores.numel() >= 2:
            self.log('test_f1_class0', f1_scores[0], on_epoch=True, sync_dist=True)
            self.log('test_f1_class1', f1_scores[1], on_epoch=True, sync_dist=True)
            
        if precision_scores.numel() >= 2:
            self.log('test_precision_class0', precision_scores[0], on_epoch=True, sync_dist=True)
            self.log('test_precision_class1', precision_scores[1], on_epoch=True, sync_dist=True)
            
        if recall_scores.numel() >= 2:
            self.log('test_recall_class0', recall_scores[0], on_epoch=True, sync_dist=True)
            self.log('test_recall_class1', recall_scores[1], on_epoch=True, sync_dist=True)
        
        # Reset per-class metrics manually since we used .compute()
        self.test_f1.reset()
        self.test_precision.reset()
        self.test_recall.reset()
    
    def configure_optimizers(self):
        """Configure optimizer (no scheduler)"""
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        # No scheduler - return only optimizer
        return optimizer
    
    def on_predict_start(self):
        """Khởi tạo list để chứa outputs khi bắt đầu predict"""
        self.predict_outputs = []

    def predict_step(self, batch, batch_idx):
        """Prediction step - Lưu các output"""
        x, y, adj_matrices, filenames = batch
        logits, _ = self(x, adj_matrices, filenames)  # (batch, patches, 1) - raw logits
        probs = torch.sigmoid(logits)  # Apply sigmoid to get probabilities
        probs = probs.squeeze(-1)  # (batch, patches) - probabilities
        
        # Đưa về CPU và lưu vào list để tránh tốn memory VRAM
        self.predict_outputs.append(probs.detach().cpu())
        
        return probs

    def on_predict_epoch_end(self):
        """Gộp các output lại, thực hiện cộng tổng và lưu tensor"""
        if not hasattr(self, 'predict_outputs') or not self.predict_outputs:
            return
            
        # Nối tất cả các batch lại (shape: [tổng_số_samples, num_patches])
        all_probs = torch.cat(self.predict_outputs, dim=0)
        
        # Cộng tổng dọc theo dimension của các samples (dim=0), kết quả là mảng (num_patches,)
        summed_probs = torch.sum(all_probs, dim=0)
        
        save_path = getattr(self, 'predict_save_path', "summed_predict_outputs.pt")
        torch.save(summed_probs, save_path)
        print(f"\n[INFO] Đã tính tổng outputs của {all_probs.shape[0]} samples.")
        print(f"[INFO] Đã lưu tensor tổng vào: {save_path} với shape: {summed_probs.shape}")
        
        # Xóa list giải phóng bộ nhớ
        self.predict_outputs.clear()

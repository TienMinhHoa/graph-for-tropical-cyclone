import os
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightning as L
from typing import Optional, Tuple, List
import numpy as np
import random
import ast


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_statistics_from_excel(stats_file: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Load normalization statistics from Excel file
    
    Args:
        stats_file: Path to Excel file containing Mean and Std columns
        
    Returns:
        Tuple of (mean_tensor, std_tensor) or (None, None) if failed
    """
    if not stats_file:
        print("No statistics file provided, using default normalization")
        return None, None
        
    try:
        # Read Excel file with Mean and Std columns
        stat_df = pd.read_excel(stats_file)
        
        # Extract means and stds from specific columns
        means = stat_df["Mean"].values.astype(np.float32)
        stds = stat_df["Std"].values.astype(np.float32)
        
        # Reshape for broadcasting: (channels, 1, 1)
        means = means.reshape(-1, 1, 1)
        stds = stds.reshape(-1, 1, 1)
        
        # Convert to tensors
        mean_tensor = torch.tensor(means, dtype=torch.float32)
        std_tensor = torch.tensor(stds, dtype=torch.float32)
        
        
        print(f"Mean tensor shape: {mean_tensor.shape}, Std tensor shape: {std_tensor.shape}")
        
        return mean_tensor, std_tensor
        
    except Exception as e:
        print(f"Warning: Could not load statistics from {stats_file}: {e}")
        print("Using default normalization (mean=0, std=1)")
        return None, None


def validate_tensor_shape(tensor: torch.Tensor, expected_dims: int, file_path: str) -> None:
    """
    Validate tensor shape
    
    Args:
        tensor: Tensor to validate
        expected_dims: Expected number of dimensions
        file_path: File path for error messages
        
    Raises:
        ValueError: If tensor shape is invalid
    """
    if len(tensor.shape) != expected_dims:
        raise ValueError(f"Expected {expected_dims}D tensor, got shape {tensor.shape} for {file_path}")


def load_and_validate_pt_file(file_path: str) -> torch.Tensor:
    """
    Load .pt file and validate it
    
    Args:
        file_path: Path to .pt file
        
    Returns:
        Loaded and validated tensor
        
    Raises:
        ValueError: If file path is invalid
        FileNotFoundError: If file doesn't exist
        RuntimeError: If loading fails
    """
    if pd.isna(file_path) or not file_path:
        raise ValueError(f"Invalid file path: {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        data = torch.load(file_path, map_location='cpu')
        
        # Convert to tensor if needed
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(data, dtype=torch.float32)
        
        # Ensure tensor is float32
        data = data.float()
        
        return data
        
    except Exception as e:
        raise RuntimeError(f"Error loading {file_path}: {e}")


def normalize_tensor_data(data: torch.Tensor, mean_tensor: torch.Tensor, 
                         std_tensor: torch.Tensor) -> torch.Tensor:
    """
    Normalize tensor data using statistics
    
    Args:
        data: Input tensor of shape (channels, height, width)
        mean_tensor: Mean tensor for normalization
        std_tensor: Standard deviation tensor for normalization
        
    Returns:
        Normalized tensor
        
    Raises:
        RuntimeError: If statistics don't match data shape
    """
    if mean_tensor is None or std_tensor is None:
        raise RuntimeError("Error: No normalization statistics found. Please provide the norm file.")
    
    # Ensure statistics match data dimensions exactly
    if mean_tensor.shape[0] != data.shape[0]:
        raise RuntimeError(f"Error: Statistics channels ({mean_tensor.shape[0]}) != data channels ({data.shape[0]}). Normalization file must match data shape exactly.")
    
    # Normalize the data: (data - mean) / std
    data = (data - mean_tensor) / (std_tensor + 1e-8)  # Add small epsilon to avoid division by zero
    
    # Replace any NaN values with 0 after normalization
    data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    return data


def split_indices_by_year(data: pd.DataFrame) -> Tuple[List[int], List[int]]:
    """
    Split dataset indices based on years using Year column if available, otherwise dataPath
    Train/Val: 1980-2016, Test: 2017-2023
    
    Args:
        data: DataFrame containing sample data with Year column or dataPath column
        
    Returns:
        Tuple of (train_val_indices, test_indices)
        
    Raises:
        RuntimeError: If year cannot be extracted from any sample
    """
    train_val_indices = []
    test_indices = []
    
    # Check if Year column exists in the DataFrame
    if 'Year' in data.columns:
        print("Using Year column for train/val/test split")
        for i in range(len(data)):
            year = data.iloc[i]['Year']
            
            if pd.isna(year):
                raise RuntimeError(f"Year is NaN for sample {i}")
            
            year = int(year)
            
            if 1980 <= year <= 2016:
                train_val_indices.append(i)
            elif 2017 <= year <= 2023:
                test_indices.append(i)
            else:
                print(f"Warning: Skipping sample {i} with year {year} (outside expected range)")

    else:
        raise RuntimeError("Neither 'Year' nor 'dataPath' column found in DataFrame. Cannot split by year.")
    
    return train_val_indices, test_indices


def coordinates_to_binary_label(coord) -> int:
    """
    Convert Coordinates column to binary label:
    - empty / [] / NaN => 0
    - non-empty coordinates => 1
    """
    if pd.isna(coord):
        return 0

    coord_str = str(coord).strip()

    if coord_str == "" or coord_str == "[]":
        return 0

    return 1

def split_train_val_indices(
    df: pd.DataFrame,
    train_val_indices: List[int],
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> Tuple[List[int], List[int]]:
    """
    Split train_val_indices into train and val using stratified labels
    generated from Coordinates column.
    """
    if "Coordinates" not in df.columns:
        raise ValueError("CSV must contain 'Coordinates' column for stratified split.")

    train_val_df = df.loc[train_val_indices].copy()

    stratify_labels = train_val_df["Coordinates"].apply(coordinates_to_binary_label).values

    unique_labels, counts = np.unique(stratify_labels, return_counts=True)
    label_count_dict = dict(zip(unique_labels, counts))

    print(f"Train/Val stratify label distribution before split: {label_count_dict}")
    from sklearn.model_selection import train_test_split
    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=val_ratio,
        random_state=random_state,
        shuffle=True,
        stratify=stratify_labels,
    )
   
    return list(train_indices), list(val_indices)

def crop_image_to_patches_with_labels(tensor: torch.Tensor, xsize: int, ysize: int, 
                                     stride_x: int = None, stride_y: int = None,
                                     typhoon_coordinates: List[Tuple[float, float]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Crop input tensor into smaller patches and calculate labels based on typhoon positions
    
    Args:
        tensor: Input tensor of shape (timesteps, channels, height, width)
        xsize: Width of each patch
        ysize: Height of each patch  
        stride_x: Horizontal stride (default: xsize for non-overlapping)
        stride_y: Vertical stride (default: ysize for non-overlapping)
        typhoon_coordinates: List of typhoon coordinates as (lat, lon) tuples
        
    Returns:
        Tuple of (patches_tensor, labels_tensor)
        patches_tensor: Shape (timesteps, channels, patch_height, patch_width, num_patches)
        labels_tensor: Shape (num_patches,) - binary labels for each patch
    """
    timesteps, channels, height, width = tensor.shape
    
    # Default to non-overlapping patches
    if stride_x is None:
        stride_x = xsize
    if stride_y is None:
        stride_y = ysize
    
    # Calculate number of patches
    num_patches_x = (width - xsize) // stride_x + 1
    num_patches_y = (height - ysize) // stride_y + 1
    num_patches = num_patches_x * num_patches_y
    
    # Initialize output tensors
    patches = torch.zeros(timesteps, channels, ysize, xsize, num_patches)
    labels = torch.zeros(num_patches, dtype=torch.long)
    
    # Calculate typhoon pixel coordinates if provided
    typhoon_pixels = []
    if typhoon_coordinates is not None and len(typhoon_coordinates) > 0:
        # Image coordinate mapping
        # Note: lat_min, lat_max, lon_min, lon_max are CENTER coordinates of corner pixels
        # The actual data coverage extends by half a pixel beyond these bounds
        lat_center_min, lat_center_max = 0, 30
        lon_center_min, lon_center_max = 100, 150
        
        # Calculate pixel spacing
        lat_per_pixel = (lat_center_max - lat_center_min) / (height - 1)  # 30/60 = 0.5 degrees/pixel
        lon_per_pixel = (lon_center_max - lon_center_min) / (width - 1)   # 50/80 = 0.625 degrees/pixel
        
        # Calculate actual bounds (extending by half pixel from center coordinates)
        lat_min = lat_center_min - lat_per_pixel / 2
        lat_max = lat_center_max + lat_per_pixel / 2
        lon_min = lon_center_min - lon_per_pixel / 2
        lon_max = lon_center_max + lon_per_pixel / 2
        
        # Convert each typhoon coordinate to pixel coordinates
        for typhoon_lat, typhoon_lon in typhoon_coordinates:
            # Map from geographic coordinates to pixel indices
            # Latitude decreases as pixel y increases (top to bottom)
            typhoon_pixel_y = int((lat_max - typhoon_lat) / lat_per_pixel)
            typhoon_pixel_x = int((typhoon_lon - lon_min) / lon_per_pixel)
            
            # Clamp to image bounds
            typhoon_pixel_y = max(0, min(typhoon_pixel_y, height - 1))
            typhoon_pixel_x = max(0, min(typhoon_pixel_x, width - 1))
            
            typhoon_pixels.append((typhoon_pixel_x, typhoon_pixel_y))
    
    # Extract patches and calculate labels
    # Cut from right to left, top to bottom
    patch_idx = 0
    for y in range(0, height - ysize + 1, stride_y):
        for x in range(width - xsize, -1, -stride_x):  # From right to left
            # Extract patch
            patch = tensor[:, :, y:y+ysize, x:x+xsize]
            patches[:, :, :, :, patch_idx] = patch
            
            # Calculate label if typhoon coordinates are provided
            if typhoon_pixels:
                # Check if any typhoon falls within this patch
                for typhoon_pixel_x, typhoon_pixel_y in typhoon_pixels:
                    if (x <= typhoon_pixel_x < x + xsize and 
                        y <= typhoon_pixel_y < y + ysize):
                        labels[patch_idx] = 1
                        break  # Once we find one typhoon in the patch, no need to check others
            
            patch_idx += 1
    
    # Output shapes:
    # - patches: (timesteps, channels, ysize, xsize, num_patches)
    # - labels: (num_patches,) - binary labels indicating typhoon presence in each patch
    return patches, labels



def calculate_adjacency_matrix(patch_features: torch.Tensor,
                              num_patches_x: int,
                              num_patches_y: int,
                              crop_height: int,
                              crop_width: int,
                              stride_y: int,
                              stride_x: int
                              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculate three adjacency matrices for graph neural networks
    
    Args:
        patch_features: Tensor of shape (timesteps, channels, ysize, xsize, num_patches)
        num_patches_x: Number of patches in x direction (width)
        num_patches_y: Number of patches in y direction (height)
        crop_height: Height of each patch (ysize)
        crop_width: Width of each patch (xsize)
        stride_y: Vertical stride between patches
        stride_x: Horizontal stride between patches
        
    Returns:
        Tuple of three adjacency matrices, each of shape (num_nodes, num_nodes):
        1. cosine_similarity_matrix: Based on feature similarity between nodes
        2. spatial_distance_matrix: Based on spatial distance between patch positions
        3. temporal_distance_matrix: Based on temporal distance between timesteps
        
        where num_nodes = num_patches * timesteps
        
    Node Indexing Convention (consistent across all 3 matrices):
        Nodes are indexed as: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
        - First all patches at timestep 0, then all patches at timestep 1, etc.
        - Within each timestep, patches are ordered by their spatial index (right-to-left, top-to-bottom)
    
    Transformation for cosine similarity:
        Input: (timesteps, channels, ysize, xsize, num_patches)
        Reshape to: (num_features, num_nodes) where:
            - num_features = channels * ysize * xsize
            - num_nodes = timesteps * num_patches
        Each column represents a node with feature vector of size (channels*ysize*xsize)
    """
    timesteps, channels, ysize, xsize, num_patches = patch_features.shape
    
    # ============================================================================
    # 1. COSINE SIMILARITY MATRIX
    # ============================================================================
    
    # Reshape from (timesteps, channels, ysize, xsize, num_patches) 
    # to get node features in consistent order
    # Target node indexing: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
    
    # Step 1: Rearrange to (timesteps, num_patches, channels, ysize, xsize)
    patch_features_reshaped = patch_features.permute(0, 4, 1, 2, 3)
    
    # Step 2: Flatten spatial and channel dimensions: (timesteps, num_patches, channels*ysize*xsize)
    num_features = channels * ysize * xsize
    patch_features_reshaped = patch_features_reshaped.reshape(timesteps, num_patches, num_features)
    
    # Step 3: Reshape to (timesteps*num_patches, num_features) then transpose
    # This creates order: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
    # to get (num_features, num_nodes) = (features, timesteps*num_patches)
    num_nodes = num_patches * timesteps
    node_features = patch_features_reshaped.reshape(timesteps * num_patches, num_features).t()  # (num_features, num_nodes)
    
    # Normalize each node's feature vector (each column)
    node_features_normalized = F.normalize(node_features, p=2, dim=0, eps=1e-8)
    
    # Compute cosine similarity between all pairs of nodes
    # Shape: (num_nodes, num_nodes)
    cosine_similarity_matrix = torch.mm(node_features_normalized.t(), node_features_normalized)
    
    # Convert from [-1, 1] to [0, 1] for non-negative adjacency matrix
    cosine_similarity_matrix = (cosine_similarity_matrix + 1.0) / 2.0
    
    # Set diagonal to 0 to remove self-loops
    cosine_similarity_matrix.fill_diagonal_(0.0)
    
    # ============================================================================
    # 2. SPATIAL DISTANCE MATRIX
    # ============================================================================
    
    # Calculate center position (in pixels) for each patch
    # Patches are indexed: for each row (top to bottom), from right to left
    # Reconstruct original image dimensions from patch grid
    original_height = (num_patches_y - 1) * stride_y + crop_height
    original_width = (num_patches_x - 1) * stride_x + crop_width
    
    patch_centers = []
    patch_idx = 0
    for y in range(0, original_height - crop_height + 1, stride_y):  # top to bottom
        for x in range(original_width - crop_width, -1, -stride_x):  # right to left
            # Center of patch
            center_x = x + crop_width / 2.0
            center_y = y + crop_height / 2.0
            patch_centers.append((center_x, center_y))
            patch_idx += 1
    
    patch_centers = torch.tensor(patch_centers, dtype=torch.float32)  # (num_patches, 2)
    
    # Replicate patch centers for each timestep
    # Node indexing: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
    node_positions = []
    for t in range(timesteps):
        node_positions.append(patch_centers)
    node_positions = torch.cat(node_positions, dim=0)  # (num_nodes, 2)
    
    # Calculate pairwise Euclidean distances
    # dist[i, j] = ||pos_i - pos_j||_2
    diff = node_positions.unsqueeze(0) - node_positions.unsqueeze(1)  # (num_nodes, num_nodes, 2)
    spatial_distance_matrix = torch.sqrt(torch.sum(diff ** 2, dim=2))  # (num_nodes, num_nodes)
    
    # Normalize spatial distances to [0, 1] range
    max_distance = spatial_distance_matrix.max()
    if max_distance > 0:
        spatial_distance_matrix = spatial_distance_matrix / max_distance
    
    # Convert distance to similarity (closer = higher similarity)
    # Using Gaussian kernel: exp(-distance^2)
    spatial_distance_matrix = torch.exp(-spatial_distance_matrix ** 2)
    
    # Set diagonal to 0 to remove self-loops
    spatial_distance_matrix.fill_diagonal_(0.0)
    
    # ============================================================================
    # 3. TEMPORAL DISTANCE MATRIX
    # ============================================================================
    
    # Create temporal index for each node
    # Node indexing: [patch0_t0, patch1_t0, ..., patchN_t0, patch0_t1, ..., patchN_t(T-1)]
    temporal_indices = []
    for t in range(timesteps):
        temporal_indices.extend([t] * num_patches)
    temporal_indices = torch.tensor(temporal_indices, dtype=torch.float32)  # (num_nodes,)
    
    # Calculate pairwise temporal distances
    # temporal_dist[i, j] = |t_i - t_j|
    temporal_distance_matrix = torch.abs(
        temporal_indices.unsqueeze(0) - temporal_indices.unsqueeze(1)
    )  # (num_nodes, num_nodes)
    
    # Normalize temporal distances to [0, 1] range
    max_temporal_distance = timesteps - 1
    if max_temporal_distance > 0:
        temporal_distance_matrix = temporal_distance_matrix / max_temporal_distance
    
    # Convert distance to similarity (closer in time = higher similarity)
    # Using exponential decay: exp(-distance)
    temporal_distance_matrix = torch.exp(-temporal_distance_matrix)
    
    # Set diagonal to 0 to remove self-loops
    temporal_distance_matrix.fill_diagonal_(0.0)
    
    return cosine_similarity_matrix, spatial_distance_matrix, temporal_distance_matrix


def normalize_adjacency_matrix(adj_matrix: torch.Tensor) -> torch.Tensor:
    """
    Normalize adjacency matrix using symmetric normalization with self-loops
    Formula: D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2)
    where A_tilde = A + I (adding self-loops)
    
    Args:
        adj_matrix: Adjacency matrix (num_nodes, num_nodes), can have zero diagonal
        
    Returns:
        Normalized adjacency matrix with self-loops added
        
    Notes:
        - Adds identity matrix to ensure self-loops for stable learning
        - Handles zero-degree nodes by setting their normalization to 0
    """
    num_nodes = adj_matrix.shape[0]
    
    # Add self-loops: A_tilde = A + I
    identity = torch.eye(num_nodes, dtype=adj_matrix.dtype, device=adj_matrix.device)
    adj_with_self_loops = adj_matrix + identity
    
    # Calculate degree matrix from A_tilde
    degree = torch.sum(adj_with_self_loops, dim=1)
    
    # Calculate D^(-1/2), handling zero degrees
    degree_inv_sqrt = torch.pow(degree, -0.5)
    degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0
    
    # Create diagonal degree matrix
    degree_matrix_inv_sqrt = torch.diag(degree_inv_sqrt)
    
    # Symmetric normalization: D^(-1/2) * A_tilde * D^(-1/2)
    adj_normalized = torch.mm(torch.mm(degree_matrix_inv_sqrt, adj_with_self_loops), degree_matrix_inv_sqrt)
    
    return adj_normalized


def create_dataloader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    """
    Create a DataLoader with standard settings
    
    Args:
        dataset: Dataset to wrap
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        Configured DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )


# ============================================================================
# MAIN CLASSES
# ============================================================================

class MERRA2Dataset(Dataset):
    """
    Dataset class for MERRA2 data with time series steps
    Each sample contains 7 time steps (step1-step7) as input and label as target
    """
    
    def __init__(self, csv_file: str, stats_file: str, num_steps: int = 7,
                 crop_size: tuple = None, stride: tuple = None):
        """
        Initialize dataset
        
        Args:
            csv_file: Path to CSV file containing sample paths and labels
            stats_file: Path to Excel file containing mean/std statistics
            num_steps: Number of time steps to use (default: 7 for step1-step7)
            crop_size: Tuple of (xsize, ysize) for cropping patches (REQUIRED, cannot be None)
            stride: Tuple of (stride_x, stride_y) for patch extraction (default: None, non-overlapping)
        """
        self.csv_file = csv_file
        self.stats_file = stats_file
        self.num_steps = num_steps
        self.crop_size = crop_size
        self.stride = stride if stride is not None else crop_size  # Default to non-overlapping
        
        # Validate crop_size
        if crop_size is None:
            raise ValueError("crop_size must be specified and cannot be None.")
        
        # Calculate number of patches for later reference
        original_height, original_width = 61, 81
        xsize, ysize = crop_size
        stride_x, stride_y = self.stride
        
        num_patches_x = (original_width - xsize) // stride_x + 1
        num_patches_y = (original_height - ysize) // stride_y + 1
        self.num_patches = num_patches_x * num_patches_y
        self.num_patches_x = num_patches_x
        self.num_patches_y = num_patches_y
        
        print(f"Cropping: {ysize}x{xsize} patches with stride ({stride_y}, {stride_x})")
        print(f"Patch grid: {num_patches_y}x{num_patches_x} = {self.num_patches} patches")
        
        # Load CSV data
        self.data = pd.read_csv(csv_file)
        print(f"Loaded {len(self.data)} samples from {csv_file}")
        
        # Load normalization statistics using utility function
        self.mean_tensor, self.std_tensor = load_statistics_from_excel(stats_file)
        
        # Verify step columns exist
        self.step_columns = [f'step{i}' for i in range(1, num_steps + 1)]
        self._validate_step_columns()
        
        print(f"Using time steps: {self.step_columns}")
    
    def _validate_step_columns(self) -> None:
        """Validate that all required step columns exist in the data"""
        missing_cols = [col for col in self.step_columns if col not in self.data.columns]
        if missing_cols:
            raise ValueError(f"Missing step columns in CSV: {missing_cols}")
    
    def _load_and_process_timestep(self, file_path: str, step_col: str, idx: int) -> torch.Tensor:
        """
        Load and process a single timestep
        
        Args:
            file_path: Path to the .pt file
            step_col: Step column name (for error messages)
            idx: Sample index (for error messages)
            
        Returns:
            Processed tensor
            
        Raises:
            RuntimeError: If processing fails
        """
        try:
            # Load .pt file
            step_data = load_and_validate_pt_file(file_path)
            
            # Normalize data
            step_data = normalize_tensor_data(step_data, self.mean_tensor, 
                                            self.std_tensor)
            
            # Validate shape
            validate_tensor_shape(step_data, 3, file_path)
            
            return step_data
            
        except Exception as e:
            raise RuntimeError(f"Error processing step {step_col} for sample {idx}: {e}. Cannot process sample with missing or corrupted data.")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], str]:
        """
        Get a sample from the dataset
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (input_tensor, label_tensor, adjacency_matrices, filename)
            input_tensor: Shape (timesteps, channels, ysize, xsize, num_patches)
            label_tensor: Shape (num_patches,) - binary classification for each patch
            adjacency_matrices: Tuple of (cosine_matrix, spatial_matrix, temporal_matrix)
                - cosine_similarity_matrix: Feature-based similarity (num_nodes, num_nodes)
                - spatial_distance_matrix: Spatial distance between patches (num_nodes, num_nodes)
                - temporal_distance_matrix: Temporal distance between timesteps (num_nodes, num_nodes)
            filename: Filename string (e.g., 'merra2_19800628_18_00.pt')
        """
        row = self.data.iloc[idx]
        
        # Get filename from CSV
        filename = row['Filename']
        
        # Get typhoon information from new CSV structure
        typhoon_count = row['Typhoon_Count']
        coordinates_str = row['Coordinates']
        
        # Parse coordinates from string representation of list
        try:
            if coordinates_str and coordinates_str != '[]':
                typhoon_coordinates = ast.literal_eval(coordinates_str)
            else:
                typhoon_coordinates = []
        except (ValueError, SyntaxError) as e:
            print(f"Warning: Could not parse coordinates '{coordinates_str}' for sample {idx}: {e}")
            typhoon_coordinates = []
        
        # Load all time steps
        time_steps = []
        
        for step_col in self.step_columns:
            file_path = row[step_col]
            step_data = self._load_and_process_timestep(file_path, step_col, idx)
            time_steps.append(step_data)
        
        # Stack time steps: (num_steps, channels, height, width)
        input_tensor = torch.stack(time_steps, dim=0)
        
        # Verify expected shape before cropping
        expected_shape = (self.num_steps, 228, 61, 81)
        if input_tensor.shape != expected_shape:
            print(f"Warning: Unexpected tensor shape {input_tensor.shape}, expected {expected_shape}")
        
        # Apply cropping (crop_size is guaranteed to be not None from __init__ validation)
        xsize, ysize = self.crop_size
        stride_x, stride_y = self.stride
        
        # Crop into patches and calculate labels in one step
        # output shapes:
        # patches: (timesteps, channels, ysize, xsize, num_patches)
        # labels: (num_patches,) - binary labels indicating typhoon presence in each patch
        
        input_tensor, labels = crop_image_to_patches_with_labels(
            input_tensor, xsize, ysize, stride_x, stride_y, typhoon_coordinates
        )
        
         
        # Calculate three adjacency matrices based on patch features
        # input_tensor shape: (timesteps, channels, ysize, xsize, num_patches)
        # Each matrix shape: (num_nodes, num_nodes) where num_nodes = num_patches * timesteps
        
        cosine_sim_matrix, spatial_dist_matrix, temporal_dist_matrix = calculate_adjacency_matrix(
            input_tensor,
            num_patches_x=self.num_patches_x,
            num_patches_y=self.num_patches_y,
            crop_height=ysize,
            crop_width=xsize,
            stride_y=stride_y,
            stride_x=stride_x
        )
        
        # Return raw adjacency matrices (normalization will be applied to combined matrix in model)
        adjacency_matrices = (cosine_sim_matrix, spatial_dist_matrix, temporal_dist_matrix)
        
        # Tensor shapes:
        # - input_tensor: (timesteps, channels, ysize, xsize, num_patches)
        # - labels: (num_patches,) - binary classification for each patch  
        # - adjacency_matrices: Tuple of 3 matrices
        #   where each matrix has shape (num_nodes, num_nodes), num_nodes = num_patches * timesteps
        #   Matrices are raw (unnormalized) - normalization will be applied to combined matrix in model
        # - filename: string with time information
        return input_tensor, labels, adjacency_matrices, filename
    

class MERRA2DataModule(L.LightningDataModule):
    """
    Lightning DataModule for MERRA2 dataset
    """
    
    def __init__(
        self,
        csv_file: str,
        stats_file: str,
        batch_size: int = 32,
        num_steps: int = 7,
        num_workers: int = 4,
        random_state: int = 42,
        crop_size: tuple = None,
        stride: tuple = None,
    ):
        """
        Initialize DataModule
        
        Args:
            csv_file: Path to CSV file with data paths and labels
            stats_file: Path to Excel file with normalization statistics
            batch_size: Batch size for data loaders
            num_steps: Number of time steps to use
            num_workers: Number of worker processes for data loading
            random_state: Random seed for reproducibility
            crop_size: Tuple of (xsize, ysize) for cropping patches (REQUIRED, cannot be None)
            stride: Tuple of (stride_x, stride_y) for patch extraction (default: None, non-overlapping)
            
        Fixed split strategy:
            Train/Val: 1980-2016 (90% train, 10% val)
            Test: 2017-2023
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.csv_file = csv_file
        self.stats_file = stats_file
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.num_workers = num_workers
        self.random_state = random_state
        self.crop_size = crop_size
        self.stride = stride
        
        # Datasets will be created in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def prepare_data(self):
        """
        Download or prepare data if needed
        This method is called only once and on a single GPU
        """
        # Check if files exist
        if not os.path.exists(self.csv_file):
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")
        
        if not os.path.exists(self.stats_file):
            raise FileNotFoundError(f"Statistics file not found: {self.stats_file}")
        
        print(f"Data preparation completed")
        print(f"CSV file: {self.csv_file}")
        print(f"Statistics file: {self.stats_file}")
    
    def _create_dataset_splits(self, full_dataset: MERRA2Dataset) -> Tuple[List[int], List[int], List[int]]:
        """
        Create train, validation, and test splits based on years
        """
        # Split by years using dataPath column: Train/Val (1980-2016), Test (2017-2023)
        train_val_indices, test_indices = split_indices_by_year(full_dataset.data)
        
        # SỬA Ở ĐÂY: Thêm điều kiện kiểm tra nếu train_val_indices trống
        if len(train_val_indices) == 0:
            train_indices = []
            val_indices = []
        else:
            # Chỉ split khi có dữ liệu train_val
            train_indices, val_indices = split_train_val_indices(
                df = full_dataset.data,
                train_val_indices = train_val_indices, 
                val_ratio=0.1, 
                random_state=self.random_state
            )
        
        print(f"Dataset splits by year: Train={len(train_indices)} (1980-2016, 90%), "
              f"Val={len(val_indices)} (1980-2016, 10%), Test={len(test_indices)} (2017-2023)")
        
        return train_indices, val_indices, test_indices
    
    def setup(self, stage: Optional[str] = None):
        """
        Set up datasets for each stage
        This method is called on every GPU
        """
        if stage == "fit" or stage is None:
            # Load full dataset
            full_dataset = MERRA2Dataset(
                csv_file=self.csv_file,
                stats_file=self.stats_file,
                num_steps=self.num_steps,
                crop_size=self.crop_size,
                stride=self.stride,
            )
            
            # Create dataset splits
            train_indices, val_indices, test_indices = self._create_dataset_splits(full_dataset)
            
            # Create subset datasets
            self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
            self.val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
            self.test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
        
        if stage == "test":
            if self.test_dataset is None:
                self.setup("fit")  # Setup all datasets if not already done
    
    def train_dataloader(self) -> DataLoader:
        """Create training data loader"""
        return create_dataloader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation data loader"""
        return create_dataloader(
            dataset=self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )
    
    def test_dataloader(self) -> DataLoader:
        """Create test data loader"""
        return create_dataloader(
            dataset=self.test_dataset,
            batch_size=self.batch_size, # dirty fix
            shuffle=False,
            num_workers=self.num_workers
        )

######################################################################
# TEST FUNCTION TO ANALYZE LABEL DISTRIBUTION ACROSS PATCH POSITIONS #
######################################################################

def test_label_distribution():
    """
    Test function to analyze label distribution across patch positions by month
    Creates a heatmap for each month showing frequency of label=1 at each patch position
    Saves all plots to 'label_distribution_by_month' folder
    """
    print("Testing label distribution across patches by month...")
    print("="*80)
    
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    
    # File paths
    csv_file = "/N/scratch/tnn3/TruongNX/graph/training/GCN/data/merra_full_enhanced.csv"
    stats_file = "/N/scratch/tnn3/TruongNX/graph/training/GCN/data/data_statistics.xlsx"
    
    # Create output folder
    output_folder = 'label_distribution_by_month'
    os.makedirs(output_folder, exist_ok=True)
    print(f"Output folder: {output_folder}")
    
    try:
        # Create data module
        data_module = MERRA2DataModule(
            csv_file=csv_file,
            stats_file=stats_file,
            batch_size=32,
            num_steps=7,
            num_workers=0,  # Use 0 to avoid multiprocessing issues
            crop_size=(8, 8),
            stride=(8, 8),
        )
        
        # Setup data
        data_module.prepare_data()
        data_module.setup("fit")
        
        # Get train dataloader
        train_loader = data_module.train_dataloader()
        print(f"Train loader: {len(train_loader)} batches")
        print(f"Total training samples: {len(train_loader.dataset)}")
        
        # Get patch grid dimensions from dataset
        dataset = train_loader.dataset.dataset  # Access underlying dataset from Subset
        num_patches = dataset.num_patches
        num_patches_x = dataset.num_patches_x
        num_patches_y = dataset.num_patches_y
        
        print(f"Patch grid: {num_patches_y} x {num_patches_x} = {num_patches} patches")
        print(f"Analyzing label distribution by month...")
        
        # Dictionary to store label counts by month
        # Key: month (1-12), Value: np.array of label counts for each patch
        monthly_label_counts = defaultdict(lambda: np.zeros(num_patches, dtype=np.int32))
        monthly_sample_counts = defaultdict(int)
        
        # Get the original dataset to access CSV data
        original_dataset = train_loader.dataset.dataset
        csv_data = original_dataset.data
        
        # Get indices for training subset
        train_indices = train_loader.dataset.indices
        
        # Iterate through all training samples
        for idx_in_subset in range(len(train_loader.dataset)):
            # Get original index in full dataset
            original_idx = train_indices[idx_in_subset]
            
            # Get month from CSV
            row = csv_data.iloc[original_idx]
            filename = row['Filename']
            
            # Extract month from filename (format: merra2_YYYYMMDD_HH_MM.pt)
            try:
                # Extract YYYYMMDD from filename
                date_str = filename.split('_')[1]  # '19800628'
                month = int(date_str[4:6])  # Extract month '06'
                
                # Get the sample
                inputs, labels, adj_matrices, _ = train_loader.dataset[idx_in_subset]
                
                # Count label=1 for each patch position
                monthly_label_counts[month] += labels.cpu().numpy()
                monthly_sample_counts[month] += 1
                
            except Exception as e:
                print(f"Warning: Could not extract month from filename '{filename}': {e}")
                continue
            
            if (idx_in_subset + 1) % 1000 == 0:
                print(f"  Processed {idx_in_subset + 1}/{len(train_loader.dataset)} samples...")
        
        print(f"\nProcessed samples by month:")
        for month in sorted(monthly_sample_counts.keys()):
            print(f"  Month {month:2d}: {monthly_sample_counts[month]:5d} samples, "
                  f"{monthly_label_counts[month].sum():6d} typhoon patches")
        
        # Generate plots for each month
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December']
        
        for month in sorted(monthly_label_counts.keys()):
            if monthly_sample_counts[month] == 0:
                print(f"Skipping month {month} (no samples)")
                continue
            
            # Calculate frequency (percentage) for each patch position
            label_counts = monthly_label_counts[month]
            total_samples = monthly_sample_counts[month]
            label_frequency = (label_counts / total_samples) * 100.0
            
            # Reshape to grid format (patches are indexed right-to-left, top-to-bottom)
            label_grid = np.zeros((num_patches_y, num_patches_x))
            patch_idx = 0
            for y in range(num_patches_y):
                for x in range(num_patches_x):
                    grid_col = num_patches_x - 1 - x
                    label_grid[y, grid_col] = label_frequency[patch_idx]
                    patch_idx += 1
            
            # Create visualization
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            
            # Heatmap of label frequency
            im = ax.imshow(label_grid, cmap='YlOrRd', aspect='auto', origin='upper', vmin=0, vmax=100)
            ax.set_title(f'Typhoon Frequency - {month_names[month-1]}\n'
                        f'({total_samples} samples, {label_counts.sum()} typhoon patches)')
            ax.set_xlabel('Longitude (patch index, left to right)')
            ax.set_ylabel('Latitude (patch index, top to bottom)')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('Frequency (%)', rotation=270, labelpad=20)
            
            # Add grid lines
            ax.set_xticks(np.arange(-0.5, num_patches_x, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, num_patches_y, 1), minor=True)
            ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
            
            # Add text annotations for each cell
            for i in range(num_patches_y):
                for j in range(num_patches_x):
                    text = ax.text(j, i, f'{label_grid[i, j]:.1f}',
                                   ha="center", va="center", color="black", fontsize=8)
            
            plt.tight_layout()
            
            # Save plot
            output_file = os.path.join(output_folder, f'month_{month:02d}_{month_names[month-1].lower()}.png')
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {output_file}")
            
            plt.close()
        
        # Create summary statistics file
        summary_file = os.path.join(output_folder, 'monthly_statistics.txt')
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("MONTHLY LABEL DISTRIBUTION STATISTICS\n")
            f.write("="*80 + "\n\n")
            
            for month in sorted(monthly_label_counts.keys()):
                if monthly_sample_counts[month] == 0:
                    continue
                
                label_counts = monthly_label_counts[month]
                total_samples = monthly_sample_counts[month]
                label_frequency = (label_counts / total_samples) * 100.0
                
                f.write(f"\n{month_names[month-1]} (Month {month}):\n")
                f.write(f"  Total samples: {total_samples}\n")
                f.write(f"  Total typhoon patches: {label_counts.sum()}\n")
                f.write(f"  Min frequency: {label_frequency.min():.2f}%\n")
                f.write(f"  Max frequency: {label_frequency.max():.2f}%\n")
                f.write(f"  Mean frequency: {label_frequency.mean():.2f}%\n")
                f.write(f"  Median frequency: {np.median(label_frequency):.2f}%\n")
                
                # Find top 3 hotspots
                top_k = min(3, num_patches)
                top_indices = np.argsort(label_frequency)[-top_k:][::-1]
                f.write(f"  Top {top_k} typhoon hotspot patches:\n")
                for rank, idx in enumerate(top_indices, 1):
                    row = idx // num_patches_x
                    patch_x_in_row = idx % num_patches_x
                    col = num_patches_x - 1 - patch_x_in_row
                    f.write(f"    {rank}. Patch {idx} (row={row}, col={col}): {label_frequency[idx]:.2f}%\n")
        
        print(f"\n✓ Summary statistics saved to: {summary_file}")
        
        print(f"\n{'='*80}")
        print("MONTHLY LABEL DISTRIBUTION ANALYSIS COMPLETED")
        print(f"{'='*80}")
        print(f"✓ Analyzed {sum(monthly_sample_counts.values())} training samples")
        print(f"✓ Generated heatmaps for {len(monthly_label_counts)} months")
        print(f"✓ All results saved to folder: {output_folder}/")
        
    except Exception as e:
        print(f"Error in label distribution test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print(f"\n{'='*80}")
    print("RUNNING LABEL DISTRIBUTION TEST")
    print(f"{'='*80}")
    test_label_distribution()
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print(f"{'='*80}")

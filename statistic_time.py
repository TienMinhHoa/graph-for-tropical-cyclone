import torch
from typing import List, Tuple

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


from datetime import datetime
def parse_datetime(filename: str) -> str:
    """
    Extract datetime string from filename
    Example filename: 'merra2_19800316_00_00.pt'
    Extracted time: 0
    """
    time = datetime.strptime(filename, 'merra2_%Y%m%d_%H_%M.pt')
    hour = time.hour
    return hour


import pandas as pd
import numpy as np

time_dis_train = {}
time_dis_test = {}
time_dis_all = {}
df = pd.read_csv("/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_step2.csv")
tensor = torch.rand(7,228,61,81)
x_size = y_size = x_stride = y_stride = 20
for i in range(len(df)):
    typhoon_coordinates = df.iloc[i]["Coordinates"]  # Assuming this column contains the typhoon coordinates as a string
    # Convert the string representation of coordinates to a list of tuples
    import ast
    hour = parse_datetime(df.iloc[i]["Filename"])
    year = df.iloc[i]["Year"]
    typhoon_coordinates = ast.literal_eval(typhoon_coordinates)

    _, labels = crop_image_to_patches_with_labels(tensor, x_size, y_size, 
                                                    x_stride, y_stride,
                                                    typhoon_coordinates=typhoon_coordinates)

    if year < 2017:
        time_dis_train[hour] = time_dis_train.get(hour, torch.zeros_like(labels)) + labels
    else:
        time_dis_test[hour] = time_dis_test.get(hour, torch.zeros_like(labels)) + labels
    time_dis_all[hour] = time_dis_all.get(hour, torch.zeros_like(labels)) + labels
    # breakpoint()
    
    
for k, v in sorted(time_dis_all.items()):
    time_dis_all[k] = v.numpy().tolist()  # Convert to numpy array for easier handling
final_df_all = pd.DataFrame.from_dict(time_dis_all, orient='index')
final_df_all = final_df_all.transpose()
# Sắp xếp các cột theo thứ tự từ 0 đến 21
final_df_all = final_df_all[sorted(final_df_all.columns)]
final_df_all.to_excel(f"/N/slate/tnn3/temp/work/Merra2/GCN_paper/time_statistic/time_all_{x_size}x{y_size}.xlsx")
# for k, v in sorted(time_dis_train.items()):
#     time_dis_train[k] = v.numpy().tolist()  # Convert to numpy array for easier 

# final_df_train = pd.DataFrame.from_dict(time_dis_train, orient='index')
# final_df_train = final_df_train.transpose()
# # Sắp xếp các cột theo thứ tự từ 0 đến 21
# final_df_train = final_df_train[sorted(final_df_train.columns)]
# final_df_train.to_excel(f"/N/slate/tnn3/temp/work/Merra2/GCN_paper/time_statistic/time_train_{x_size}x{y_size}.xlsx")


# for k, v in sorted(time_dis_test.items()):
#     time_dis_test[k] = v.numpy().tolist()  # Convert to numpy array for easier handling 
# final_df_test = pd.DataFrame.from_dict(time_dis_test, orient='index')
# final_df_test = final_df_test.transpose()
# # Sắp xếp các cột theo thứ tự từ 0 đến 21
# final_df_test = final_df_test[sorted(final_df_test.columns)]
# final_df_test.to_excel(f"/N/slate/tnn3/temp/work/Merra2/GCN_paper/time_statistic/time_test_{x_size}x{y_size}.xlsx")


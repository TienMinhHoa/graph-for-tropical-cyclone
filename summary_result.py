import os
import re
import pandas as pd

pattern = r"crop(\d+)x(\d+)"

BASE_DIRS = [
    "/N/scratch/tnn3/TMHOA/GCN_bias/with_cnn",
    "/N/scratch/tnn3/TMHOA/GCN_nobias/with_cnn_seeds",
    "/N/scratch/tnn3/TMHOA/GCN_new_bias/with_cnn"
] 

result_df = []

for base_dir in BASE_DIRS:
    if base_dir == "/N/scratch/tnn3/TMHOA/GCN_nobias/with_cnn_seeds":
        for method in ["0", "1", "2","3","4"]:
            method_dir = os.path.join(base_dir, f"A_{method}")
            checkpoint_dirs = os.path.join(method_dir, "checkpoints", f"with_cnn_seeds_A_{method}")
            log_dirs = os.path.join(method_dir, "logs",f"with_cnn_seeds_A_{method}")            
            for folder_name in os.listdir(checkpoint_dirs):
                size = re.search(pattern, folder_name)
                if size:
                    width = size.group(1)
                    height = size.group(2)
                name = f"nobias_A_{method}_{width}x{height}"
                log_dir = os.path.join(log_dirs, folder_name)
                
                df = pd.read_csv(os.path.join(log_dir, "test_results.csv"))
                f1_score = df["test_f1_class1"].iloc[0]
                result_df.append({"Name": name, "F1-Score": f1_score})
    else:
        for method in ["0", "1", "2","3","4"]:
            method_dir = os.path.join(base_dir, f"A_{method}")
            checkpoint_dirs = os.path.join(method_dir, "checkpoints", f"with_cnn_A_{method}")
            log_dirs = os.path.join(method_dir, "logs",f"with_cnn_A_{method}")            
            for folder_name in os.listdir(checkpoint_dirs):
                
                log_dir = os.path.join(log_dirs, folder_name)
                if base_dir == "/N/scratch/tnn3/TMHOA/GCN_bias/with_cnn":
                    try:
                        df = pd.read_csv(os.path.join(log_dir, "test_results.csv"))
                    except:
                        result_df.append({"Name": f"bias_A_{method}_{width}x{height}", "F1-Score": 0})
                        continue
                else:
                    try:
                        df = pd.read_csv(os.path.join(log_dir, "test_results_new_bias.csv"))
                    except:
                        result_df.append({"Name": f"new_bias_A_{method}_{width}x{height}", "F1-Score": 0})  
                        continue
                f1_score = df["test_f1_class1"].iloc[0]
                match = re.search(pattern, folder_name)

                if match:
                    width = match.group(1)  # Lấy số đầu tiên
                    height = match.group(2) # Lấy số thứ hai
                if base_dir == "/N/scratch/tnn3/TMHOA/GCN_bias/with_cnn":
                    name = f"bias_A_{method}_{width}x{height}"
                else:
                    name = f"new_bias_A_{method}_{width}x{height}"
                result_df.append({"Name": name, "F1-Score": f1_score})


result_df = pd.DataFrame(result_df)
result_df.to_csv("summary_results.csv", index=False)
                
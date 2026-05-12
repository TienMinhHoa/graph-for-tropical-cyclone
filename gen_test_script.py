import os
import re



pattern = r"crop(\d+)x(\d+)"


BASE_DIRS = "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1"

for root, dirs, files in os.walk(BASE_DIRS):
    for file in files:
        if file.endswith("last.ckpt") or file.endswith("best_f1.ckpt"):
            last_ckpt = os.path.join(root, file)
            best_ckpt = last_ckpt.replace("last.ckpt", "best_f1.ckpt")
            output_dir = root.replace("checkpoints", "logs")
            size = re.search(pattern, root)
            print(size, size.group(1), size.group(2))
            with open("run_predict_rus1.sh", "a") as f:
                f.write(f"python /N/slate/tnn3/temp/work/Merra2/GCN_paper/predict.py --ckpt_best {best_ckpt} --ckpt_last {last_ckpt} --output_dir {output_dir} --crop_size {size.group(1)} {size.group(2)} --num_workers 8\n")
            
            

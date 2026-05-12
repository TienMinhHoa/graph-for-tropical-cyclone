import pandas as pd
from tqdm import tqdm
data_path = "/N/slate/tnn3/TruongChu/GTN-recode/split_new/rus1/total.csv"
df = pd.read_csv(data_path)
for t in tqdm(range(1,8)):
    print(f"Label {t}: {len(df[df['Label'] == t])}")
    df[f"step{t}"] = df[f"step{t}"].apply(lambda x: f"/N/scratch/tnn3/TruongNX/fullmapMERRA2/{x}")  
df.to_csv(data_path, index=False)
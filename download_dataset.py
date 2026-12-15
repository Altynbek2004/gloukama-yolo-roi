import os
import shutil
import kagglehub

# 1. Датасетті жүктеу (kagglehub арқылы кэшке жүктеледі)
print("Датасетті жүктеу басталды...")
download_path = kagglehub.dataset_download("deathtrooper/multichannel-glaucoma-benchmark-dataset")
print("Жүктелген бастапқы жол:", download_path)

# 2. Осы жобаның ішіндегі 'data' папкасына көшіру
target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(target_dir, exist_ok=True)

print(f"Файлдарды '{target_dir}' папкасына көшіру жүруде...")
shutil.copytree(download_path, target_dir, dirs_exist_ok=True)

print("Сәтті аяқталды! Датасет орнатылған папка:", target_dir)
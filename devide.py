import os
import random
import shutil

# 원본 이미지/라벨 경로
original_images_dir = './train/images'
original_labels_dir = './train/labels'

# 새로 나눌 폴더
train_images_dir = './data/train/images'
train_labels_dir = './data/train/labels'
val_images_dir = './data/val/images'
val_labels_dir = './data/val/labels'

# 디렉터리 생성
for d in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
    os.makedirs(d, exist_ok=True)

# 이미지 파일 리스트 가져오기
image_files = [f for f in os.listdir(original_images_dir) if f.endswith(('.jpg', '.png'))]
random.shuffle(image_files)  # 랜덤 셔플

# 8:2로 분할
split_idx = int(len(image_files) * 0.8)
train_files = image_files[:split_idx]
val_files = image_files[split_idx:]

# 파일 복사 함수
def copy_files(file_list, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir):
    for img_file in file_list:
        base_name = os.path.splitext(img_file)[0]
        label_file = base_name + '.txt'

        # 이미지 복사
        shutil.copy2(os.path.join(src_img_dir, img_file), os.path.join(dst_img_dir, img_file))
        # 라벨 복사
        shutil.copy2(os.path.join(src_lbl_dir, label_file), os.path.join(dst_lbl_dir, label_file))

# train/val 복사
copy_files(train_files, original_images_dir, original_labels_dir, train_images_dir, train_labels_dir)
copy_files(val_files, original_images_dir, original_labels_dir, val_images_dir, val_labels_dir)

print(f"Train images: {len(train_files)}, Val images: {len(val_files)}")

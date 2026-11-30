import os

import random

import cv2
from ultralytics import YOLO

import shutil

import filters  


def get_clean_images(output_images_dir, output_txt_dir, model_path, footage_path):

    model = YOLO(model_path) 

    input_footage = [footage for footage in os.listdir(footage_path)]

    if not input_footage:

            raise FileNotFoundError(f"No videos found in {footage_path}")
    input_index = 0

    target_core_tiles = 250   
    target_empty_tiles = 25

    target_core_tiles_first = 250 
    target_empty_tiles_first = 25

    max_gap = 10

    core_count = 0
    empty_count = 0


    core_ids = [0, 2]


    core_counts = {0: 0, 2: 0}


    cap = cv2.VideoCapture(f"{footage_path}/{input_footage[input_index]}")
    conf_num = 0.3

    tile_size = 640
    stride = 320 

    frame_skip = 30

    break_nested = False
    iterate = False


    while cap.isOpened() or iterate:

        if iterate:
            iterate = False

        

        ret, frame = cap.read()
        if not ret: 
            input_index += 1
            if input_index >= len(input_footage):
                break
            else:
                cap.release()
                cap = cv2.VideoCapture(f"{footage_path}/{input_footage[input_index]}")

                

                target_core_tiles = target_core_tiles_first + core_count  
                target_empty_tiles = target_empty_tiles_first + empty_count

                ret, frame = cap.read()

        for _ in range(frame_skip - 1): cap.grab()

        h, w, _ = frame.shape
        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                
            
                
                if core_count >= target_core_tiles and empty_count >= target_empty_tiles:
              
                    cap.release()
                    input_index += 1
                    if input_index >= len(input_footage):
                        break

                    else:

                        cap = cv2.VideoCapture(f"{footage_path}/{input_footage[input_index]}")


                        target_core_tiles = target_core_tiles_first + core_count
                        target_empty_tiles = target_empty_tiles_first + empty_count

                        break_nested = True
                        break

                        


                tile = frame[y:y+tile_size, x:x+tile_size]
                results = model(tile, verbose=False, conf=conf_num)[0]
                
                found_ids = [int(box.cls[0]) for box in results.boxes]
            

                save_tile = False
                reason = ""

            
                has_person = 0 in found_ids
                has_car = 2 in found_ids
            

        
                is_balanced = True
                
            
                if has_person and not has_car and core_counts[0] + 1 > core_counts[2] + max_gap:
                    is_balanced = False

                if has_car and not has_person and core_counts[2] + 1> core_counts[0] + max_gap:
                    is_balanced = False
                   
                
            
                save_tile = False

                if is_balanced:
                    if (has_person or has_car) and core_count < target_core_tiles:

                        save_tile = True
                        reason = "CORE"
                        core_count += 1

                    elif empty_count < target_empty_tiles and not (has_person or has_car):

                        save_tile = True
                        reason = "BG"
                    

        
                if save_tile:

                    if reason == "CORE":

                        file_id = f"{reason.lower()}_{core_count}"

                        if has_person and not has_car: core_counts[0] += 1

                        if has_car and not has_person: core_counts[2] += 1


                
                    if reason == "BG":

                        file_id = f"{reason.lower()}_{empty_count}"

            
        
                    if reason == "BG": empty_count += 1
                    
                    cv2.imwrite(f"{output_images_dir}/{file_id}.jpg", tile)

                    if reason != "BG":
                    
                        with open(f"{output_txt_dir}/{file_id}.txt", "w") as f:

                            for box in results.boxes:
                                c = int(box.cls[0])
                                if c in core_ids:

                                    if c == 2:
                                        c = 1

                                    coords = box.xywhn[0].tolist()
                                    f.write(f"{c} {coords[0]} {coords[1]} {coords[2]} {coords[3]}\n")
                    
                            
                
            if break_nested:
                break_nested = False
                iterate = True
                break

        break_nested = False


    cap.release()
   

def augment_filters(clean_images_path, output_dir):

    output_images_dir = os.path.join(output_dir, "images")

    output_txt_dir = os.path.join(output_dir, "labels")




    for clean_image_name in os.listdir(clean_images_path):

        base_name = os.path.splitext(clean_image_name)[0]

        clean_image = cv2.imread(os.path.join(clean_images_path, clean_image_name))

        cv2.imwrite(os.path.join(output_images_dir, f"{base_name}_clean.jpg"), clean_image)


        quality_range_tier1 = random.randint(70, 75)
        color_range_tier1 = random.choice([5, 7])

        image_tier1 = filters.reduce_quality(clean_image, scale_percent=quality_range_tier1)
        image_tier1 = filters.color_bleed(image_tier1, blur_amount=color_range_tier1)

        cv2.imwrite(os.path.join(output_images_dir, f"{base_name}_tier1.jpg"), image_tier1)



        quality_range_tier2 = random.randint(50, 60)
        color_range_tier2 = random.choice([7, 9])
        interlacing_shift_range = random.randint(5, 12)

        image_tier2 = filters.reduce_quality(clean_image, scale_percent=quality_range_tier2)
        image_tier2 = filters.color_bleed(image_tier2, blur_amount=color_range_tier2)
        image_tier2 = filters.interlacing_artifacts(image_tier2, shift_amount=interlacing_shift_range)

        cv2.imwrite(os.path.join(output_images_dir, f"{base_name}_tier2.jpg"), image_tier2)



        quality_range_tier3 = random.randint(30, 40)
        color_range_tier3 = random.choice([11, 15])
        static_intensity_range = random.uniform(0.3, 0.5)
        sync_error_chance_range = random.choice([0.01, 0.02, 0.03])

        image_tier3 = filters.reduce_quality(clean_image, scale_percent=quality_range_tier3)
        image_tier3 = filters.color_bleed(image_tier3, blur_amount=color_range_tier3)
        image_tier3 = filters.analog_static(image_tier3, intensity=static_intensity_range)
        image_tier3 = filters.sync_error(image_tier3, chance=sync_error_chance_range)

        cv2.imwrite(os.path.join(output_images_dir, f"{base_name}_tier3.jpg"), image_tier3)


        source_txt = os.path.join(output_txt_dir, f"{base_name}.txt")

        if os.path.exists(source_txt):

            clean_txt = os.path.join(output_txt_dir, f"{base_name}_clean.txt")
            tier1_txt = os.path.join(output_txt_dir, f"{base_name}_tier1.txt")
            tier2_txt = os.path.join(output_txt_dir, f"{base_name}_tier2.txt")
            tier3_txt = os.path.join(output_txt_dir, f"{base_name}_tier3.txt")

            shutil.copy(source_txt, clean_txt)
            shutil.copy(source_txt, tier1_txt)
            shutil.copy(source_txt, tier2_txt)
            shutil.copy(source_txt, tier3_txt)




def split_dataset(clean_images_dir, augmented_dir, output_dir):


    augmented_images_dir = f"{augmented_dir}/images" 
 

    augmented_labels_dir = f"{augmented_dir}/labels" 

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):

            os.makedirs(os.path.join(output_dir, split, kind), exist_ok=True)

    
    train_ratio = 0.70
    val_ratio = 0.20

    base_names = [os.path.splitext(f)[0] for f in os.listdir(clean_images_dir)]

    collections = []
    for base in base_names:
        collection = [
            f"{base}_clean.jpg",
            f"{base}_tier1.jpg",
            f"{base}_tier2.jpg",
            f"{base}_tier3.jpg"
        ]
        collections.append(collection)

    random.shuffle(collections)

    total_files = len(collections)
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)


    
  


    for index, img_collection in enumerate(collections):
            
    

            if index < train_end:
                assigned_split = "train"
            elif index < val_end:
                assigned_split = "val"
            else:
                assigned_split = "test"
        

        
            
            for img_filename in img_collection:

                
                base_name = os.path.splitext(img_filename)
                txt_filename = base_name[0] + ".txt"

                
                    
                source_img = os.path.join(augmented_images_dir, img_filename)
                destination_img = os.path.join(output_dir, assigned_split, "images", img_filename)

                shutil.copy(source_img, destination_img)

                if not txt_filename.startswith("bg"):

                    source_txt = os.path.join(augmented_labels_dir, txt_filename)
                    destination_txt = os.path.join(output_dir, assigned_split, "labels", txt_filename)
                    
                    shutil.copy(source_txt, destination_txt)






def build_dataset(output_dir, model_path, footage_path):

    clean_images_dir = f"{output_dir}/clean_images"

    augmented_dir = f"{output_dir}/augmented"

    images_augmented_dir = f"{augmented_dir}/images"
    augmented_labels_dir = f"{augmented_dir}/labels"

    dataset_dir = f"{output_dir}/dataset"


    os.makedirs(clean_images_dir, exist_ok=True)

    os.makedirs(images_augmented_dir, exist_ok=True)
    os.makedirs(augmented_labels_dir, exist_ok=True)

    get_clean_images(clean_images_dir, augmented_labels_dir, model_path, footage_path)

    augment_filters(clean_images_dir, augmented_dir)

    os.makedirs(dataset_dir, exist_ok=True)

    split_dataset(clean_images_dir, augmented_dir, dataset_dir)
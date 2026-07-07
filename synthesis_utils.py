import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from scipy.ndimage import generate_binary_structure, label


BASE_DIR = Path(__file__).resolve().parent


def find_unique_colors_with_counts(image_array):
    reshaped = image_array.reshape(-1, image_array.shape[2])
    return Counter(map(tuple, reshaped))


def create_binary_image(color, image_array):
    binary_mask = np.all(image_array == list(color), axis=-1)
    return binary_mask.astype(np.uint8) * 255


def replace_area_redundant(image, mask, placement_mask):
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(mask)
    if coords is None:
        raise ValueError("No non-zero pixels found in mask")
    x, y, w, h = cv2.boundingRect(coords)

    masked_region = image[y:y + h, x:x + w]
    mask_region = mask[y:y + h, x:x + w]

    placement_coords = cv2.findNonZero(placement_mask)
    if placement_coords is None:
        raise ValueError("No white region found in placement_mask")

    attempts = 0
    success = False
    target_x = 0
    target_y = 0

    while attempts < 5 and not success:
        target_coord = placement_coords[np.random.randint(0, len(placement_coords))]
        target_x = target_coord[0][0] - w // 2
        target_y = target_coord[0][1] - h // 2

        if (target_x >= 0 and target_x + w <= image.shape[1] and
                target_y >= 0 and target_y + h <= image.shape[0]):
            temp_image = np.zeros_like(image)
            temp_image[target_y:target_y + h, target_x:target_x + w] = masked_region

            temp_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
            temp_mask[target_y:target_y + h, target_x:target_x + w] = mask_region

            result = np.where(temp_mask[:, :, np.newaxis] == 255, temp_image, image)

            if np.all(placement_mask[target_y:target_y + h, target_x:target_x + w] == 255):
                return result

        attempts += 1

    target_x = max(0, min(target_x, image.shape[1] - w))
    target_y = max(0, min(target_y, image.shape[0] - h))

    temp_image = np.zeros_like(image)
    temp_image[target_y:target_y + h, target_x:target_x + w] = masked_region

    temp_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    temp_mask[target_y:target_y + h, target_x:target_x + w] = mask_region

    return np.where(temp_mask[:, :, np.newaxis] == 255, temp_image, image)


def get_white_pixels(mask):
    return [(x, y) for y in range(mask.shape[0]) for x in range(mask.shape[1]) if mask[y, x] == 255]


def convert_image(image_array):
    binary_image = (image_array == 0).astype(int)
    struct = generate_binary_structure(2, 2)
    labeled_array, _ = label(binary_image, structure=struct)
    border_labels = np.unique(np.concatenate([
        labeled_array[0, :],
        labeled_array[-1, :],
        labeled_array[:, 0],
        labeled_array[:, -1],
    ]))
    inner_black_areas_mask = ~np.isin(labeled_array, border_labels)
    return np.where(inner_black_areas_mask, 255, image_array)


def replace_area_misplaced(image, mask, inpainted_image, source_image_path):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    moved_component_mask = np.zeros_like(mask)

    category = source_image_path.split("/")[-4]
    image_name = source_image_path.split("/")[-1]
    placement_mask_path = BASE_DIR / "mvtec_loco_mask" / category / image_name
    placement_mask = cv2.imread(str(placement_mask_path), cv2.IMREAD_GRAYSCALE)
    if placement_mask is None:
        raise FileNotFoundError(f"Placement mask not found: {placement_mask_path}")

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        roi = image[y:y + h, x:x + w]
        mask_roi = mask[y:y + h, x:x + w]

        mask_center_x = x + w // 2
        mask_center_y = y + h // 2

        max_distance = np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
        min_distance = 0.25 * np.sqrt((w / 2) ** 2 + (h / 2) ** 2)

        cv2.circle(placement_mask, (int(mask_center_x), int(mask_center_y)), int(min_distance), 0, -1)

        white_pixels = get_white_pixels(placement_mask)
        if len(white_pixels) == 0:
            continue

        filtered_white_pixels = [
            wp for wp in white_pixels
            if np.sqrt((wp[0] - mask_center_x) ** 2 + (wp[1] - mask_center_y) ** 2) <= max_distance
        ]
        filtered_set = set(map(tuple, filtered_white_pixels))
        far_white_pixels = [wp for wp in white_pixels if tuple(wp) not in filtered_set]

        if len(filtered_white_pixels) == 0 or len(far_white_pixels) == 0:
            continue

        if random.random() < 0.8:
            target_point = random.choice(filtered_white_pixels)
        else:
            target_point = random.choice(far_white_pixels)

        x_new, y_new = target_point

        angle = random.uniform(0, 360)

        expanded_size = int(np.ceil(np.sqrt(w ** 2 + h ** 2)))
        expanded_roi = np.zeros((expanded_size, expanded_size, 3), dtype=np.uint8)
        expanded_mask = np.zeros((expanded_size, expanded_size), dtype=np.uint8)

        start_x = (expanded_size - w) // 2
        start_y = (expanded_size - h) // 2
        expanded_roi[start_y:start_y + h, start_x:start_x + w] = roi
        expanded_mask[start_y:start_y + h, start_x:start_x + w] = mask_roi

        center = (expanded_size // 2, expanded_size // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)

        rotated_roi = cv2.warpAffine(expanded_roi, rotation_matrix, (expanded_size, expanded_size))
        rotated_mask = cv2.warpAffine(expanded_mask, rotation_matrix, (expanded_size, expanded_size))
        rotated_mask = (rotated_mask > 0).astype(np.uint8) * 255

        rotated_contours, _ = cv2.findContours(rotated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(rotated_contours) == 0:
            continue
        rotated_x, rotated_y, rotated_w, rotated_h = cv2.boundingRect(rotated_contours[0])

        valid_rotated_roi = rotated_roi[rotated_y:rotated_y + rotated_h, rotated_x:rotated_x + rotated_w]
        valid_rotated_mask = rotated_mask[rotated_y:rotated_y + rotated_h, rotated_x:rotated_x + rotated_w]

        min_side_length = min(image.shape[:2])
        if rotated_w > min_side_length or rotated_h > min_side_length:
            scale_factor = min_side_length / max(rotated_w, rotated_h)
            new_width = int(rotated_w * scale_factor)
            new_height = int(rotated_h * scale_factor)
            valid_rotated_roi = cv2.resize(valid_rotated_roi, (new_width, new_height))
            valid_rotated_mask = cv2.resize(
                valid_rotated_mask,
                (new_width, new_height),
                interpolation=cv2.INTER_NEAREST,
            )

        x_paste = x_new - valid_rotated_roi.shape[1] // 2
        y_paste = y_new - valid_rotated_roi.shape[0] // 2

        x_paste = max(0, min(x_paste, inpainted_image.shape[1] - valid_rotated_roi.shape[1]))
        y_paste = max(0, min(y_paste, inpainted_image.shape[0] - valid_rotated_roi.shape[0]))

        overlay_mask = np.zeros((valid_rotated_roi.shape[0], valid_rotated_roi.shape[1], 3), dtype=np.uint8)
        overlay_mask[:, :, :] = valid_rotated_mask[:, :, np.newaxis]

        region_of_interest = inpainted_image[
            y_paste:y_paste + valid_rotated_roi.shape[0],
            x_paste:x_paste + valid_rotated_roi.shape[1],
        ]
        masked_region = cv2.bitwise_and(region_of_interest, cv2.bitwise_not(overlay_mask))
        added_region = cv2.bitwise_and(valid_rotated_roi, overlay_mask)
        combined_region = cv2.add(masked_region, added_region)

        inpainted_image[
            y_paste:y_paste + valid_rotated_roi.shape[0],
            x_paste:x_paste + valid_rotated_roi.shape[1],
        ] = combined_region

        moved_component_mask[
            y_paste:y_paste + valid_rotated_roi.shape[0],
            x_paste:x_paste + valid_rotated_roi.shape[1],
        ] = cv2.add(
            moved_component_mask[
                y_paste:y_paste + valid_rotated_roi.shape[0],
                x_paste:x_paste + valid_rotated_roi.shape[1],
            ],
            valid_rotated_mask,
        )

    return inpainted_image, moved_component_mask


def check_overlap(mask1, mask2):
    if mask1.shape != mask2.shape:
        raise ValueError("Masks must have the same shape")
    overlap = np.logical_and(mask1, mask2)
    return np.any(overlap)

import argparse
import os
import random
import sys
import warnings

os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "GroundingDINO"))

import cv2
import numpy as np
import torch
from collections import Counter
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from lama_inpaint import inpaint_img_with_lama
from synthesis_utils import (
    check_overlap,
    convert_image,
    create_binary_image,
    find_unique_colors_with_counts,
    replace_area_misplaced,
    replace_area_redundant,
)
from segment_anything import SamPredictor, build_sam

import GroundingDINO.groundingdino.datasets.transforms as T
from GroundingDINO.groundingdino.models import build_model
from GroundingDINO.groundingdino.util.slconfig import SLConfig
from GroundingDINO.groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap

warnings.filterwarnings("ignore")

LAMA_CONFIG_PATH = os.path.join(BASE_DIR, "lama/configs/prediction/default.yaml")
LAMA_CHECKPOINT_DIR = os.path.join(BASE_DIR, "pretrained_models/big-lama")

ABSENCE_IMAGE_PATH = os.path.join(BASE_DIR, "source/pushpins/train/good/001.png")
MISPLACED_IMAGE_PATH = os.path.join(BASE_DIR, "source/splicing_connectors/train/good/001.png")
REDUNDANT_IMAGE_PATH = os.path.join(BASE_DIR, "source/juice_bottle/train/good/001.png")
REPLACE_IMAGE_PATH = os.path.join(BASE_DIR, "source/breakfast_box/train/good/001.png")

CATEGORY_CONFIG = {
    "breakfast_box": {
        "candidates": ["granola", "fruit", "apple", "orange", "nut", "banana", "almond", "almond nut"],
        "inpaint_template": "Some {word}, high quality, realistic",
    },
    "pushpins": {
        "candidates": ["pushpin", "pin", "tool", "pin tool"],
        "inpaint_template": "Some {word}, high quality, realistic",
    },
    "splicing_connectors": {
        "candidates": ["cable", "wire", "insulator"],
        "inpaint_template": "Some {word}, high quality, realistic",
    },
    "screw_bag": {
        "candidates": ["bolt", "nut", "thread", "hexagon", "symbol"],
        "inpaint_template": "Some {word}, high quality, realistic",
    },
    "juice_bottle": {
        "candidates": ["label", "orange", "cherry", "banana"],
        "inpaint_template": "Some {word}, high quality, realistic",
    },
}


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def absence(image_path, device):
    category = image_path.split("/")[-4]
    image_name = image_path.split("/")[-1]
    component_mask = np.array(
        Image.open(os.path.join(BASE_DIR, "selecet_mask", category, image_name))
    )
    synthesized_image = np.array(Image.open(image_path))
    color_counts = find_unique_colors_with_counts(component_mask)

    component_count = random.choices([1, 2, 3], weights=[80, 15, 5], k=1)[0]
    del color_counts[0, 0, 0]

    selected_colors = random.sample(list(color_counts.elements()), component_count)
    selected_counter = Counter(selected_colors)
    occupied_mask = np.zeros_like(component_mask)[:, :, 0]

    for color, _ in selected_counter.items():
        component_binary_mask = create_binary_image(color, component_mask)
        if len(component_binary_mask.shape) == 3:
            component_gray_mask = cv2.cvtColor(component_binary_mask, cv2.COLOR_BGR2GRAY)
        else:
            component_gray_mask = component_binary_mask
        occupied_mask = occupied_mask + component_gray_mask
        _, component_binary_mask = cv2.threshold(component_gray_mask, 127, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        component_binary_mask = cv2.dilate(component_binary_mask, kernel, iterations=10)
        synthesized_image = inpaint_img_with_lama(
            synthesized_image, component_binary_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )
        component_binary_mask = cv2.dilate(component_binary_mask, kernel, iterations=3)
        synthesized_image = inpaint_img_with_lama(
            synthesized_image, component_binary_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )
        component_binary_mask = cv2.dilate(component_binary_mask, kernel, iterations=3)
        synthesized_image = inpaint_img_with_lama(
            synthesized_image, component_binary_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )
    return synthesized_image


def misplaced(image_path, device):
    category = image_path.split("/")[-4]
    image_name = image_path.split("/")[-1]
    component_mask = np.array(
        Image.open(os.path.join(BASE_DIR, "selecet_mask", category, image_name))
    )
    synthesized_image = np.array(Image.open(image_path))
    color_counts = find_unique_colors_with_counts(component_mask)

    component_count = random.choices([1, 2, 3], weights=[80, 15, 5], k=1)[0]
    del color_counts[0, 0, 0]

    selected_colors = random.sample(list(color_counts.elements()), component_count)
    selected_counter = Counter(selected_colors)
    occupied_mask = np.zeros_like(component_mask)[:, :, 0]

    for index, (color, _) in enumerate(selected_counter.items(), start=1):
        component_binary_mask = create_binary_image(color, component_mask)
        component_binary_mask = convert_image(component_binary_mask)

        if len(component_binary_mask.shape) == 3:
            component_gray_mask = cv2.cvtColor(component_binary_mask, cv2.COLOR_BGR2GRAY)
        else:
            component_gray_mask = component_binary_mask

        if check_overlap(occupied_mask, component_gray_mask):
            if index == len(selected_counter):
                return synthesized_image
            continue

        _, component_binary_mask = cv2.threshold(component_gray_mask, 127, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        dilated_component_mask = cv2.dilate(component_binary_mask, kernel, iterations=10)
        inpainted_image = inpaint_img_with_lama(
            synthesized_image, dilated_component_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )
        dilated_component_mask = cv2.dilate(dilated_component_mask, kernel, iterations=3)
        inpainted_image = inpaint_img_with_lama(
            inpainted_image, dilated_component_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )
        dilated_component_mask = cv2.dilate(dilated_component_mask, kernel, iterations=3)
        inpainted_image = inpaint_img_with_lama(
            inpainted_image, dilated_component_mask, LAMA_CONFIG_PATH, LAMA_CHECKPOINT_DIR, device=device
        )

        synthesized_image, moved_component_mask = replace_area_misplaced(
            synthesized_image, component_binary_mask, inpainted_image, image_path
        )
        occupied_mask = occupied_mask + moved_component_mask + component_binary_mask
    return synthesized_image


def redundant(image_path, device):
    category = image_path.split("/")[-4]
    image_name = image_path.split("/")[-1]
    component_mask = np.array(
        Image.open(os.path.join(BASE_DIR, "selecet_mask", category, image_name))
    )
    placement_mask_path = os.path.join(BASE_DIR, "mvtec_loco_mask", category, image_name)
    placement_mask = cv2.imread(placement_mask_path, cv2.IMREAD_GRAYSCALE)

    synthesized_image = np.array(Image.open(image_path))
    color_counts = find_unique_colors_with_counts(component_mask)

    component_count = random.choices([1, 2, 3], weights=[80, 15, 5], k=1)[0]
    del color_counts[0, 0, 0]

    selected_colors = random.sample(list(color_counts.elements()), component_count)
    selected_counter = Counter(selected_colors)
    occupied_mask = np.zeros_like(component_mask)[:, :, 0]

    for index, (color, _) in enumerate(selected_counter.items(), start=1):
        component_binary_mask = create_binary_image(color, component_mask)

        if len(component_binary_mask.shape) == 3:
            component_gray_mask = cv2.cvtColor(component_binary_mask, cv2.COLOR_BGR2GRAY)
        else:
            component_gray_mask = component_binary_mask

        if check_overlap(occupied_mask, component_gray_mask):
            if index == len(selected_counter):
                return synthesized_image
            continue

        _, component_binary_mask = cv2.threshold(component_gray_mask, 127, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        dilated_component_mask = cv2.dilate(component_binary_mask, kernel, iterations=1)

        synthesized_image = replace_area_redundant(synthesized_image, dilated_component_mask, placement_mask)
    return synthesized_image


def load_grounding_image(image_path):
    image_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image, _ = transform(image_pil, None)
    return image_pil, image


def load_grounding_model(model_config_path, model_checkpoint_path, device):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    load_res = model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    print(load_res)
    return model.eval()


def get_grounding_output(model, image, caption, box_threshold, text_threshold, device):
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."
    model = model.to(device)
    image = image.to(device)
    with torch.no_grad():
        outputs = model(image[None], captions=[caption])

    logits = outputs["pred_logits"].cpu().sigmoid()[0]
    boxes = outputs["pred_boxes"].cpu()[0]
    keep = logits.max(dim=1)[0] > box_threshold
    logits_filt = logits[keep]
    boxes_filt = boxes[keep]

    tokenized = model.tokenizer(caption)
    pred_phrases = []
    for logit in logits_filt:
        pred_phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, model.tokenizer)
        pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")
    return boxes_filt, pred_phrases


def get_category_from_path(image_path):
    parts = image_path.lower().split(os.sep)
    for part in parts:
        if part in CATEGORY_CONFIG:
            return part
    for category in CATEGORY_CONFIG:
        if category in image_path.lower():
            return category
    return None


def replace_one(image_path, output_dir, model, predictor, pipe, args):
    image_pil, image = load_grounding_image(image_path)
    size = image_pil.size
    image_cv = cv2.imread(image_path)
    if image_cv is None:
        raise ValueError(f"Cannot read image: {image_path}")
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

    category = get_category_from_path(image_path)
    if category is None:
        raise ValueError(f"Cannot infer category from image path: {image_path}")
    config = CATEGORY_CONFIG[category]

    boxes_filt = None
    inpaint_prompt = None
    for attempt in range(args.max_retries):
        det_word, inpaint_word = random.sample(config["candidates"], 2)
        inpaint_prompt = config["inpaint_template"].format(word=inpaint_word)
        print(f"  Attempt {attempt + 1}: detect={det_word}, inpaint='{inpaint_prompt}'")
        boxes_filt, _ = get_grounding_output(
            model,
            image,
            det_word,
            args.box_threshold,
            args.text_threshold,
            device=args.device,
        )
        if boxes_filt.size(0) > 0:
            print("  Detection succeeded. Running inpainting...")
            break
        print(f"  No detection for '{det_word}'. Retrying...")
    else:
        raise RuntimeError(f"No valid GroundingDINO detection after {args.max_retries} tries.")

    predictor.set_image(image_cv)

    h, w = size[1], size[0]
    for i in range(boxes_filt.size(0)):
        boxes_filt[i] = boxes_filt[i] * torch.Tensor([w, h, w, h])
        boxes_filt[i][:2] -= boxes_filt[i][2:] / 2
        boxes_filt[i][2:] += boxes_filt[i][:2]

    boxes_filt = boxes_filt.cpu()
    transformed_boxes = predictor.transform.apply_boxes_torch(boxes_filt, image_cv.shape[:2]).to(args.device)
    masks, _, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    if args.inpaint_mode == "merge":
        masks = torch.sum(masks, dim=0).unsqueeze(0)
        masks = torch.where(masks > 0, True, False)

    mask_pil = Image.fromarray(masks[0][0].cpu().numpy())
    image_for_inpaint = Image.fromarray(image_cv)
    image_pil_resized = image_for_inpaint.resize((512, 512))
    mask_pil_resized = mask_pil.resize((512, 512))

    for inpaint_attempt in range(args.max_inpaint_retries):
        try:
            result = pipe(prompt=inpaint_prompt, image=image_pil_resized, mask_image=mask_pil_resized).images[0]
        except Exception as exc:
            print(f"  Inpainting failed: {exc}. Retrying ({inpaint_attempt + 1}/{args.max_inpaint_retries})...")
            continue
        if np.array(result).max() > 10:
            break
        print(f"  Inpainting returned a near-black image. Retrying ({inpaint_attempt + 1}/{args.max_inpaint_retries})...")
    else:
        raise RuntimeError("Stable Diffusion replacement failed after retries.")

    os.makedirs(output_dir, exist_ok=True)
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f"{category}_{image_name}_replace.png")
    result.resize(size).save(out_path)
    print(f"Saved: {out_path}")


def run_replace(args):
    print("Loading Grounding DINO...")
    model = load_grounding_model(args.config, args.grounded_checkpoint, device=args.device)

    print("Loading SAM...")
    sam = build_sam(checkpoint=args.sam_checkpoint).to(args.device)
    predictor = SamPredictor(sam)

    print("Loading Stable Diffusion Inpainting...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float16,
        cache_dir=args.cache_dir,
    )
    pipe = pipe.to(args.device)
    pipe.safety_checker = None

    replace_one(REPLACE_IMAGE_PATH, args.save_dir, model, predictor, pipe, args)


def parse_args():
    parser = argparse.ArgumentParser("CTLAS single-image demo")
    parser.add_argument(
        "--anomaly_type",
        default="all",
        choices=["all", "absence", "misplaced", "redundant", "replace"],
    )
    parser.add_argument("--save_dir", default=os.path.join(BASE_DIR, "save_images"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", default=os.path.join(BASE_DIR, "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"))
    parser.add_argument("--grounded_checkpoint", default=os.path.join(BASE_DIR, "groundingdino_swint_ogc.pth"))
    parser.add_argument("--sam_checkpoint", default=os.path.join(BASE_DIR, "sam_vit_h_4b8939.pth"))
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--inpaint_mode", choices=["first", "merge"], default="first")
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--max_inpaint_retries", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    args.device = device
    jobs = {
        "absence": (ABSENCE_IMAGE_PATH, absence),
        "misplaced": (MISPLACED_IMAGE_PATH, misplaced),
        "redundant": (REDUNDANT_IMAGE_PATH, redundant),
    }
    anomaly_types = ["absence", "misplaced", "redundant", "replace"] if args.anomaly_type == "all" else [args.anomaly_type]

    seed_everything(100)
    for anomaly_type in anomaly_types:
        if anomaly_type == "replace":
            seed_everything(42)
            run_replace(args)
            continue

        image_path, func = jobs[anomaly_type]
        print(f"Generating {anomaly_type}: {image_path}")
        result = func(image_path, device)
        category = image_path.split("/")[-4]
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(args.save_dir, f"{category}_{image_name}_{anomaly_type}.png")
        Image.fromarray(result).save(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

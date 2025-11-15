import os
import glob
import torch
import cv2
import argparse
import numpy as np
from tqdm import tqdm

def run_depth_estimation(input_path, output_path, model_type="MiDaS_small"):
    """
    Generates depth maps for a directory of images using the MiDaS model.
    """
    print(f"Initializing MiDaS model: {model_type}")
    try:
        model = torch.hub.load("intel-isl/MiDaS", model_type)
    except Exception as e:
        print(f"Failed to load MiDaS model. Make sure you have an internet connection.")
        print("You may also need to install timm: pip install timm")
        print(e)
        return

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    model.eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform if "small" in model_type else midas_transforms.dpt_transform

    print(f"Input directory: {input_path}")
    print(f"Output directory: {output_path}")
    os.makedirs(output_path, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(input_path, "*")))
    if not image_files:
        print(f"No images found in {input_path}")
        return

    print(f"Found {len(image_files)} images. Starting depth estimation...")

    with torch.no_grad():
        for img_path in tqdm(image_files, desc="Processing images"):
            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not read image {img_path}. Skipping.")
                    continue
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                input_batch = transform(img).to(device)

                prediction = model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

                depth_map = prediction.cpu().numpy()

                # Normalize and save as a 16-bit PNG to preserve precision
                output_normalized = cv2.normalize(depth_map, None, 0, 65535, cv2.NORM_MINMAX)
                output_16bit = output_normalized.astype(np.uint16)

                filename = os.path.basename(img_path)
                output_filename = os.path.splitext(filename)[0] + ".png"
                cv2.imwrite(os.path.join(output_path, output_filename), output_16bit)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    print("\nDepth estimation complete.")
    print(f"Depth maps saved in: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate depth maps for a set of images.")
    parser.add_argument("-i", "--input_path", required=True, help="Path to the directory containing input images.")
    parser.add_argument("-o", "--output_path", required=True, help="Path to the directory where depth maps will be saved.")
    parser.add_argument("--model_type", default="MiDaS_small", help="MiDaS model type. Options: DPT_Large, DPT_Hybrid, MiDaS_small.")
    args = parser.parse_args()

    run_depth_estimation(args.input_path, args.output_path, args.model_type)

import os
import sys
import importlib.util

import torch
from torch.utils.data import DataLoader
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(BASE_DIR, "TMF-Net.py")
MODEL_PATH = os.path.join(BASE_DIR, "TMF-Net.pth")
TEST_DATA_PATH = "/root/dataset/DNS/test"
BATCH_SIZE = 8
NUM_CLASSES = 3
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def load_model_module(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model definition file not found: {path}")
    spec = importlib.util.spec_from_file_location("tmf_net_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tmf_net_model"] = module
    spec.loader.exec_module(module)
    return module


try:
    model_module = load_model_module(MODULE_PATH)
    DualBranchResNet = model_module.DualBranchResNet
    get_unified_transform = model_module.get_unified_transform
except Exception as e:
    print(f"Error importing model: {e}")
    sys.exit(1)


def get_test_transform():
    return get_unified_transform(is_training=False)


class DendrobiumTestDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.year_folders = {0: "1Y", 1: "2Y", 2: "3Y"}
        self.data_pairs = []

        for class_idx, class_name in self.year_folders.items():
            class_path = os.path.join(root_dir, class_name)
            t1_path = os.path.join(class_path, "T1")
            t2_path = os.path.join(class_path, "T2")
            if not (os.path.exists(t1_path) and os.path.exists(t2_path)):
                print(f"Class folder incomplete, skipped: {class_path}")
                continue
            t1_images = [os.path.join(t1_path, f) for f in os.listdir(t1_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
            t2_images = [os.path.join(t2_path, f) for f in os.listdir(t2_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
            min_length = min(len(t1_images), len(t2_images))
            for i in range(min_length):
                self.data_pairs.append((t1_images[i], t2_images[i], t1_images[i], class_idx))
            print(f"{class_name}: T1={len(t1_images)}, T2={len(t2_images)}, pairs={min_length}")

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        img_path1, img_path2, img_path3, label = self.data_pairs[idx]
        image1 = Image.open(img_path1).convert("RGB")
        image2 = Image.open(img_path2).convert("RGB")
        image3 = Image.open(img_path3).convert("RGB")
        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)
            image3 = self.transform(image3)
        return image1, image2, image3, label, img_path1, img_path2


def load_model(model_path, num_classes=NUM_CLASSES):
    print(f"Loading model from: {model_path}")
    model = DualBranchResNet(num_classes=num_classes, pretrained=False)
    try:
        checkpoint = torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        for key in list(state_dict.keys()):
            if key.startswith("module."):
                state_dict[key[7:]] = state_dict.pop(key)
        model.load_state_dict(state_dict, strict=True)
        print("Model weights loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    model.eval()
    return model


def test_model(model, test_loader, device):
    print("Starting test...")
    correct = 0
    total = 0
    with torch.no_grad():
        for b1_t1, b1_t2, b2_img, labels, _, _ in test_loader:
            b1_t1 = b1_t1.to(device)
            b1_t2 = b1_t2.to(device)
            b2_img = b2_img.to(device)
            labels = labels.to(device)
            outputs = model(b1_t1, b1_t2, b2_img)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    accuracy = 100 * correct / total if total > 0 else 0
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    return accuracy


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model definition: {MODULE_PATH}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Test data path: {TEST_DATA_PATH}")

    if not os.path.exists(TEST_DATA_PATH):
        print(f"Test data path not found: {TEST_DATA_PATH}")
        sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"Model path not found: {MODEL_PATH}")
        sys.exit(1)

    test_transform = get_test_transform()
    test_dataset = DendrobiumTestDataset(TEST_DATA_PATH, transform=test_transform)
    if len(test_dataset) == 0:
        print("No images found in test set")
        sys.exit(1)
    print(f"Test dataset size: {len(test_dataset)}")

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = load_model(MODEL_PATH).to(device)
    test_model(model, test_loader, device)
    print("Test completed!")


if __name__ == "__main__":
    main()

import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from ultralytics import YOLO
import torchvision.transforms as T

crnn_config = {
    "img_height": 32,
    "img_width": 256,
    "cnn_filters": [64, 128, 256, 512],
    "lstm_hidden": 256,
    "lstm_layers": 2,
}

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
blank_idx = 0
char2idx = {c: i + 1 for i, c in enumerate(ALPHABET)}
idx2char = {i + 1: c for i, c in enumerate(ALPHABET)}
vocab_size = len(ALPHABET) + 1

class CRNN(nn.Module):
    def __init__(self, img_h, img_w, cnn_filters, lstm_hidden, lstm_layers, num_classes):
        super().__init__()
        layers = []
        in_ch = 1
        h, w = img_h, img_w
        for out_ch in cnn_filters:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2, 2))
            h //= 2; w //= 2
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.cnn_out_h = h
        self.cnn_out_c = in_ch
        self.lstm = nn.LSTM(self.cnn_out_c * self.cnn_out_h, lstm_hidden,
                            lstm_layers, batch_first=False, bidirectional=True)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        feats = self.cnn(x)
        B, C, H, W = feats.shape
        feats = feats.permute(3, 0, 1, 2).reshape(W, B, C * H)
        out, _ = self.lstm(feats)
        out = self.fc(out)
        out = nn.functional.log_softmax(out, dim=-1)
        return out

def decode_sequence(seq):
    seq = seq.cpu().numpy().tolist()
    out = []
    prev = blank_idx
    for s in seq:
        if s != blank_idx:
            if s != prev:
                out.append(idx2char[s])
                prev = s
        else:
            prev = blank_idx
    return "".join(out)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

detector = YOLO('runs/detect/license_plate_detector/weights/best.pt')

crnn_weights = 'exp_wider_deeper/best_model.pt'
crnn_model = CRNN(
    img_h=crnn_config["img_height"],
    img_w=crnn_config["img_width"],
    cnn_filters=crnn_config["cnn_filters"],
    lstm_hidden=crnn_config["lstm_hidden"],
    lstm_layers=crnn_config["lstm_layers"],
    num_classes=vocab_size
).to(device)
crnn_model.load_state_dict(torch.load(crnn_weights, map_location=device))
crnn_model.eval()

crnn_transform = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((crnn_config["img_height"], crnn_config["img_width"])),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

def pipeline(image_path):
    img_cv = cv2.imread(image_path)
    if img_cv is None:
        return None
    results = detector(image_path, conf=0.25)
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return None
    best_box = max(results[0].boxes, key=lambda b: b.conf)
    x1, y1, x2, y2 = map(int, best_box.xyxy[0].cpu().numpy())
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_cv.shape[1], x2), min(img_cv.shape[0], y2)
    crop = img_cv[y1:y2, x1:x2]
    crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    tensor = crnn_transform(crop_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = crnn_model(tensor)
        pred = logits.permute(1, 0, 2).argmax(2)
        text = decode_sequence(pred[0])
    return text

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image_path', type=str, help='Path to the input image')
    args = parser.parse_args()
    result = pipeline(args.image_path)
    if result is None:
        print("fail")
    else:
        print(result)
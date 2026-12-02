#!/usr/bin/env python3
"""Generate PyTorch reference goldens for Mistral-Multimodal-Embed-1B parity checks.

Usage:
    python3 tools/reference/mistral_embed_reference.py \
        --model ~/models/Mistral-Multimodal-Embed-1B \
        --image image_00.jpg --image image_01.jpg \
        --video video_02.mp4 \
        --out pytorch_golden.json

Then verify lily against the generated JSON:
    ./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
        parity --golden pytorch_golden.json \
        --image image_00.jpg --image image_01.jpg --video video_02.mp4
"""

import argparse
import json
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer


DEFAULT_TEXTS = [
    "iconic windmill",
    "a gothic cathedral",
    "a statue in a sunny square",
    "Un moulin à vent emblématique sous un ciel bleu clair et dégagé.",
]


def read_frames(path: str, num_frames: int = 16):
    cap = cv2.VideoCapture(path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        raise RuntimeError(f"failed to read frame count from {path}")
    indices = np.linspace(0, frame_count - 1, num_frames).round().astype(int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"failed reading frame {idx} from {path}")
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames, frame_count, indices


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Path to Mistral-Multimodal-Embed-1B directory")
    ap.add_argument("--text", action="append", dest="texts", help="Text prompt (repeatable)")
    ap.add_argument("--image", action="append", dest="images", default=[], help="Image path (repeatable)")
    ap.add_argument("--video", default=None, help="Optional video path")
    ap.add_argument("--video-frames", type=int, default=16, help="Frames to sample from video")
    ap.add_argument("--video-size", type=int, default=224, help="Longest edge for video frames")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    texts = args.texts if args.texts else DEFAULT_TEXTS
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok = tokenizer(texts, padding=True, return_tensors="pt")
    token_ids_per_text = [tokenizer.encode(t, add_special_tokens=True) for t in texts]

    pv_imgs = []
    if args.images:
        imgs = [Image.open(p).convert("RGB") for p in args.images]
        proc_img = AutoImageProcessor.from_pretrained(args.model, trust_remote_code=True)
        pv_imgs = proc_img(imgs)["pixel_values"]

    pv_vid = None
    vid_total_frames = 0
    vid_indices = []
    if args.video:
        vid_frames, vid_total_frames, vid_indices = read_frames(args.video, args.video_frames)
        proc_vid = AutoImageProcessor.from_pretrained(
            args.model, trust_remote_code=True, size=args.video_size
        )
        pv_vid = torch.stack(proc_vid(vid_frames)["pixel_values"])

    out = {
        "texts": texts,
        "token_ids": token_ids_per_text,
        "image_shapes": [list(p.shape) for p in pv_imgs],
        "video_shape": list(pv_vid.shape) if pv_vid is not None else [],
        "video_total_frames": vid_total_frames,
        "video_frame_indices": vid_indices,
    }

    for dtype_name, dtype in [("bf16", torch.bfloat16), ("f32", torch.float32)]:
        model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=dtype).eval()
        with torch.inference_mode():
            text_emb = model.get_text_features(tok.input_ids, tok.attention_mask)
            img_emb = (
                model.get_image_features([p.to(dtype=dtype) for p in pv_imgs])
                if pv_imgs
                else None
            )
            vid_emb = (
                model.get_video_features([pv_vid.to(dtype=dtype)])
                if pv_vid is not None
                else None
            )
            entry = {
                "text_embeds": text_emb.float().tolist(),
                "image_embeds": img_emb.float().tolist() if img_emb is not None else [],
                "video_embeds": vid_emb.float().tolist() if vid_emb is not None else [],
            }
            if img_emb is not None:
                entry["image_text_sim"] = (img_emb @ text_emb.T).tolist()
            if vid_emb is not None:
                entry["video_text_sim"] = (vid_emb @ text_emb.T).tolist()
        out[dtype_name] = entry
        del model

    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

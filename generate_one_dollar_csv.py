#!/usr/bin/env python3

"""Generate one synthetic 1$ specimen per input CSV using a trained SDT checkpoint.

Outputs (per input file):
  - <out_dir>/<same_filename>.csv         (tab-separated)
  - <out_dir>/<same_filename>.latent.npz (writer/glyph/content latents)

Notes:
  - SDT inference is deterministic in this repo (uses argmax mixture mean + argmax pen-state).
  - Coordinate normalization in SDT is per-sample. To output in the original coordinate scale,
    we inverse-normalize using the input specimen's (mux, muy, sigma).

Run from the SDT repo root, e.g.:
  python generate_one_dollar_csv.py --cfg configs/OneDollar.yml \
    --checkpoint /path/to/checkpoint-iter189999.pth \
    --input_dir my_dataset --out_dir GeneratedCSV
"""

import argparse
import csv
import glob
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from einops import rearrange

from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from models.model import SDT_Generator
from utils.util import coords_render
import csv
import glob
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from einops import rearrange

from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from models.model import SDT_Generator
from utils.util import coords_render


def _detect_delimiter(path: str) -> str:
    """Heuristic delimiter detection (works for 1$ TSV-with-spaces samples)."""
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        header = f.readline()
    if '\t' in header:
        return '\t'
    if ',' in header:
        return ','
    # fallback: let csv sniff
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        sample = f.read(2048)
    try:
        return csv.Sniffer().sniff(sample).delimiter
    except Exception:
        return '\t'


def _read_rows(path: str) -> List[Dict[str, str]]:
    delim = _detect_delimiter(path)
    rows: List[Dict[str, str]] = []
    with open(path, 'r', encoding='utf-8', errors='ignore', newline='') as f:
        reader = csv.DictReader(f, delimiter=delim)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        for r in reader:
            # strip whitespace from keys and values
            rr = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            rows.append(rr)
    return rows


@dataclass
class ParsedCSV:
    strokes: List[np.ndarray]           # list of (Ni,2) float32 abs points
    times: Optional[np.ndarray]         # (T,) float32 or None



def _rows_to_strokes(rows: List[Dict[str, str]]) -> ParsedCSV:
    """Convert CSV rows into ordered strokes.

    Required: x, y
    Optional: stroke_id, time, is_writing
    """
    if not rows:
        return ParsedCSV(strokes=[], times=None)

    # map lower-case -> original key
    keys = {k.lower(): k for k in rows[0].keys()}

    def get(row: Dict[str, str], name: str) -> Optional[str]:
        k = keys.get(name.lower())
        return row.get(k) if k is not None else None

    xs: List[float] = []
    ys: List[float] = []
    stroke_ids: List[Optional[int]] = []
    times: List[Optional[float]] = []
    is_writing: List[Optional[int]] = []

    for r in rows:
        x = float(get(r, 'x'))
        y = float(get(r, 'y'))
        xs.append(x)
        ys.append(y)

        sid = get(r, 'stroke_id')
        stroke_ids.append(int(float(sid)) if sid not in (None, '') else None)

        t = get(r, 'time')
        times.append(float(t) if t not in (None, '') else None)

        iw = get(r, 'is_writing')
        is_writing.append(int(float(iw)) if iw not in (None, '') else None)

    xs_arr = np.asarray(xs, dtype=np.float32)
    ys_arr = np.asarray(ys, dtype=np.float32)

    # Build strokes by stroke_id if present
    if any(s is not None for s in stroke_ids):
        strokes: List[np.ndarray] = []
        cur_sid = stroke_ids[0]
        cur_pts: List[Tuple[float, float]] = []
        for x, y, sid in zip(xs_arr, ys_arr, stroke_ids):
            if sid != cur_sid and cur_pts:
                if len(cur_pts) >= 2:
                    strokes.append(np.asarray(cur_pts, dtype=np.float32))
                cur_pts = []
                cur_sid = sid
            cur_pts.append((float(x), float(y)))
        if len(cur_pts) >= 2:
            strokes.append(np.asarray(cur_pts, dtype=np.float32))

        t_out = None
        if all(t is not None for t in times):
            t_out = np.asarray(times, dtype=np.float32)
        return ParsedCSV(strokes=strokes, times=t_out)

    # If no stroke_id, split by contiguous is_writing==1 segments
    if any(v is not None for v in is_writing):
        iw_arr = np.asarray([(v if v is not None else 1) for v in is_writing], dtype=np.int32)
        strokes = []
        start = None
        for i, v in enumerate(iw_arr):
            if v == 1 and start is None:
                start = i
            if (v == 0 or i == len(iw_arr) - 1) and start is not None:
                end = i if v == 0 else i + 1
                if end - start >= 2:
                    strokes.append(np.stack([xs_arr[start:end], ys_arr[start:end]], axis=1))
                start = None
        t_out = None
        if all(t is not None for t in times):
            t_out = np.asarray(times, dtype=np.float32)
        return ParsedCSV(strokes=strokes if strokes else [np.stack([xs_arr, ys_arr], axis=1)], times=t_out)

    # Fallback: single stroke
    t_out = None
    if all(t is not None for t in times):
        t_out = np.asarray(times, dtype=np.float32)
    return ParsedCSV(strokes=[np.stack([xs_arr, ys_arr], axis=1)], times=t_out)



def normalize_xys_with_params(xys: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Same as utils.util.normalize_xys, but also returns (mux, muy, sigma) for inverse transform.

    xys: (T,5) [x, y, p1, p2, p3] in absolute coords.
    """
    xys = np.array(xys, dtype=np.float32, copy=True)

    stroke_state = np.cumsum(np.concatenate((np.array([0.0], dtype=np.float32), xys[:, -2]))[:-1])
    px_sum = py_sum = len_sum = 0.0
    for i in range(0, xys.shape[0] - 2):
        if stroke_state[i] == stroke_state[i + 1]:
            xy1 = xys[i][:2]
            xy2 = xys[i + 1][:2]
            temp_len = float(np.sqrt(np.sum((xy2 - xy1) ** 2)))
            temp_p = temp_len * (xy1 + xy2) / 2.0
            px_sum += float(temp_p[0])
            py_sum += float(temp_p[1])
            len_sum += temp_len

    if len_sum == 0:
        raise Exception("Broken online specimen (len_sum==0)")

    mux = px_sum / len_sum
    muy = py_sum / len_sum

    dx_sum = dy_sum = 0.0
    for i in range(0, xys.shape[0] - 2):
        if stroke_state[i] == stroke_state[i + 1]:
            xy1 = xys[i][:2]
            xy2 = xys[i + 1][:2]
            temp_len = float(np.sqrt(np.sum((xy2 - xy1) ** 2)))
            temp_dx = temp_len * (((xy1[0] - mux) ** 2) + ((xy2[0] - mux) ** 2) + (xy1[0] - mux) * (xy2[0] - mux)) / 3.0
            temp_dy = temp_len * (((xy1[1] - muy) ** 2) + ((xy2[1] - muy) ** 2) + (xy1[1] - muy) * (xy2[1] - muy)) / 3.0
            dx_sum += float(temp_dx)
            dy_sum += float(temp_dy)

    sigma = float(np.sqrt(dx_sum / len_sum))
    if sigma == 0.0:
        sigma = float(np.sqrt(dy_sum / len_sum))
    if sigma == 0.0:
        sigma = 1.0

    xys[:, 0] = (xys[:, 0] - mux) / sigma
    xys[:, 1] = (xys[:, 1] - muy) / sigma
    return xys, mux, muy, sigma


def strokes_abs_to_sdt_seq(strokes_abs: List[np.ndarray]) -> Tuple[np.ndarray, float, float, float]:
    """strokes_abs -> SDT sequence (dx,dy,p1,p2,p3) AFTER per-sample normalization.

    Returns: seq (T,5), mux, muy, sigma (for inverse normalization).
    """
    pts: List[List[float]] = []
    for stroke in strokes_abs:
        for x, y in stroke:
            pts.append([float(x), float(y), 1.0, 0.0, 0.0])
        if len(stroke) > 0:
            pts[-1][2:] = [0.0, 1.0, 0.0]  # end-of-stroke
    if len(pts) == 0:
        raise ValueError("Empty strokes")

    xys = np.asarray(pts, dtype=np.float32)
    xys_norm, mux, muy, sigma = normalize_xys_with_params(xys)

    dxy = np.zeros((xys_norm.shape[0], 2), dtype=np.float32)
    dxy[1:] = xys_norm[1:, :2] - xys_norm[:-1, :2]
    seq = np.concatenate([dxy, xys_norm[:, 2:]], axis=1).astype(np.float32)
    seq[0, 0:2] = 0.0
    return seq, mux, muy, sigma


def render_seq(seq: np.ndarray, h: int, w: int, thickness: int = 2, board: int = 5) -> np.ndarray:
    """Render a normalized SDT seq (dx,dy,...) to a grayscale image array in [0,255]."""
    seq_copy = np.array(seq, dtype=np.float32, copy=True)
    img = coords_render(seq_copy, split=True, width=w, height=h, thickness=thickness, board=board)
    return np.asarray(img, dtype=np.uint8)


def parse_writer_and_class(path: str) -> Tuple[str, str]:
    """Default 1$ naming: s01-arrow-fast-t02.csv -> (s01, arrow)."""
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    parts = name.split('-')
    if len(parts) >= 2 and parts[0].lower().startswith('s'):
        return parts[0], parts[1]
    return "writer_unknown", parts[0]


def build_prototypes(paths_by_class: Dict[str, List[str]], img_h: int, img_w: int,
                     prototype_k: int, seed: int) -> Dict[str, np.ndarray]:
    rng = random.Random(seed)
    protos: Dict[str, np.ndarray] = {}
    for cls, paths in paths_by_class.items():
        chosen = list(paths)
        rng.shuffle(chosen)
        chosen = chosen[:max(1, prototype_k)]
        acc = None
        count = 0
        for p in chosen:
            try:
                rows = _read_rows(p)
                parsed = _rows_to_strokes(rows)
                seq, _, _, _ = strokes_abs_to_sdt_seq(parsed.strokes)
                img = render_seq(seq, img_h, img_w)
                arr = img.astype(np.float32)
                acc = arr if acc is None else (acc + arr)
                count += 1
            except Exception:
                continue
        if acc is None or count == 0:
            protos[cls] = (np.ones((img_h, img_w), dtype=np.uint8) * 255)
        else:
            protos[cls] = (acc / float(count)).astype(np.uint8)
    return protos


def extract_latents(model: SDT_Generator, style_imgs: torch.Tensor, char_img: torch.Tensor) -> Dict[str, np.ndarray]:
    """Extract per-sample latents from the encoders.

    Returns numpy arrays (B,dim) on CPU.
    """
    model.eval()
    with torch.no_grad():
        B, N, C, H, W = style_imgs.shape
        x = style_imgs.reshape(B * N, C, H, W)
        feat = model.Feat_Encoder(x)  # (B*N, 512, 2, 2)
        feat = feat.reshape(B * N, 512, -1).permute(2, 0, 1)  # (4, B*N, 512)
        feat = model.add_position(feat)

        memory = model.base_encoder(feat)
        mem_w = model.writer_head(memory)
        mem_g = model.glyph_head(memory)

        # group by images: (4, B*N, 512) -> (4*N, B, 512)
        mem_w = rearrange(mem_w, 't (b n) c -> (t n) b c', b=B, n=N)
        mem_g = rearrange(mem_g, 't (b n) c -> (t n) b c', b=B, n=N)

        writer_lat = mem_w.mean(dim=0)   # (B, 512)
        glyph_lat = mem_g.mean(dim=0)   # (B, 512)

        char_tokens = model.content_encoder(char_img)  # (4, B, 512)
        content_lat = char_tokens.mean(dim=0)          # (B, 512)

        # Also save 256-d contrastive projection space (sometimes handy for plots)
        writer_proj = model.pro_mlp_writer(writer_lat)
        glyph_proj = model.pro_mlp_character(glyph_lat)

        out = {
            'writer_latent_512': writer_lat.detach().cpu().numpy(),
            'glyph_latent_512': glyph_lat.detach().cpu().numpy(),
            'content_latent_512': content_lat.detach().cpu().numpy(),
            'writer_proj_256': writer_proj.detach().cpu().numpy(),
            'glyph_proj_256': glyph_proj.detach().cpu().numpy(),
            'style_latent_concat_1024': torch.cat([writer_lat, glyph_lat], dim=1).detach().cpu().numpy(),
        }
        return out


def sdt_seq_to_csv(seq: np.ndarray, mux: float, muy: float, sigma: float,
                   time_like: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert SDT seq (dx,dy,p1,p2,p3) to columns for 1$ CSV."""
    # prepend SOS like SDT test.py does
    sos = np.asarray([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    seq = np.concatenate([sos, seq.astype(np.float32)], axis=0)

    # cut at first pen-end
    end_idx = np.where(seq[:, 4] == 1.0)[0]
    if len(end_idx) > 0:
        seq = seq[:int(end_idx[0])]  # exclude the pen-end row

    # absolute normalized coordinates
    xy_norm = np.cumsum(seq[:, 0:2], axis=0)
    x = xy_norm[:, 0] * sigma + mux
    y = xy_norm[:, 1] * sigma + muy

    # stroke ids from pen-up markers (p2==1 means end of stroke at that point)
    stroke_id = np.zeros((seq.shape[0],), dtype=np.int32)
    sid = 1
    for i in range(seq.shape[0]):
        stroke_id[i] = sid
        if seq[i, 3] == 1.0:
            sid += 1

    # time: linearly map to input duration if provided
    if time_like is not None and len(time_like) >= 2:
        t0 = float(time_like[0])
        t1 = float(time_like[-1])
        time = np.linspace(t0, t1, num=seq.shape[0], dtype=np.float32)
    else:
        time = np.arange(seq.shape[0], dtype=np.float32)

    # 1$ files usually keep is_writing==1 for recorded points
    is_writing = np.ones((seq.shape[0],), dtype=np.float32)

    return stroke_id.astype(np.float32), x.astype(np.float32), y.astype(np.float32), time, is_writing


def write_tsv(path: str, stroke_id: np.ndarray, x: np.ndarray, y: np.ndarray, time: np.ndarray, is_writing: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['stroke_id', 'x', 'y', 'time', 'is_writing'])
        for sid, xx, yy, tt, iw in zip(stroke_id, x, y, time, is_writing):
            writer.writerow([f"{sid:.6f}", f"{xx:.6f}", f"{yy:.6f}", f"{tt:.6f}", f"{iw:.6f}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', dest='cfg_file', required=True)
    ap.add_argument('--checkpoint', required=True, help='Path to checkpoint-iterXXXXXX.pth')
    ap.add_argument('--input_dir', required=True, help='Folder containing 1$ CSV files')
    ap.add_argument('--out_dir', required=True, help='Output folder')
    ap.add_argument('--max_len', type=int, default=120)
    ap.add_argument('--seed', type=int, default=1001)
    ap.add_argument('--content_mode', choices=['prototype', 'self'], default='prototype',
                    help='prototype: class prototype image (training-like). self: render the input specimen as content.')
    ap.add_argument('--style_mode', choices=['writer', 'self'], default='writer',
                    help='writer: sample K style refs from same writer. self: use the input file repeated K times.')
    ap.add_argument('--prototype_k', type=int, default=10, help='How many samples per class to average for prototype content image.')
    ap.add_argument('--img_thickness', type=int, default=2)
    args = ap.parse_args()

    cfg_from_file(args.cfg_file)
    assert_and_infer_cfg()

    rng = random.Random(args.seed)

    # Collect CSVs (recursive)
    all_files = sorted(glob.glob(os.path.join(args.input_dir, '**', '*.csv'), recursive=True))
    if not all_files:
        raise SystemExit(f"No CSV files found under: {args.input_dir}")

    # index by writer / class
    by_writer: Dict[str, List[str]] = {}
    by_class: Dict[str, List[str]] = {}
    for p in all_files:
        w, c = parse_writer_and_class(p)
        by_writer.setdefault(w, []).append(p)
        by_class.setdefault(c, []).append(p)

    img_h = int(cfg.TRAIN.IMG_H)
    img_w = int(cfg.TRAIN.IMG_W)
    num_style = int(cfg.MODEL.NUM_IMGS)

    print(f"Found {len(all_files)} CSV files. num_style={num_style}, content_mode={args.content_mode}, style_mode={args.style_mode}")

    # build class prototypes once
    prototypes = build_prototypes(by_class, img_h, img_w, prototype_k=args.prototype_k, seed=args.seed)

    # build model
    model = SDT_Generator(num_encoder_layers=cfg.MODEL.ENCODER_LAYERS,
                          num_head_layers=cfg.MODEL.NUM_HEAD_LAYERS,
                          wri_dec_layers=cfg.MODEL.WRI_DEC_LAYERS,
                          gly_dec_layers=cfg.MODEL.GLY_DEC_LAYERS).to('cuda')
    ckpt = torch.load(args.checkpoint, map_location='cuda')
    model.load_state_dict(ckpt)
    model.eval()

    for p in all_files:
        rel = os.path.relpath(p, args.input_dir)
        out_csv = os.path.join(args.out_dir, rel)
        out_npz = os.path.splitext(out_csv)[0] + '.latent.npz'

        try:
            rows = _read_rows(p)
            parsed = _rows_to_strokes(rows)
            seq_in, mux, muy, sigma = strokes_abs_to_sdt_seq(parsed.strokes)

            # build style refs
            w, c = parse_writer_and_class(p)
            if args.style_mode == 'self':
                style_paths = [p] * num_style
            else:
                pool = by_writer.get(w, [p])
                style_paths = [rng.choice(pool) for _ in range(num_style)]

            imgs = []
            for sp in style_paths:
                r2 = _read_rows(sp)
                ps = _rows_to_strokes(r2)
                seq_s, _, _, _ = strokes_abs_to_sdt_seq(ps.strokes)
                img = render_seq(seq_s, img_h, img_w, thickness=args.img_thickness)
                imgs.append(img.astype(np.float32) / 255.0)
            style_imgs = np.stack(imgs, axis=0)[:, None, :, :]  # (N,1,H,W)

            # content image
            if args.content_mode == 'self':
                char_img = render_seq(seq_in, img_h, img_w, thickness=args.img_thickness).astype(np.float32) / 255.0
            else:
                char_img = prototypes[c].astype(np.float32) / 255.0

            # tensors
            style_t = torch.tensor(style_imgs[None, ...], dtype=torch.float32, device='cuda')  # (1,N,1,H,W)
            char_t = torch.tensor(char_img[None, None, ...], dtype=torch.float32, device='cuda')  # (1,1,H,W)

            # inference
            with torch.no_grad():
                pred = model.inference(style_t, char_t, args.max_len)[0].detach().cpu().numpy()  # (T,5)

            # save latents
            latents = extract_latents(model, style_t, char_t)
            os.makedirs(os.path.dirname(out_npz), exist_ok=True)
            np.savez(out_npz, **{k: v.squeeze(0) for k, v in latents.items()})

            # convert to CSV columns and write
            stroke_id, x, y, time, is_writing = sdt_seq_to_csv(pred, mux, muy, sigma, parsed.times)
            write_tsv(out_csv, stroke_id, x, y, time, is_writing)

        except Exception as e:
            print(f"[WARN] failed on {p}: {e}")

    print("Done.")


if __name__ == '__main__':
    main()

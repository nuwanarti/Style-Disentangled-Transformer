import random
from utils.util import normalize_xys
from torch.utils.data import Dataset
import os
import torch
import numpy as np
import pickle
from torchvision import transforms
import lmdb
from utils.util import corrds2xys, coords_render
import codecs
import glob
import cv2
from PIL import ImageDraw, Image
transform_data = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean = (0.5), std = (0.5))
])

script={"CHINESE":['CASIA_CHINESE', 'Chinese_content.pkl'],
        'JAPANESE':['TUATHANDS_JAPANESE', 'Japanese_content.pkl'],
        "ENGLISH":['CASIA_ENGLISH', 'English_content.pkl']
        }

class ScriptDataset(Dataset):
    def __init__(self, root='data', dataset='CHINESE', is_train=True, num_img = 15):
        data_path = os.path.join(root, script[dataset][0])
        self.dataset = dataset
        self.content = pickle.load(open(os.path.join(data_path, script[dataset][1]), 'rb')) #content samples
        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.all_writer = pickle.load(open(os.path.join(data_path, 'writer_dict.pkl'), 'rb'))
        self.is_train = is_train
        if self.is_train:
            lmdb_path = os.path.join(data_path, 'train') # online characters
            self.img_path = os.path.join(data_path, 'train_style_samples') # style samples
            self.num_img = num_img*2
            self.writer_dict = self.all_writer['train_writer']
        else:
            lmdb_path = os.path.join(data_path, 'test') # online characters
            self.img_path = os.path.join(data_path, 'test_style_samples') # style samples
            self.num_img = num_img
            self.writer_dict = self.all_writer['test_writer']
        if not os.path.exists(lmdb_path):
            raise IOError("input the correct lmdb path")
        
        self.lmdb = lmdb.open(lmdb_path, max_readers=8, readonly=True, lock=False, readahead=False, meminit=False)
        if script[dataset][0] == "CASIA_CHINESE" :
            self.max_len = -1  # Do not filter characters with many trajectory points
        else: # Japanese, Indic, English
            self.max_len = 150

        self.all_path = {}
        for pkl in os.listdir(self.img_path):
            writer = pkl.split('.')[0]
            self.all_path[writer] = os.path.join(self.img_path, pkl)

        with self.lmdb.begin(write=False) as txn:
            self.num_sample = int(txn.get('num_sample'.encode('utf-8')).decode())
            if self.max_len <= 0:
                self.indexes = list(range(0, self.num_sample))
            else:
                print('Filter the characters containing more than max_len points')
                self.indexes = []
                for i in range(self.num_sample):
                    data_id = str(i).encode('utf-8')
                    data_byte = txn.get(data_id)
                    coords = pickle.loads(data_byte)['coordinates']
                    if len(coords) < self.max_len:
                        self.indexes.append(i)
                    else:
                        pass

    def __getitem__(self, index):
        index = self.indexes[index]
        with self.lmdb.begin(write=False) as txn:
            data = pickle.loads(txn.get(str(index).encode('utf-8')))
            tag_char, coords, fname = data['tag_char'], data['coordinates'], data['fname']
        char_img = self.content[tag_char] # content samples
        char_img = char_img/255. # Normalize pixel values between 0.0 and 1.0
        writer = data['fname'].split('.')[0]
        img_path_list = self.all_path[writer]
        with open(img_path_list, 'rb') as f:
            style_samples = pickle.load(f)
        img_list = []
        img_label = []
        random_indexs = random.sample(range(len(style_samples)), self.num_img)
        for idx in random_indexs:
            tmp_img = style_samples[idx]['img']
            tmp_img = tmp_img/255.
            tmp_label = style_samples[idx]['label']
            img_list.append(tmp_img)
            if self.dataset == 'JAPANESE':
                tmp_label = bytes.fromhex(tmp_label[5:])
                tmp_label = codecs.decode(tmp_label, "cp932")
            img_label.append(tmp_label)
        img_list = np.expand_dims(np.array(img_list), 1) # [N, C, H, W], C=1
        coords = normalize_xys(coords) # Coordinate Normalization

        #### Convert absolute coordinate values into relative ones
        coords[1:, :2] = coords[1:, :2] - coords[:-1, :2]

        writer_id = self.writer_dict[fname]
        character_id = self.char_dict.find(tag_char)
        label_id = []
        for i in range(self.num_img):
            label_id.append(self.char_dict.find(img_label[i]))
        return {'coords': torch.Tensor(coords),
                'character_id': torch.Tensor([character_id]),
                'writer_id': torch.Tensor([writer_id]),
                'img_list': torch.Tensor(img_list),
                'char_img': torch.Tensor(char_img),
                'img_label': torch.Tensor([label_id])}

    def __len__(self):
        return len(self.indexes)

    def collate_fn_(self, batch_data):
        bs = len(batch_data)
        max_len = max([s['coords'].shape[0] for s in batch_data]) + 1
        output = {'coords': torch.zeros((bs, max_len, 5)), # (x, y, state_1, state_2, state_3)
                  'coords_len': torch.zeros((bs, )),
                  'character_id': torch.zeros((bs,)),
                  'writer_id': torch.zeros((bs,)),
                  'img_list': [],
                  'char_img': [],
                  'img_label': []}
        output['coords'][:,:,-1] = 1 # pad to a fixed length with pen-end state
        
        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            output['coords'][i, 0, :2] = 0 ### put pen-down state in the first token
            output['coords_len'][i] = s
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']
            output['img_list'].append(batch_data[i]['img_list'])
            output['char_img'].append(batch_data[i]['char_img'])
            output['img_label'].append(batch_data[i]['img_label'])
        output['img_list'] = torch.stack(output['img_list'], 0) # -> (B, num_img, 1, H, W)
        temp = torch.stack(output['char_img'], 0)
        output['char_img'] = temp.unsqueeze(1)
        output['img_label'] = torch.cat(output['img_label'], 0)
        output['img_label'] = output['img_label'].view(-1, 1).squeeze()
        return output
        
####################################################################################################
# 1$ (One-Dollar) dataset adapter
# ----------------------------------------------------------------------------------------------
# The original SDT code expects:
#   - target online sequence as (dx, dy, p1, p2, p3)
#   - a content reference image (1x64x64)
#   - a set of style reference images from the same writer (num_imgs or 2*num_imgs during training)
#
# This adapter lets you train SDT directly from per-sample CSV files (tab or comma separated) that
# contain at least x,y and optionally stroke_id / is_writing.
####################################################################################################

import csv
import hashlib

class SimpleVocab:
    """A tiny helper that mimics the interface used in ScriptDataset:
       - vocab.find(token) -> index
       - vocab[index] -> token
    """
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.tokens)}

    def find(self, token):
        return self.stoi[token]

    def __getitem__(self, idx):
        return self.tokens[idx]

    def __len__(self):
        return len(self.tokens)


def _detect_delimiter(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        head = f.readline()
    # Heuristic: tabs are common for 1$ exports
    if head.count('\t') >= head.count(','):
        return '\t'
    return ','


def _read_points_csv(path):
    """Return list of dict rows with stripped keys."""
    delimiter = _detect_delimiter(path)
    rows = []
    with open(path, 'r', encoding='utf-8', errors='ignore', newline='') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        for r in reader:
            rr = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            rows.append(rr)
    return rows


def _rows_to_strokes(rows):
    """
    Convert CSV rows to a list of strokes, each stroke is an (N,2) float array in absolute coords.
    Accepted columns:
      - x, y (required)
      - stroke_id (optional) -> stroke segmentation
      - is_writing (optional) -> if present, keep only contiguous segments where is_writing==1
    """
    if len(rows) == 0:
        return []

    # normalize common fieldnames
    keys = {k.lower(): k for k in rows[0].keys()}
    def _get(row, name, default=None):
        k = keys.get(name.lower(), None)
        return row.get(k, default) if k is not None else default

    # read numeric arrays
    xs, ys = [], []
    stroke_ids = []
    is_writing = []

    for r in rows:
        x = float(_get(r, 'x'))
        y = float(_get(r, 'y'))
        xs.append(x); ys.append(y)
        sid = _get(r, 'stroke_id', None)
        stroke_ids.append(float(sid) if sid not in (None, '') else None)
        iw = _get(r, 'is_writing', None)
        is_writing.append(float(iw) if iw not in (None, '') else None)

    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)

    # If stroke_id exists, group by it (stable order)
    if any(s is not None for s in stroke_ids):
        stroke_ids = np.asarray([int(s) if s is not None else -1 for s in stroke_ids], dtype=np.int32)
        strokes = []
        for sid in np.unique(stroke_ids):
            if sid < 0:
                continue
            idx = np.where(stroke_ids == sid)[0]
            if len(idx) < 2:
                continue
            pts = np.stack([xs[idx], ys[idx]], axis=1)
            strokes.append(pts)
        if len(strokes) > 0:
            return strokes

    # Otherwise, use is_writing to split into contiguous pen-down segments
    if any(v is not None for v in is_writing):
        iw = np.asarray([int(v) if v is not None else 1 for v in is_writing], dtype=np.int32)
        strokes = []
        start = None
        for i, v in enumerate(iw):
            if v == 1 and start is None:
                start = i
            if (v == 0 or i == len(iw)-1) and start is not None:
                end = i if v == 0 else i+1
                if end - start >= 2:
                    strokes.append(np.stack([xs[start:end], ys[start:end]], axis=1))
                start = None
        if len(strokes) > 0:
            return strokes

    # Fallback: single stroke
    if len(xs) >= 2:
        return [np.stack([xs, ys], axis=1)]
    return []


def _strokes_abs_to_sdt_seq(strokes_abs):
    """
    strokes_abs: list of (Ni,2) absolute xy arrays.
    Return: (T,5) float32 -> (dx, dy, p1, p2, p3) with p3 reserved for padding.
    """
    # Build absolute xy with pen states
    pts = []
    for stroke in strokes_abs:
        for x, y in stroke:
            pts.append([x, y, 1.0, 0.0, 0.0])
        if len(stroke) > 0:
            pts[-1][2:] = [0.0, 1.0, 0.0]  # end of stroke -> pen-up
    if len(pts) == 0:
        raise ValueError("Empty stroke after parsing.")
    xys = np.asarray(pts, dtype=np.float32)

    # Normalize in absolute space (paper's preprocessing)
    xys = normalize_xys(xys)

    # Convert abs -> delta (dx,dy). Keep pen states aligned with the destination point.
    dxy = np.zeros((xys.shape[0], 2), dtype=np.float32)
    dxy[1:] = xys[1:, :2] - xys[:-1, :2]
    seq = np.concatenate([dxy, xys[:, 2:]], axis=1).astype(np.float32)
    seq[0, 0:2] = 0.0  # first token has zero motion
    return seq


def _parse_1dollar_filename(path):
    """
    Common 1$ naming: s01-arrow-fast-t02.csv
    Returns: writer_str, class_str
    """
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    parts = name.split('-')
    if len(parts) >= 2 and parts[0].lower().startswith('s'):
        return parts[0], parts[1]
    # fallback
    return "writer_unknown", parts[0]


class OneDollarDataset(Dataset):
    """
    Train SDT directly on a folder of CSVs.

    Directory layout:
      <root>/<DATASET>/  (or simply <root>/ if you point PATH directly)
        *.csv

    Each CSV must have columns: x, y, and optionally stroke_id / is_writing.

    Returns the same keys as ScriptDataset:
      coords, character_id, writer_id, img_list, char_img, img_label
    """
    def __init__(self, root='data', dataset='ONE_DOLLAR', is_train=True,
                 num_img=15, img_h=64, img_w=64, thickness=2,
                 train_split=0.9, seed=1001, max_len=None):
        super().__init__()
        # Resolve data directory
        candidate = os.path.join(root, dataset)
        if os.path.isdir(candidate):
            data_dir = candidate
        else:
            data_dir = root

        self.is_train = is_train
        self.num_img = num_img * 2 if is_train else num_img
        self.img_h = img_h
        self.img_w = img_w
        self.thickness = thickness
        self.max_len = max_len
        self.rng = random.Random(seed)

        self.files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
        if len(self.files) == 0:
            raise IOError(f"No CSV files found in: {data_dir}")

        # Parse metadata
        samples = []
        writers = set()
        classes = set()
        for p in self.files:
            w, c = _parse_1dollar_filename(p)
            samples.append({'path': p, 'writer': w, 'class': c})
            writers.add(w); classes.add(c)

        self.char_dict = SimpleVocab(sorted(classes))
        self.writer_dict = {w: i for i, w in enumerate(sorted(writers))}

        # group by writer for style sampling
        self.by_writer = {}
        for s in samples:
            self.by_writer.setdefault(s['writer'], []).append(s)

        # deterministic split (global)
        idxs = list(range(len(samples)))
        idxs.sort(key=lambda i: hashlib.md5(samples[i]['path'].encode('utf-8')).hexdigest())
        split = int(len(idxs) * train_split)
        train_idxs = idxs[:split]
        test_idxs = idxs[split:]
        self.samples = [samples[i] for i in (train_idxs if is_train else test_idxs)]
        if len(self.samples) == 0:
            # edge case: very small dataset
            self.samples = samples

        # Optional length filtering
        self.indexes = []
        self._coords_cache = {}
        self._img_cache = {}
        for i, s in enumerate(self.samples):
            try:
                seq = self._load_seq(s['path'])
                if (self.max_len is None) or (seq.shape[0] < self.max_len):
                    self.indexes.append(i)
            except Exception:
                # skip broken samples
                continue
        if len(self.indexes) == 0:
            raise RuntimeError("All samples were filtered out (check max_len or CSV format).")

        # Precompute a content prototype image per class (rendered from a few samples).
        self.content = {}
        cls_to_paths = {}
        for s in samples:
            cls_to_paths.setdefault(s['class'], []).append(s['path'])
        for cls, paths in cls_to_paths.items():
            # average up to 10 renders
            acc = None
            count = 0
            for p in paths[:10]:
                try:
                    seq = self._load_seq(p)
                    img = self._render_seq(seq)
                    arr = np.asarray(img, dtype=np.float32)
                    acc = arr if acc is None else (acc + arr)
                    count += 1
                except Exception:
                    continue
            if acc is None:
                # fallback: blank canvas
                acc = np.ones((self.img_h, self.img_w), dtype=np.float32) * 255.0
                count = 1
            proto = (acc / max(count, 1)).astype(np.uint8)
            self.content[cls] = proto

    def _load_seq(self, path):
        if path in self._coords_cache:
            return self._coords_cache[path]
        rows = _read_points_csv(path)
        strokes = _rows_to_strokes(rows)
        seq = _strokes_abs_to_sdt_seq(strokes)
        self._coords_cache[path] = seq
        return seq

    def _render_seq(self, seq):
        # coords_render modifies input via cumsum -> copy!
        seq_copy = np.array(seq, dtype=np.float32, copy=True)
        img = coords_render(seq_copy, split=True, width=self.img_w, height=self.img_h,
                            thickness=self.thickness, board=5)
        return img

    def __getitem__(self, index):
        index = self.indexes[index]
        s = self.samples[index]
        path = s['path']
        writer = s['writer']
        cls = s['class']

        seq = self._load_seq(path)

        # content reference image (prototype for this class)
        char_img = self.content[cls].astype(np.float32) / 255.0  # (H,W)

        # style references from the same writer
        writer_pool = self.by_writer.get(writer, [s])
        # sample with replacement if not enough
        k = self.num_img
        chosen = [self.rng.choice(writer_pool) for _ in range(k)]
        img_list = []
        img_label = []
        for item in chosen:
            p = item['path']
            if p in self._img_cache:
                img = self._img_cache[p]
            else:
                img = np.asarray(self._render_seq(self._load_seq(p)), dtype=np.uint8)
                self._img_cache[p] = img
            img_list.append(img.astype(np.float32) / 255.0)
            img_label.append(item['class'])

        # map ids
        character_id = self.char_dict.find(cls)
        writer_id = self.writer_dict[writer]
        label_id = [self.char_dict.find(l) for l in img_label]

        # shapes:
        #   coords: (T,5)
        #   img_list: (num_img, 1, H, W)
        img_list = np.stack(img_list, axis=0)
        img_list = img_list[:, None, :, :]

        return {'coords': torch.tensor(seq, dtype=torch.float32),
                'character_id': torch.tensor([character_id], dtype=torch.float32),
                'writer_id': torch.tensor([writer_id], dtype=torch.float32),
                'img_list': torch.tensor(img_list, dtype=torch.float32),
                'char_img': torch.tensor(char_img, dtype=torch.float32),
                'img_label': torch.tensor([label_id], dtype=torch.float32)}

    def __len__(self):
        return len(self.indexes)
    
    def collate_fn_(self, batch_data):
        bs = len(batch_data)

        # +1 ensures every sample gets at least one pen-end padded step
        max_len = max([s['coords'].shape[0] for s in batch_data]) + 1

        output = {
            'coords': torch.zeros((bs, max_len, 5)),  # (dx, dy, p1, p2, p3)
            'coords_len': torch.zeros((bs, )),
            'character_id': torch.zeros((bs, )),
            'writer_id': torch.zeros((bs, )),
            'img_list': [],
            'char_img': []
        }

        # pad with pen-end
        output['coords'][:, :, -1] = 1

        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            output['coords_len'][i] = s
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']
            output['img_list'].append(batch_data[i]['img_list'])
            output['char_img'].append(batch_data[i]['char_img'])

        # stack tensors
        output['img_list'] = torch.stack(output['img_list'], 0)   # (B, num_img, 1, H, W)
        output['char_img'] = torch.stack(output['char_img'], 0).unsqueeze(1)  # (B, 1, H, W)

        return output

"""
 loading generated online characters for evaluating the generation quality
"""
class Online_Dataset(Dataset):
    def __init__(self, data_path):
        lmdb_path = os.path.join(data_path, 'test')
        print("loading characters from", lmdb_path)
        if not os.path.exists(lmdb_path):
            raise IOError("input the correct lmdb path")

        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.writer_dict = pickle.load(open(os.path.join(data_path, 'writer_dict.pkl'), 'rb'))
        self.lmdb = lmdb.open(lmdb_path, max_readers=8, readonly=True, lock=False, readahead=False, meminit=False)

        with self.lmdb.begin(write=False) as txn:
            self.num_sample = int(txn.get('num_sample'.encode('utf-8')).decode())
            self.indexes = list(range(0, self.num_sample))

    def __getitem__(self, index):
        with self.lmdb.begin(write=False) as txn:
            data = pickle.loads(txn.get(str(index).encode('utf-8')))
            character_id, coords, writer_id, coords_gt = data['character_id'], \
                data['coordinates'], data['writer_id'], data['coords_gt']
        try:
            coords, coords_gt = corrds2xys(coords), corrds2xys(coords_gt)
        except:
            print('Error in character format conversion')
            return self[index+1]
        return {'coords': torch.Tensor(coords),
                'character_id': torch.Tensor([character_id]),
                'writer_id': torch.Tensor([writer_id]),
                'coords_gt': torch.Tensor(coords_gt)}

    def __len__(self):
        return len(self.indexes)

    def collate_fn_(self, batch_data):
        bs = len(batch_data)
        max_len = max([s['coords'].shape[0] for s in batch_data])
        max_len_gt = max([h['coords_gt'].shape[0] for h in batch_data])
        output = {'coords': torch.zeros((bs, max_len, 5)),  # preds -> (x,y,state) 
                  'coords_gt':torch.zeros((bs, max_len_gt, 5)), # gt -> (x,y,state) 
                  'coords_len': torch.zeros((bs, )),
                  'len_gt': torch.zeros((bs, )),
                  'character_id': torch.zeros((bs,)),
                  'writer_id': torch.zeros((bs,))}

        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            h =  batch_data[i]['coords_gt'].shape[0]
            output['coords_gt'][i, :h] = batch_data[i]['coords_gt']
            output['coords_len'][i], output['len_gt'][i] = s, h
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']
        return output
    

class UserDataset(Dataset):
    def __init__(self, root='data', dataset='CHINESE', style_path='style_samples'):
        data_path = os.path.join(root, script[dataset][0])
        self.content = pickle.load(open(os.path.join(data_path, script[dataset][1]), 'rb')) #content samples
        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.style_path = glob.glob(style_path+'/*.[jp][pn]g')

    def __len__(self):
        return len(self.char_dict)
    
    def __getitem__(self, index):
        char = self.char_dict[index] # content samples
        char_img = self.content[char] 
        char_img = char_img/255. # Normalize pixel values between 0.0 and 1.0
        img_list = []
        for idx in range(len(self.style_path)):
            style_img = cv2.imread(self.style_path[idx], flags=0)
            style_img = cv2.resize(style_img, (64, 64))
            style_img = style_img/255.
            img_list.append(style_img)
        img_list = np.expand_dims(np.array(img_list), 1)
        
        return {'char_img': torch.Tensor(char_img).unsqueeze(0),
                'img_list': torch.Tensor(img_list),
                'char': char}

"""
 loading generated offline characters for calculating the Style Score
 takes 15 characters belonging to the same person as one input set
"""
class test_offline_Style_Dataset(Dataset):
    def __init__(self, root=None, is_train=True, num_img=15):
        self.is_train = is_train
        self.train_path = {}
        self.test_path = {}
        self.all_len = 0
        self.num_img = num_img
        if os.path.exists(os.path.join(root, 'writer_dict.pkl')):
            self.writer_dict = pickle.load(open(os.path.join(root, 'writer_dict.pkl'), 'rb'))
        else:
            self.writer_dict = [i for i in range(60)]
        all_jpg = glob.glob(os.path.join(root,'test/*.jpg'))
        all_jpg = sorted(all_jpg)
        self.all_len = len(all_jpg)
        for path in all_jpg:
            pot = os.path.basename(path).split('_')[0]
            if pot in self.test_path:
                self.test_path[pot].append(path)
            else:
                self.test_path[pot] = []

        if self.is_train:
            data_path = self.train_path
        else:
            data_path = self.test_path
        self.indexs = data_path
        assert len(self.indexs) > 0, "input valid dataset!"
        print("loading %d datasets" % (len(self.indexs)))
        self.num_class = len(self.writer_dict)

    def __getitem__(self, index):
        num_random = self.num_img
        img_list = []
        label_list = []
        pot_name = random.choice(list(self.indexs.keys()))
        tmp_path = self.indexs[pot_name]
        random_indexs = random.sample(tmp_path,num_random)
        for path in random_indexs:
            img = Image.open(path).convert('L')
            data = transform_data(img)
            img_list.append(data)
        label = int(pot_name)
        img_list = torch.cat(img_list,0)
        if num_random==1:
            char = os.path.basename(path).split('_')[1]
            return img_list, label, char
        return img_list, label

    def __len__(self):
        return self.all_len

"""
 loading generated online characters for calculating the Content Score
"""
class Online_Gen_Dataset(Dataset):
    def __init__(self, data_path='lmdb', is_train=True):
        self.is_train = is_train
        if is_train:
            lmdb_path = os.path.join(data_path, 'train')
        else:
            lmdb_path = os.path.join(data_path, 'test')
        if not os.path.exists(lmdb_path):
            print("input the correct lmdb path")
            raise NotImplementedError
        
        self.char_dict = pickle.load(open(os.path.join(data_path, 'character_dict.pkl'), 'rb'))
        self.writer_dict = pickle.load(open(os.path.join(data_path, 'writer_dict.pkl'), 'rb'))
        self.lmdb = lmdb.open(lmdb_path, max_readers=8, readonly=True, lock=False, readahead=False, meminit=False)
        self.max_len = -1 
        self.alphabet = '' 
        self.cat_xy_grid = True

        with self.lmdb.begin(write=False) as txn:
            self.num_sample = int(txn.get('num_sample'.encode('utf-8')).decode())
            if len(self.alphabet) <= 0:
                self.indexes = list(range(0, self.num_sample))
            else:
                print('filter data out of alphabet')
                self.indexes = []
                for i in range(self.num_sample):
                    data_id = str(i).encode('utf-8')
                    data_byte = txn.get(data_id)
                    character_id = pickle.loads(data_byte)['character_id']
                    tag_char = self.char_dict[character_id]
                    if tag_char in self.alphabet:
                        self.indexes.append(i)

    def __getitem__(self, index):
        if self.is_train:
            index = index % (len(self))
        index = self.indexes[index]

        with self.lmdb.begin(write=False) as txn:
            data = pickle.loads(txn.get(str(index).encode('utf-8')))
            character_id, coords, writer_id = data['character_id'], data['coordinates'], data['writer_id']
        if self.is_train and self.max_len > 0:
            l_seq = sum([len(l)//2 for l in coords])
            if l_seq > self.max_len:
                print('skip {},{}'.format(index, self.char_dict[character_id]))
                return self[index+1] 
        try:
            coords = corrds2xys(coords) 
        except:
            print('error')
            return self[index+1]

        if coords is None:
            return self[index+1]
        else:
            pass
        return {'coords': torch.Tensor(coords),
                'character_id': torch.Tensor([character_id]),
                'writer_id': torch.Tensor([writer_id])}

    def __len__(self):
        return len(self.indexes)

    def collate_fn_(self, batch_data):
        bs = len(batch_data)
        max_len = max([s['coords'].shape[0] for s in batch_data])
        output = {'coords': torch.zeros((bs, max_len, 5)),
                  'coords_len': torch.zeros((bs, )),
                  'character_id': torch.zeros((bs,)),
                  'writer_id': torch.zeros((bs,))}
       
        for i in range(bs):
            s = batch_data[i]['coords'].shape[0]
            output['coords'][i, :s] = batch_data[i]['coords']
            output['coords_len'][i] = s
            output['character_id'][i] = batch_data[i]['character_id']
            output['writer_id'][i] = batch_data[i]['writer_id']

        return output
from sklearn.metrics import accuracy_score, average_precision_score
from model.DeCue import DINO, DeCue
from data.datasets import get_test_dataloader
import torch
import time
import json
import os
from utils.options import get_args
import numpy as np
import torch.nn as nn
from utils.utils import format_time
import warnings
warnings.filterwarnings("ignore")
import logging as logger
logger.basicConfig(level=logger.INFO,
                   format='%(levelname)s %(asctime)s %(message)s',
                   datefmt='%m-%d %H:%M:%S')

class DeCue_Model(nn.Module):
    def __init__(self, opts):
        super(DeCue_Model, self).__init__()
        self.name = "DeCue"
        self.model = DeCue().cuda()
        self.backbone = DINO(set_lora=True, use_pretrained_weight=False).cuda()
        self.load(opts.pretrained_path)
    
    @torch.no_grad()
    def forward(self, images):
        features = self.backbone(images)
        _,_, output = self.model(features)
        return torch.sigmoid(output)
    
    def load(self, path):
        weights_file = torch.load(path)
        backbone_weights_file = torch.load(os.path.join(os.path.dirname(path), 'b_'+os.path.basename(path)))
        self.model.load_state_dict(weights_file, strict=False)
        self.backbone.load_state_dict(backbone_weights_file, strict=False)
        logger.info(f'Loaded [{self.name}] from [{path}]')


def AIGITesting(model, dataloader):
    model.eval()
    preds, labels = [], []
    for (img, label) in dataloader:
        img, label = img.cuda(), label.cuda()
        pred = model(img)
        preds.extend(pred.detach().cpu().numpy().tolist())
        labels.extend(label.detach().cpu().numpy().tolist())
    preds = np.array(preds)
    labels = np.array(labels)
    if preds.ndim == 1 or preds.shape[1] == 1:
        macc = accuracy_score(labels, preds>0.5)
        r_acc = accuracy_score(labels[labels==0], preds[labels==0]>0.5)
        f_acc = accuracy_score(labels[labels==1], preds[labels==1]>0.5)
        map = average_precision_score(labels, preds)
    else:
        macc = accuracy_score(labels, preds.argmax(axis=-1))
        r_acc = accuracy_score(labels[labels==0], preds[labels==0].argmax(axis=-1))
        f_acc = accuracy_score(labels[labels==1], preds[labels==1].argmax(axis=-1))
        map = average_precision_score(labels, preds[:, 1])
    return macc, map, r_acc, f_acc

if __name__ == '__main__':
    opts = get_args()
    cur_time = time.perf_counter()
    model = DeCue_Model(opts)
    maccs, maps = [], []
    m_raccs, m_faccs = [], []
    with open(opts.test_data_path, 'r') as f:
        test_dataset_list = json.load(f)
    for dataset_name, path in test_dataset_list.items():
        dataloader = get_test_dataloader(opts, path)
        macc, map, r_acc, f_acc = AIGITesting(model, dataloader)
        maccs.append(macc)
        maps.append(map)
        m_raccs.append(r_acc)
        m_faccs.append(f_acc)
        logger.info(f'{dataset_name:>22}: mAcc: {macc*100:>6.2f} mAP: {map*100:>6.2f} r_acc: {r_acc*100:>6.2f} f_acc: {f_acc*100:>6.2f} Images: {len(dataloader.dataset)}')
    logger.info(f'Avg mAcc: {np.mean(maccs)*100:>6.2f} Avg mAP: {np.mean(maps)*100:>6.2f} Avg r_acc: {np.mean(m_raccs)*100:>6.2f} Avg f_acc: {np.mean(m_faccs)*100:>6.2f}')    
    logger.info(f'Total time: {format_time(time.perf_counter() - cur_time)}')

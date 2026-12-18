from torch.utils.data import Dataset, DataLoader
import json
from PIL import Image, ImageFile
from torchvision import transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True
def pil_loader(path):
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')

class TestDataset(Dataset):
    '''
    data_path: path to json file
    json_file_format: [
        [image_path, label]
    ...
    ]
    '''
    def __init__(self, data_path):
        self.data_list = json.load(open(data_path, 'r'))
        self.transform = transforms.Compose([
            transforms.CenterCrop(336),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
        ])

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        path, label = self.data_list[idx]
        img = pil_loader(path)

        if self.transform is not None:
            img = self.transform(img)

        return img, label
    

def get_test_dataloader(opts, path):
    return DataLoader(
        dataset=TestDataset(path),
        batch_size=opts.test_bs,
        shuffle=False,
        pin_memory=True,
        num_workers=opts.num_workers,
    )
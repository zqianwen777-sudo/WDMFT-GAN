import os
import piq
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util.visualizer import save_images
from util import html


def to_uint8(tensor):
    arr = tensor.detach().cpu().float().squeeze(0).numpy()
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0)).squeeze(-1) if arr.shape[0] == 1 else np.transpose(arr, (1, 2, 0))
    return np.clip((arr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def to_fsim_tensor(img_u8):
    t = torch.from_numpy(img_u8.astype(np.float32) / 255.0)
    t = t.unsqueeze(0) if t.ndim == 2 else t.permute(2, 0, 1)
    if t.size(0) == 1:
        t = t.repeat(3, 1, 1)
    return t.unsqueeze(0)


if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.num_threads, opt.batch_size, opt.serial_batches, opt.no_flip = 0, 1, True, True

    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    web_dir = os.path.join(opt.results_dir, opt.name, f'{opt.phase}_{opt.epoch}')
    webpage = html.HTML(web_dir, f'WDMFT-GAN | {opt.name} | {opt.epoch}')

    psnrs, ssims, fsims = [], [], []
    for i, data in enumerate(dataset):
        if i >= opt.num_test:
            break
        model.set_input(data)
        model.test()
        vis = model.get_current_visuals()
        save_images(webpage, vis, model.get_image_paths(), aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)

        gt, pred = to_uint8(vis['real_B']), to_uint8(vis['fake_B'])
        ch = -1 if gt.ndim == 3 else None
        psnrs.append(psnr(gt, pred, data_range=255))
        ssims.append(ssim(gt, pred, win_size=7, channel_axis=ch, data_range=255) * 100.0)
        fsims.append(piq.fsim(to_fsim_tensor(pred), to_fsim_tensor(gt), data_range=1.0, chromatic=True).item() * 100.0)

    webpage.save()
    print(f'PSNR: {np.mean(psnrs):.2f} dB | SSIM: {np.mean(ssims):.2f}% | FSIM: {np.mean(fsims):.2f}%')
```[cite: 2, 17, 18, 37]
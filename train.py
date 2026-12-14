import random
import time
import numpy as np
import torch
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.visualizer import Visualizer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    set_seed(42)
    opt = TrainOptions().parse()
    opt.use_wandb = False
    opt.display_id = 0
    opt.batch_size = 1
    opt.lr = 0.0004
    opt.beta1 = 0.5
    opt.n_epochs = 100
    opt.n_epochs_decay = 0
    opt.lr_policy = 'exp'
    opt.init_type = 'normal'
    opt.init_gain = 0.02

    dataset = create_dataset(opt)
    print(f'Training images = {len(dataset)}')

    model = create_model(opt)
    model.setup(opt)
    visualizer = Visualizer(opt)
    total_iters = 0

    for epoch in range(opt.epoch_count, opt.n_epochs + 1):
        epoch_start = time.time()
        visualizer.reset()
        model.update_learning_rate()

        for i, data in enumerate(dataset):
            iter_start = time.time()
            total_iters += opt.batch_size
            model.set_input(data)
            model.optimize_parameters()

            if total_iters % opt.print_freq == 0:
                visualizer.print_current_losses(
                    epoch, total_iters, model.get_current_losses(), time.time() - iter_start, 0.0
                )

        if epoch % opt.save_epoch_freq == 0 or epoch == opt.n_epochs:
            model.save_networks('latest')
            model.save_networks(epoch)

        print
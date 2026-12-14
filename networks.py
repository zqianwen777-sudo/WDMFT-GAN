import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.optim import lr_scheduler
from torchvision.models import vgg16, VGG16_Weights


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        return lambda x: nn.Identity()
    raise NotImplementedError(f'Normalization layer [{norm_type}] is not found')


def get_scheduler(optimizer, opt):
    if opt.lr_policy == 'linear':
        return lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: 1.0 - max(0, epoch + opt.epoch_count - opt.n_epochs) / float(opt.n_epochs_decay + 1)
        )
    elif opt.lr_policy == 'step':
        return lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        return lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=0)
    elif opt.lr_policy == 'exp':
        return lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
    raise NotImplementedError(f'Learning rate policy [{opt.lr_policy}] is not implemented')


def init_weights(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and ('Conv' in classname or 'Linear' in classname):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif 'BatchNorm2d' in classname:
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    if len(gpu_ids) > 0:
        assert torch.cuda.is_available()
        net.to(gpu_ids[0])
        net = nn.DataParallel(net, gpu_ids)
    init_weights(net, init_type, init_gain=init_gain)
    return net


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ResBlock(nn.Module):
    def __init__(self, dim, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        use_bias = (norm_layer == nn.InstanceNorm2d) or (
            isinstance(norm_layer, functools.partial) and norm_layer.func == nn.InstanceNorm2d
        )
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=use_bias),
            norm_layer(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=use_bias),
            norm_layer(dim)
        )

    def forward(self, x):
        return x + self.block(x)


class HaarDWT2D(nn.Module):
    def forward(self, x):
        _, _, H, W = x.shape
        if H % 2 != 0 or W % 2 != 0:
            x = F.pad(x, (0, W % 2, 0, H % 2), mode='reflect')

        x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]

        LL = 0.5 * (x00 + x01 + x10 + x11)
        LH = 0.5 * (x00 - x01 + x10 - x11)
        HL = 0.5 * (x00 + x01 - x10 - x11)
        HH = 0.5 * (x00 - x01 - x10 + x11)
        return LL, LH, HL, HH


class WaveletFeatureDecomposition(nn.Module):
    def __init__(self, channels, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.dwt_2d = HaarDWT2D()
        self.dir_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.hf_refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            norm_layer(channels),
            nn.GELU()
        )
        self.ll_smooth = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            norm_layer(channels)
        )

    def forward(self, x):
        LL, LH, HL, HH = self.dwt_2d(x)
        w = F.softmax(self.dir_weights, dim=0)
        hf_mix = w[0] * LH + w[1] * HL + w[2] * HH
        H_guidance = self.hf_refine(hf_mix) + hf_mix
        LL_out = self.ll_smooth(LL) + LL
        return LL_out, H_guidance


class MultiScaleFeatureIntegration(nn.Module):
    def __init__(self, ngf, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        cat_ch = ngf * 10
        self.guide_gate = nn.Sequential(
            nn.Conv2d(ngf * 6, ngf * 4, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(ngf * 4, cat_ch, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.fuse_out = nn.Sequential(
            nn.Conv2d(cat_ch, ngf * 4, kernel_size=1, bias=False),
            norm_layer(ngf * 4),
            nn.ReLU(inplace=True)
        )

    def forward(self, F_deep, LL1, LL2, H1, H2):
        size = F_deep.shape[2:]
        up = lambda t: F.interpolate(t, size=size, mode='bilinear', align_corners=False)
        F_cat = torch.cat([F_deep, up(LL2), up(LL1)], dim=1)
        H_cat = torch.cat([up(H2), up(H1)], dim=1)
        gate = self.guide_gate(H_cat)
        return self.fuse_out(F_cat * (1.0 + 0.5 * gate))


class WaveletStreamEncoder(nn.Module):
    def __init__(self, input_nc=1, ngf=64, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.InitialStage = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=False),
            norm_layer(ngf),
            nn.ReLU(inplace=True)
        )
        self.EncoderBlock1 = nn.Sequential(
            ResBlock(ngf, norm_layer),
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1, bias=False),
            norm_layer(ngf * 2),
            nn.ReLU(inplace=True)
        )
        self.WFD1 = WaveletFeatureDecomposition(ngf * 2, norm_layer)

        self.EncoderBlock2 = nn.Sequential(
            ResBlock(ngf * 2, norm_layer),
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1, bias=False),
            norm_layer(ngf * 4),
            nn.ReLU(inplace=True)
        )
        self.WFD2 = WaveletFeatureDecomposition(ngf * 4, norm_layer)

        self.DeepFeatureExtractor = nn.Sequential(*[ResBlock(ngf * 4, norm_layer) for _ in range(9)])
        self.MultiScaleIntegration = MultiScaleFeatureIntegration(ngf, norm_layer)

    def forward(self, x):
        fw1 = self.InitialStage(x)
        fw2 = self.EncoderBlock1(fw1)
        LL1, H1 = self.WFD1(fw2)

        fw3_in = self.EncoderBlock2(fw2)
        LL2, H2 = self.WFD2(fw3_in)

        F_deep = self.DeepFeatureExtractor(fw3_in)
        F_enc = self.MultiScaleIntegration(F_deep, LL1, LL2, H1, H2)
        return [fw1, fw2, F_enc]


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        assert channels % num_heads == 0
        self.h = num_heads
        self.d = channels // num_heads
        self.scale = self.d ** -0.5

        self.to_q = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_kv = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.head_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, num_heads, 1),
            nn.Sigmoid()
        )
        self.to_out = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, Fs, Fw):
        B, C, H, W = Fs.shape
        N = H * W
        q = self.to_q(Fs).view(B, self.h, self.d, N).transpose(-2, -1)
        k, v = self.to_kv(Fw).chunk(2, dim=1)
        k = k.view(B, self.h, self.d, N)
        v = v.view(B, self.h, self.d, N).transpose(-2, -1)

        attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
        out = torch.matmul(attn, v) * self.head_gate(Fs).view(B, self.h, 1, 1)
        out = out.transpose(-2, -1).contiguous().view(B, C, H, W)
        return self.to_out(out)


class FFTFrequencyFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spec_mixer = nn.Sequential(
            nn.Conv2d(channels * 4, channels * 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels * 2, 1, bias=False)
        )
        self.amp_scale = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, Fs, Fw):
        H, W = Fs.shape[2:]
        Ss = torch.fft.rfft2(Fs.float(), norm='ortho')
        Sw = torch.fft.rfft2(Fw.float(), norm='ortho')

        amp_boost = torch.abs(Ss) * torch.abs(Sw).clamp_max(10.0)
        phase_s = torch.angle(Ss)
        re_s = amp_boost * torch.cos(phase_s) * self.amp_scale
        im_s = amp_boost * torch.sin(phase_s) * self.amp_scale

        mixed = self.spec_mixer(torch.cat([Ss.real + re_s, Ss.imag + im_s, Sw.real, Sw.imag], dim=1))
        re, im = mixed.chunk(2, dim=1)
        out = torch.fft.irfft2(torch.complex(re, im), s=(H, W), norm='ortho')
        return out.to(Fs.dtype)


class MultiScaleCrossDomainInteractionFusion(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm_s = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), LayerNorm2d(channels))
        self.norm_w = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), LayerNorm2d(channels))
        self.cross_attention_branch = MultiHeadCrossAttention(channels, num_heads=num_heads)
        self.frequency_fusion_branch = FFTFrequencyFusion(channels)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.out_fusion = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            LayerNorm2d(channels),
            nn.GELU()
        )

    def forward(self, Fs, Fw):
        fs_n, fw_n = self.norm_s(Fs), self.norm_w(Fw)
        w = torch.sigmoid(self.alpha)
        F_attn = self.cross_attention_branch(fs_n, fw_n)
        F_freq = self.frequency_fusion_branch(fs_n, fw_n)
        return self.out_fusion(w * F_attn + (1.0 - w) * F_freq + fs_n)


class MultiScaleStateTransferMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.state_update_pre = nn.Sequential(
            LayerNorm2d(channels),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False)
        )
        self.dw_conv_3x3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw_conv_5x5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.dw_dilated = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False)
        self.pointwise_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.GELU()
        )

        self.gate_branch = nn.Sequential(
            LayerNorm2d(channels),
            nn.Conv2d(channels, channels, 1, bias=False),
            LayerNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.res_scale = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, X_in):
        S_inter = self.state_update_pre(X_in)
        S_multi = torch.cat([
            self.dw_conv_3x3(S_inter),
            self.dw_conv_5x5(S_inter),
            self.dw_dilated(S_inter)
        ], dim=1)
        S_state = self.pointwise_conv(S_multi)
        g = self.gate_branch(X_in)
        return X_in + self.res_scale * (g * S_state)


class SpatialStreamEncoder(nn.Module):
    def __init__(self, input_nc=1, ngf=64, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.ConvBlock1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, 7, padding=0, bias=False),
            norm_layer(ngf),
            nn.ReLU(inplace=True)
        )
        self.ConvBlock2 = nn.Sequential(
            nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1, bias=False),
            norm_layer(ngf * 2),
            nn.ReLU(inplace=True)
        )
        self.ConvBlock3 = nn.Sequential(
            nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, bias=False),
            norm_layer(ngf * 4),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        fs1 = self.ConvBlock1(x)
        fs2 = self.ConvBlock2(fs1)
        fs3 = self.ConvBlock3(fs2)
        return [fs1, fs2, fs3]


class WDMFT_GAN_Generator(nn.Module):
    def __init__(self, input_nc=1, output_nc=1, ngf=64, n_blocks=6, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.EncoderA = SpatialStreamEncoder(input_nc=input_nc, ngf=ngf, norm_layer=norm_layer)
        self.EncoderB = WaveletStreamEncoder(input_nc=input_nc, ngf=ngf, norm_layer=norm_layer)

        self.MSCIF1 = MultiScaleCrossDomainInteractionFusion(ngf, num_heads=4)
        self.MSCIF2 = MultiScaleCrossDomainInteractionFusion(ngf * 2, num_heads=4)
        self.MSCIF3 = MultiScaleCrossDomainInteractionFusion(ngf * 4, num_heads=8)

        self.ResBlocks = nn.Sequential(*[ResBlock(ngf * 4, norm_layer) for _ in range(n_blocks)])
        self.MS_STM1 = MultiScaleStateTransferMixer(ngf * 4)
        self.MS_STM2 = MultiScaleStateTransferMixer(ngf * 4)

        self.UpSample1 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2, padding=1, output_padding=1, bias=False),
            norm_layer(ngf * 2),
            nn.ReLU(inplace=True)
        )
        self.UpSample2 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2, padding=1, output_padding=1, bias=False),
            norm_layer(ngf),
            nn.ReLU(inplace=True)
        )
        self.OutputConv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, 7, padding=0),
            nn.Tanh()
        )

    def forward(self, I_s):
        _, _, H, W = I_s.shape
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4
        x_in = F.pad(I_s, (0, pad_w, 0, pad_h), mode='reflect') if (pad_h or pad_w) else I_s

        fs1, fs2, fs3 = self.EncoderA(x_in)
        fw1, fw2, fw3 = self.EncoderB(x_in)

        f_mscif1 = self.MSCIF1(fs1, fw1)
        f_mscif2 = self.MSCIF2(fs2, fw2)
        f_mscif3 = self.MSCIF3(fs3, fw3)

        feat = self.ResBlocks(f_mscif3)
        feat = self.MS_STM1(feat)
        feat = self.MS_STM2(feat)

        feat = self.UpSample1(feat) + f_mscif2
        feat = self.UpSample2(feat) + f_mscif1
        I_t_hat = self.OutputConv(feat)

        return I_t_hat[:, :, :H, :W] if (pad_h or pad_w) else I_t_hat


class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)
        v = self.value(x).view(B, -1, H * W)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


class ConditionalPatchGANDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3):
        super().__init__()
        kw, padw = 4, 1
        layers = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.utils.spectral_norm(
                    nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=False)
                ),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            if n == 1:
                layers.append(SelfAttention(ndf * nf_mult))

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.utils.spectral_norm(
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=False)
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(
                nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)
            )
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class GANLoss(nn.Module):
    def __init__(self, gan_mode='lsgan', target_real_label=1.0, target_fake_label=0.0):
        super().__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise NotImplementedError(f'GAN mode [{gan_mode}] is not implemented')

    def forward(self, prediction, target_is_real):
        target = (self.real_label if target_is_real else self.fake_label).expand_as(prediction)
        return self.loss(prediction, target)


class ContentLoss(nn.Module):
    def __init__(self, lambda_perc=0.005):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.DEFAULT)
        self.loss_network = nn.Sequential(*list(vgg.features)[:30]).eval()
        for param in self.loss_network.parameters():
            param.requires_grad = False
        self.l1_loss = nn.L1Loss()
        self.lambda_perc = lambda_perc

    def forward(self, out_images, target_images):
        if out_images.size(1) == 1:
            out_images = out_images.repeat(1, 3, 1, 1)
        if target_images.size(1) == 1:
            target_images = target_images.repeat(1, 3, 1, 1)
        return self.lambda_perc * self.l1_loss(self.loss_network(out_images), self.loss_network(target_images))


def define_G(input_nc, output_nc, ngf, netG='wdmft_gan', norm='instance', use_dropout=False,
             init_type='normal', init_gain=0.02, gpu_ids=[]):
    norm_layer = get_norm_layer(norm_type=norm)
    if netG in ['wdmft_gan', 'wdmft', 'dual_wavelet']:
        net = WDMFT_GAN_Generator(input_nc=input_nc, output_nc=output_nc, ngf=ngf, n_blocks=6, norm_layer=norm_layer)
    else:
        raise NotImplementedError(f'Generator model name [{netG}] is not recognized')
    return init_net(net, init_type, init_gain, gpu_ids)


def define_D(input_nc, ndf, netD='basic', n_layers_D=3, norm='instance',
             init_type='normal', init_gain=0.02, gpu_ids=[]):
    if netD in ['basic', 'n_layers']:
        net = ConditionalPatchGANDiscriminator(input_nc=input_nc, ndf=ndf, n_layers=n_layers_D)
    else:
        raise NotImplementedError(f'Discriminator model name [{netD}] is not recognized')
    return init_net(net, init_type, init_gain, gpu_ids)